"""
Elrond - Camera Registry & Layout Geometry Bot (v4).
Owns the camera-keyed zone registry: appearance fingerprints (pHash + ORB),
OSD label confirmation, drift detection, and video-rectangle rescaling via tilerect.
"""
from datetime import datetime, timezone
from typing import Any, Dict

from godseye.core.clock import read_tile_osd_label
from godseye.core.registry import CameraRegistry

NAME = "elrond"
OWNS = "Owns the camera-keyed zone registry: fingerprints, OSD label confirmation, drift checks, and video-rect rescaling."

DEFAULT_CONFIG: Dict[str, Any] = {
    "registry_root": None,  # Defaults to godseye/registry
    "match_threshold": 0.58,
    "drift_threshold": 0.42,
    "min_margin": 0.06,
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet loaded",
    "registry": None,
    "last_tile_status": {},   # tile_key -> (status, store_key, camera_key, version)
    "tile_summary": [],
    "unmapped_count": 0,
    "stale_count": 0,
    "recent_records": [],
    "errors": [],
}


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "unmapped_count": _RUNTIME["unmapped_count"],
            "stale_count": _RUNTIME["stale_count"],
            "tiles": list(_RUNTIME["tile_summary"]),
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    reg: CameraRegistry = ctx.shared_runtime.get("camera_registry")
    if reg is None:
        root = cfg.get("registry_root")
        reg = CameraRegistry(root) if root else CameraRegistry()
        ctx.shared_runtime["camera_registry"] = reg
    _RUNTIME["registry"] = reg

    frame = ctx.current_frame
    if frame is None:
        _RUNTIME["state"] = "degraded"
        _RUNTIME["detail"] = "No CaptureFrame in context"
        ctx.bus.update_health("degraded", _RUNTIME["detail"], last_error="missing_frame")
        return

    ts_c = ctx.shared_runtime.get("ts_content_grid") or datetime.now(timezone.utc).isoformat(timespec="seconds")
    ocr_label_fn = ctx.shared_runtime.get("ocr_label_fn")
    match_thr = float(cfg.get("match_threshold", 0.58))
    drift_thr = float(cfg.get("drift_threshold", 0.42))
    min_margin = float(cfg.get("min_margin", 0.06))

    resolved_tiles: Dict[str, Dict[str, Any]] = {}
    summary = []
    unmapped = 0
    stale = 0

    for tkey, tile_bgr in frame.tiles.items():
        vrect = frame.video_rects.get(tkey, (0, 0, tile_bgr.shape[1], tile_bgr.shape[0]))
        if ocr_label_fn is not None:
            lbl_txt = ocr_label_fn(tkey, tile_bgr)
        else:
            vx, vy, vw, vh = vrect
            crop = tile_bgr[vy : vy + vh, vx : vx + vw] if (vw > 0 and vh > 0) else tile_bgr
            lbl_txt, _ = read_tile_osd_label(crop)

        m = reg.resolve_tile(
            tile_bgr,
            video_rect=vrect,
            ocr_label=lbl_txt,
            match_threshold=match_thr,
            drift_threshold=drift_thr,
            min_margin=min_margin,
        )

        if m.status == "camera_unmapped":
            unmapped += 1
        elif m.status == "stale_calibration":
            stale += 1

        ver_tag = f"v{m.version}"
        resolved_tiles[tkey] = {
            "tile_key": tkey,
            "status": m.status,
            "store_key": m.store_key,
            "camera_key": m.camera_key,
            "version": m.version,
            "geometry_version": ver_tag,
            "confidence": m.confidence,
            "appearance_score": m.appearance_score,
            "label_agreed": m.label_agreed,
            "video_rect": m.video_rect,
            "zones": m.rescaled_zones,
            "reason": m.reason,
        }
        summary.append({
            "tile_key": tkey,
            "status": m.status,
            "store_key": m.store_key,
            "camera_key": m.camera_key,
            "version": m.version,
            "confidence": m.confidence,
        })

        sig = (m.status, m.store_key, m.camera_key, m.version, frame.layout)
        if _RUNTIME["last_tile_status"].get(tkey) != sig:
            _RUNTIME["last_tile_status"][tkey] = sig
            fhash = frame.tile_hashes.get(tkey) or frame.grid_hash
            rec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "tile_mapping",
                    "store_key": m.store_key if m.store_key != "unmapped" else ctx.store_name,
                    "camera_key": m.camera_key if m.camera_key != "unmapped" else tkey,
                    "layout": frame.layout,
                    "ts_content": ts_c,
                    "frame_hash": fhash,
                    "geometry_version": ver_tag,
                    "trust": "high" if m.status == "mapped" else "low",
                    "payload": {
                        "tile_key": tkey,
                        "status": m.status,
                        "store_key": m.store_key,
                        "camera_key": m.camera_key,
                        "version": m.version,
                        "confidence": m.confidence,
                        "label_osd": lbl_txt,
                        "label_agreed": m.label_agreed,
                        "video_rect": list(m.video_rect),
                        "zones_count": len(m.rescaled_zones),
                        "reason": m.reason,
                    },
                }
            )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

            if m.status in ("camera_unmapped", "stale_calibration"):
                ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "alert_request",
                        "store_key": m.store_key if m.store_key != "unmapped" else ctx.store_name,
                        "camera_key": m.camera_key if m.camera_key != "unmapped" else tkey,
                        "layout": frame.layout,
                        "ts_content": ts_c,
                        "frame_hash": fhash,
                        "payload": {
                            "kind": "unmapped_tiles",
                            "severity": "medium",
                            "message": f"{tkey} is {m.status} ({m.reason})",
                            "tile_key": tkey,
                            "status": m.status,
                        },
                    }
                )

    ctx.shared_runtime["resolved_tiles"] = resolved_tiles
    _RUNTIME["tile_summary"] = summary
    _RUNTIME["unmapped_count"] = unmapped
    _RUNTIME["stale_count"] = stale

    if unmapped > 0 or stale > 0:
        _RUNTIME["state"] = "degraded"
        _RUNTIME["detail"] = f"mapped={len(summary)-unmapped-stale} unmapped={unmapped} stale={stale}"
    else:
        _RUNTIME["state"] = "ok"
        _RUNTIME["detail"] = f"All {len(summary)} tile(s) mapped"
    ctx.bus.update_health(_RUNTIME["state"], _RUNTIME["detail"], metrics=health()["metrics"])


def lane() -> Dict[str, Any]:
    return {
        "name": NAME,
        "owns": OWNS,
        "health": health(),
        "recent_records": list(_RUNTIME["recent_records"]),
        "errors": list(_RUNTIME["errors"][-10:]),
        "evidence": [r.get("frame_hash") for r in _RUNTIME["recent_records"][-10:]],
    }
