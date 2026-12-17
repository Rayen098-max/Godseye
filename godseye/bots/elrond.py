"""
Elrond - Layout and Geometry Bot.
Owns the store map: door polygons, object zones, camera-to-zone mapping, and geometry version stamping.
"""
import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict

from calibrate_zones import DEFAULT_ZONES
from geometry_sheet import GeometrySheetManager

NAME = "elrond"
OWNS = "Owns the store map: door polygons, object zones, camera-to-zone mapping, and geometry calibration versioning."

DEFAULT_CONFIG: Dict[str, Any] = {
    "geometry_xlsx_path": "geometry_sheet.xlsx",
    "fallback_doors": {
        "Camera_11": {"Door_Entrance": [[0.10, 0.05], [0.35, 0.05], [0.35, 0.25], [0.10, 0.25]]}
    },
    "critical_8pt_zones": ["Sleep_Lab", "Mattress_Zone", "Mattress_Recommender_T", "Foot_Massager"],
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet loaded",
    "last_version": None,
    "last_geometry": None,
    "last_error": "",
    "recent_records": [],
}


def _compute_geometry_hash(geo: Dict[str, Any]) -> str:
    serializable = {
        "doors": geo.get("doors", {}),
        "zones": geo.get("zones", {}),
        "cre_suits": [
            {"name": s.get("name"), "hist": [round(float(x), 4) for x in s.get("hist", [])]}
            for s in geo.get("cre_suits", [])
        ],
    }
    raw = json.dumps(serializable, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _load_geometry(store_name: str, xlsx_path: str, fallback_doors: Dict[str, Any]) -> tuple[Dict[str, Any], bool]:
    if os.path.exists(xlsx_path):
        try:
            mgr = GeometrySheetManager(xlsx_path)
            geo = mgr.load_store_geometry(store_name)
            if not geo.get("doors"):
                geo["doors"] = fallback_doors
            return geo, True
        except ValueError:
            pass
    return {"doors": fallback_doors, "zones": DEFAULT_ZONES, "cre_suits": []}, False


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "geometry_version": _RUNTIME["last_version"],
            "last_error": _RUNTIME["last_error"],
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    xlsx_path = cfg.get("geometry_xlsx_path", "geometry_sheet.xlsx")
    fallback_doors = cfg.get("fallback_doors", DEFAULT_CONFIG["fallback_doors"])
    geo, calibrated = _load_geometry(ctx.store_name, xlsx_path, fallback_doors)

    geo_hash = _compute_geometry_hash(geo)
    prev_hash = ctx.bus.get_state("last_geo_hash")
    rev = int(ctx.bus.get_state("version_counter", 0))

    frame = ctx.current_frame
    frame_hash = getattr(frame, "grid_hash", None) if frame is not None else None
    ts_content = ctx.shared_runtime.get("ts_content_grid") or datetime.now(timezone.utc).isoformat(timespec="seconds")

    if prev_hash != geo_hash:
        rev += 1
        version_id = f"v{rev}-{geo_hash}"
        ctx.bus.set_state("last_geo_hash", geo_hash)
        ctx.bus.set_state("version_counter", rev)
        ctx.bus.set_state("current_geometry_version", version_id)

        # Must carry evidence (camera, ts_content, frame_hash/crop_path)
        ev_hash = frame_hash or f"geo-{geo_hash}"
        serializable_geo = {
            "doors": geo.get("doors", {}),
            "zones": geo.get("zones", {}),
            "cre_suit_names": [s.get("name") for s in geo.get("cre_suits", [])],
            "calibrated": calibrated,
        }
        rec = ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "geometry_version",
                "camera": "GRID",
                "ts_content": ts_content,
                "frame_hash": ev_hash,
                "geometry_version": version_id,
                "trust": "high" if calibrated else "low",
                "payload": {
                    "store": ctx.store_name,
                    "version": version_id,
                    "calibrated": calibrated,
                    "doors_count": sum(len(v) for v in geo.get("doors", {}).values()),
                    "zones_count": sum(len(v) for v in geo.get("zones", {}).values()),
                    "cre_suits_count": len(geo.get("cre_suits", [])),
                    "map": serializable_geo,
                },
            }
        )
        if rec:
            _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-25:]
    else:
        version_id = f"v{rev}-{geo_hash}"

    ctx.shared_runtime["geometry_version"] = version_id
    ctx.shared_runtime["geometry_map"] = geo

    _RUNTIME["last_version"] = version_id
    _RUNTIME["last_geometry"] = geo
    _RUNTIME["state"] = "ok" if calibrated else "degraded"
    _RUNTIME["detail"] = (
        f"Loaded calibrated geometry {version_id} for {ctx.store_name}"
        if calibrated
        else f"Store '{ctx.store_name}' uncalibrated; using fallback zones ({version_id})"
    )
    _RUNTIME["last_error"] = "" if calibrated else "Uncalibrated store geometry"
    ctx.bus.update_health(
        state=_RUNTIME["state"],
        detail=_RUNTIME["detail"],
        metrics={
            "geometry_version": version_id,
            "calibrated": calibrated,
            "zones": sum(len(v) for v in geo.get("zones", {}).values()),
        },
        last_error=_RUNTIME["last_error"],
    )


def lane() -> Dict[str, Any]:
    return {
        "name": NAME,
        "owns": OWNS,
        "health": health(),
        "recent_records": list(_RUNTIME["recent_records"]),
        "errors": [_RUNTIME["last_error"]] if _RUNTIME["last_error"] else [],
        "evidence": [r.get("crop_path") or r.get("frame_hash") for r in _RUNTIME["recent_records"][-10:]],
    }
