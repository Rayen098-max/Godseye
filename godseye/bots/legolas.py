"""
Legolas - Eyes and IDs Bot (v4, Two Modes).
- Grid mode (12up, 8x): ONE inference over full 12-up frame (960x576 or 1280x768).
  Emits presence + motion per tile ONLY. Strictly refuses to emit track IDs at any speed.
- Tile mode (4up / 1up, <=2x): Crops mapped camera video rect at native mirror detail (640x384),
  tracks with ByteTrack, emits track IDs at <=2x only (presence-only above 2x).
Both modes stamp store_key, camera_key, layout, and speed_observed on every record.
"""
import os
import time
from typing import Any, Dict, List, Optional

NAME = "legolas"
OWNS = "Owns Grid-mode (12up presence-only) and Tile-mode (4up/1up ByteTrack <=2x) person detection; never interprets actions."

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_path": "yolov8n_int8_openvino_model",
    "fallback_model_path": "yolov8n.pt",
    "conf_threshold": 0.35,
    "tracker_name": "bytetrack.yaml",
    "grid_imgsz": 960,   # 960 (or 1280 when benchmark allows)
    "tile_imgsz": 640,   # 640x384 crop inference
    "max_track_speed": 2.0,
    "motion_presence_threshold": 0.012,
    "sample_rate_hz_by_band": {"<=2x": 3.0, "<=8x": 1.0, ">8x": 0.5},
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet run",
    "model": None,
    "model_path_loaded": None,
    "last_sample_wall": {},
    "detections_total": 0,
    "tracks_total": 0,
    "presence_total": 0,
    "recent_records": [],
    "errors": [],
}


def _load_model(cfg: Dict[str, Any]):
    if _RUNTIME["model"] is not None:
        return _RUNTIME["model"]
    from ultralytics import YOLO
    primary = cfg.get("model_path", "yolov8n_int8_openvino_model")
    fallback = cfg.get("fallback_model_path", "yolov8n.pt")
    chosen = primary if os.path.exists(primary) else ("yolov8n_openvino_model" if os.path.exists("yolov8n_openvino_model") else fallback)
    _RUNTIME["model"] = YOLO(chosen)
    _RUNTIME["model_path_loaded"] = chosen
    return _RUNTIME["model"]


def _effective_speed(ctx) -> tuple[Optional[float], Optional[float], float]:
    cmd = ctx.shared_runtime.get("speed_commanded")
    obs = ctx.shared_runtime.get("speed_observed")
    if cmd is None and obs is None:
        recs = ctx.bus.read(bot="bilbo", record_types=["speed_observed", "speed_set", "playback_start"], limit=5, desc=True)
        for r in recs:
            if cmd is None and r.get("speed_commanded") is not None:
                cmd = r["speed_commanded"]
            if obs is None and r.get("speed_observed") is not None:
                obs = r["speed_observed"]
    eff = float(obs if obs is not None else (cmd if cmd is not None else 1.0))
    return (float(cmd) if cmd is not None else None, float(obs) if obs is not None else None, eff)


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "model": _RUNTIME["model_path_loaded"],
            "detections_total": _RUNTIME["detections_total"],
            "tracks_total": _RUNTIME["tracks_total"],
            "presence_total": _RUNTIME["presence_total"],
        },
    }


def _tile_meta(ctx, tkey: str) -> Dict[str, Any]:
    resolved = ctx.shared_runtime.get("resolved_tiles", {}).get(tkey)
    if resolved:
        return resolved
    return {"store_key": ctx.store_name, "camera_key": tkey, "geometry_version": "unversioned", "status": "camera_unmapped"}


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    frame = ctx.current_frame
    if frame is None:
        _RUNTIME["state"] = "degraded"
        _RUNTIME["detail"] = "No CaptureFrame in context"
        ctx.bus.update_health("degraded", _RUNTIME["detail"], last_error="missing_frame")
        return

    cmd_spd, obs_spd, eff_speed = _effective_speed(ctx)
    layout = frame.layout or ctx.shared_runtime.get("layout") or "12up"
    is_grid_mode = (layout == "12up")
    allow_tracks = (not is_grid_mode) and (eff_speed <= float(cfg.get("max_track_speed", 2.0)))

    detector_fn = ctx.shared_runtime.get("legolas_detector_fn")
    model = None if detector_fn is not None else _load_model(cfg)
    conf = float(cfg.get("conf_threshold", 0.35))
    tile_times = ctx.shared_runtime.get("tile_times", {})
    wall_ts = float(frame.wall_ts)
    any_person = False

    if is_grid_mode:
        # GRID MODE (12up): ONE inference over full grid, presence + motion ONLY, NO IDs ever
        grid_imgsz = int(cfg.get("grid_imgsz", 960))
        tile_hits: Dict[str, int] = {tk: 0 for tk in frame.tiles}

        if detector_fn is not None:
            dets = detector_fn("GRID", frame.full_bgr, allow_tracks=False, imgsz=grid_imgsz)
        else:
            res = model.predict(frame.full_bgr, classes=[0], conf=conf, imgsz=grid_imgsz, verbose=False)
            dets = []
            if res and res[0].boxes is not None:
                for box, cscore in zip(res[0].boxes.xyxy.cpu().numpy(), res[0].boxes.conf.cpu().numpy()):
                    dets.append({"bbox": [float(x) for x in box], "conf": float(cscore)})

        for d in dets:
            bx = d.get("bbox")
            if bx and len(bx) == 4:
                cx, cy = (bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0
                for tkey, (tx, ty, tw, th) in frame.tile_rects.items():
                    if tx <= cx < tx + tw and ty <= cy < ty + th:
                        tile_hits[tkey] = tile_hits.get(tkey, 0) + 1
                        break

        motion_thr = float(cfg.get("motion_presence_threshold", 0.012))
        for tkey in frame.tiles:
            meta = _tile_meta(ctx, tkey)
            skey = meta["store_key"] if meta["store_key"] != "unmapped" else ctx.store_name
            ckey = meta["camera_key"] if meta["camera_key"] != "unmapped" else tkey
            mratio = float(frame.motion_ratios.get(tkey, 0.0))
            cnt = tile_hits.get(tkey, 0)
            present = (cnt > 0) or (mratio >= motion_thr)
            if not present:
                continue
            any_person = True
            _RUNTIME["presence_total"] += 1
            _RUNTIME["detections_total"] += max(1, cnt)
            tinfo = tile_times.get(tkey, {})
            ts_c = str(tinfo.get("ts_content") or ctx.shared_runtime.get("ts_content_grid") or time.strftime("%Y-%m-%dT%H:%M:%S"))
            rec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "presence",
                    "store_key": skey,
                    "camera_key": ckey,
                    "layout": "12up",
                    "ts_content": ts_c,
                    "frame_hash": frame.tile_hashes.get(tkey, frame.grid_hash),
                    "geometry_version": meta.get("geometry_version"),
                    "speed_commanded": cmd_spd,
                    "speed_observed": obs_spd if obs_spd is not None else cmd_spd,
                    "trust": str(tinfo.get("trust", "high")),
                    "payload": {
                        "tile_key": tkey,
                        "present": True,
                        "count": cnt,
                        "motion": round(mratio, 4),
                        "mode": "grid",
                    },
                }
            )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

        ctx.shared_runtime["occupied_hint"] = any_person
        _RUNTIME["state"] = "ok"
        _RUNTIME["detail"] = f"grid_mode(12up) speed={eff_speed:.1f}x presence_only"
        ctx.bus.update_health("ok", _RUNTIME["detail"], metrics=health()["metrics"])
        return

    # TILE MODE (4up / 1up): crop mapped camera's video_rect at native mirror detail
    tile_imgsz = int(cfg.get("tile_imgsz", 640))
    tracker_name = cfg.get("tracker_name", "bytetrack.yaml")
    rates = cfg.get("sample_rate_hz_by_band", {})
    hz = float(rates.get("<=2x", 3.0)) if allow_tracks else float(rates.get("<=8x", 1.0))
    min_dt = 1.0 / max(0.1, hz)

    for tkey, tile_bgr in frame.tiles.items():
        if wall_ts - _RUNTIME["last_sample_wall"].get(tkey, 0.0) < min_dt:
            continue
        _RUNTIME["last_sample_wall"][tkey] = wall_ts

        meta = _tile_meta(ctx, tkey)
        skey = meta["store_key"] if meta["store_key"] != "unmapped" else ctx.store_name
        ckey = meta["camera_key"] if meta["camera_key"] != "unmapped" else tkey

        vx, vy, vw, vh = frame.video_rects.get(tkey, (0, 0, tile_bgr.shape[1], tile_bgr.shape[0]))
        video_crop = tile_bgr[vy : vy + vh, vx : vx + vw] if (vw > 0 and vh > 0) else tile_bgr

        tinfo = tile_times.get(tkey, {})
        ts_c = str(tinfo.get("ts_content") or ctx.shared_runtime.get("ts_content_grid") or time.strftime("%Y-%m-%dT%H:%M:%S"))
        trust = str(tinfo.get("trust", "high"))
        fhash = frame.tile_hashes.get(tkey, frame.grid_hash)

        detections: List[Dict[str, Any]] = []
        if detector_fn is not None:
            detections = detector_fn(ckey, video_crop, allow_tracks=allow_tracks, imgsz=tile_imgsz)
        else:
            if allow_tracks:
                res = model.track(video_crop, persist=True, classes=[0], conf=conf, imgsz=tile_imgsz, tracker=tracker_name, verbose=False)
                if res and res[0].boxes is not None:
                    boxes = res[0].boxes.xyxy.cpu().numpy()
                    confs = res[0].boxes.conf.cpu().numpy()
                    ids = res[0].boxes.id.int().cpu().numpy() if res[0].boxes.id is not None else [None] * len(boxes)
                    for box, cscore, tid in zip(boxes, confs, ids):
                        detections.append({"bbox": [round(float(x), 1) for x in box], "conf": round(float(cscore), 3), "track_id": int(tid) if tid is not None else None})
            else:
                res = model.predict(video_crop, classes=[0], conf=conf, imgsz=tile_imgsz, verbose=False)
                if res and res[0].boxes is not None:
                    for box, cscore in zip(res[0].boxes.xyxy.cpu().numpy(), res[0].boxes.conf.cpu().numpy()):
                        detections.append({"bbox": [round(float(x), 1) for x in box], "conf": round(float(cscore), 3), "track_id": None})

        for det in detections:
            any_person = True
            _RUNTIME["detections_total"] += 1
            if allow_tracks and det.get("track_id") is not None:
                tid = int(det["track_id"])
                _RUNTIME["tracks_total"] += 1
                rec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "track",
                        "store_key": skey,
                        "camera_key": ckey,
                        "layout": layout,
                        "ts_content": ts_c,
                        "frame_hash": fhash,
                        "geometry_version": meta.get("geometry_version"),
                        "speed_commanded": cmd_spd,
                        "speed_observed": obs_spd if obs_spd is not None else cmd_spd,
                        "trust": trust,
                        "payload": {
                            "tile_key": tkey,
                            "track_id": tid,
                            "bbox": det["bbox"],
                            "conf": det["conf"],
                            "video_rect": [vx, vy, vw, vh],
                            "mode": "tile",
                        },
                    }
                )
            else:
                _RUNTIME["presence_total"] += 1
                rec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "presence",
                        "store_key": skey,
                        "camera_key": ckey,
                        "layout": layout,
                        "ts_content": ts_c,
                        "frame_hash": fhash,
                        "geometry_version": meta.get("geometry_version"),
                        "speed_commanded": cmd_spd,
                        "speed_observed": obs_spd if obs_spd is not None else cmd_spd,
                        "trust": trust,
                        "payload": {
                            "tile_key": tkey,
                            "present": True,
                            "bbox": det.get("bbox"),
                            "conf": det.get("conf"),
                            "mode": "tile",
                            "reason": "speed_above_2x",
                        },
                    }
                )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    ctx.shared_runtime["occupied_hint"] = any_person
    _RUNTIME["state"] = "ok"
    _RUNTIME["detail"] = f"tile_mode({layout}) speed={eff_speed:.1f}x mode={'track' if allow_tracks else 'presence_only'}"
    ctx.bus.update_health("ok", _RUNTIME["detail"], metrics=health()["metrics"])


def lane() -> Dict[str, Any]:
    return {
        "name": NAME,
        "owns": OWNS,
        "health": health(),
        "recent_records": list(_RUNTIME["recent_records"]),
        "errors": list(_RUNTIME["errors"][-10:]),
        "evidence": [r.get("frame_hash") for r in _RUNTIME["recent_records"][-10:]],
    }
