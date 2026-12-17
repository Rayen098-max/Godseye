"""
Legolas - Eyes and IDs Bot.
Owns sampled detection and ByteTrack IDs per quadrant/camera.
Refuses to emit track IDs above 2x playback (emits presence-only records above 2x).
Never interprets what a person did.
"""
import os
import time
from typing import Any, Dict, List, Optional

NAME = "legolas"
OWNS = "Owns sampled person detection and tracking per camera; refuses to emit track IDs above 2x playback."

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_path": "yolov8n_int8_openvino_model",
    "fallback_model_path": "yolov8n.pt",
    "conf_threshold": 0.35,
    "tracker_name": "bytetrack.yaml",
    "resolution_by_band": {"triage": 480, "tracked": 640},
    "sample_rate_hz_by_band": {"<=2x": 3.0, "<=8x": 1.0, ">8x": 0.5},
    "max_track_speed": 2.0,
    "motion_presence_threshold": 0.012,
    "tracked_cameras": None,  # Optional list e.g. ["Camera_08"] when Section 6.8 >60ms gate selects single-cam tracked pass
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
    if os.path.exists(primary):
        chosen = primary
    elif os.path.exists("yolov8n_openvino_model"):
        chosen = "yolov8n_openvino_model"
    else:
        chosen = fallback
    _RUNTIME["model"] = YOLO(chosen)
    _RUNTIME["model_path_loaded"] = chosen
    return _RUNTIME["model"]


def _effective_speed(ctx) -> tuple[Optional[float], Optional[float], float]:
    cmd = ctx.shared_runtime.get("speed_commanded")
    obs = ctx.shared_runtime.get("speed_observed")
    if cmd is None and obs is None:
        recs = ctx.bus.read(bot="bilbo", record_types=["speed_observed", "speed_set", "chunk_start"], limit=5, desc=True)
        for r in recs:
            if cmd is None and r.get("speed_commanded") is not None:
                cmd = r["speed_commanded"]
            if obs is None and r.get("speed_observed") is not None:
                obs = r["speed_observed"]
    eff = float(obs if obs is not None else (cmd if cmd is not None else 1.0))
    return (float(cmd) if cmd is not None else None, float(obs) if obs is not None else None, eff)


def _sample_interval(eff_speed: float, cfg: Dict[str, Any]) -> float:
    rates = cfg.get("sample_rate_hz_by_band", {})
    if eff_speed <= 2.0:
        hz = float(rates.get("<=2x", 3.0))
    elif eff_speed <= 8.0:
        hz = float(rates.get("<=8x", 1.0))
    else:
        hz = float(rates.get(">8x", 0.5))
    return 1.0 / max(0.1, hz)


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


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    frame = ctx.current_frame
    if frame is None:
        _RUNTIME["state"] = "degraded"
        _RUNTIME["detail"] = "No CaptureFrame in context"
        ctx.bus.update_health("degraded", _RUNTIME["detail"], last_error="missing_frame")
        return

    geo_version = ctx.shared_runtime.get("geometry_version") or "unversioned"
    cmd_spd, obs_spd, eff_speed = _effective_speed(ctx)
    max_track_speed = float(cfg.get("max_track_speed", 2.0))
    allow_tracks = eff_speed <= max_track_speed

    # Allow test/benchmark injection of custom detector function
    detector_fn = ctx.shared_runtime.get("legolas_detector_fn")
    model = None if detector_fn is not None else _load_model(cfg)

    imgsz = int(cfg["resolution_by_band"]["tracked" if allow_tracks else "triage"])
    conf = float(cfg.get("conf_threshold", 0.35))
    tracker_name = cfg.get("tracker_name", "bytetrack.yaml")
    cam_times = ctx.shared_runtime.get("cam_times", {})

    wall_ts = float(frame.wall_ts)
    min_dt = _sample_interval(eff_speed, cfg)
    any_person = False

    tracked_cams = cfg.get("tracked_cameras")
    for cam, quad in frame.quads.items():
        if allow_tracks and tracked_cams and cam not in tracked_cams:
            continue
        last_w = _RUNTIME["last_sample_wall"].get(cam, 0.0)
        if wall_ts - last_w < min_dt:
            continue
        _RUNTIME["last_sample_wall"][cam] = wall_ts

        cinfo = cam_times.get(cam, {})
        ts_content = str(cinfo.get("ts_content") or ctx.shared_runtime.get("ts_content_grid") or time.strftime("%Y-%m-%dT%H:%M:%S"))
        trust = str(cinfo.get("trust", "high"))
        fhash = frame.quad_hashes[cam]

        # At > 8x (16x triage), use fast motion gate only (no YOLO) per Section 6.5
        if eff_speed > 8.0 and detector_fn is None:
            mratio = float(frame.motion_ratios.get(cam, 0.0))
            if mratio >= float(cfg.get("motion_presence_threshold", 0.012)):
                any_person = True
                _RUNTIME["presence_total"] += 1
                rec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "presence",
                        "camera": cam,
                        "ts_content": ts_content,
                        "frame_hash": fhash,
                        "geometry_version": geo_version,
                        "speed_commanded": cmd_spd,
                        "speed_observed": obs_spd,
                        "trust": trust,
                        "dedup_key": f"{cam}:{ts_content}:presence",
                        "payload": {"source": "motion_triage", "motion_ratio": round(mratio, 4)},
                    },
                    dedup=True,
                )
                if rec:
                    _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]
            continue

        # Run YOLO detection (or injected detector_fn for tests)
        detections: List[Dict[str, Any]] = []
        if detector_fn is not None:
            detections = detector_fn(cam, quad, allow_tracks=allow_tracks, imgsz=imgsz)
        else:
            if allow_tracks:
                res = model.track(quad, persist=True, classes=[0], conf=conf, imgsz=imgsz, tracker=tracker_name, verbose=False)
                if res and res[0].boxes is not None:
                    boxes = res[0].boxes.xyxy.cpu().numpy()
                    confs = res[0].boxes.conf.cpu().numpy()
                    ids = res[0].boxes.id.int().cpu().numpy() if res[0].boxes.id is not None else [None] * len(boxes)
                    for box, cscore, tid in zip(boxes, confs, ids):
                        detections.append({"bbox": [round(float(x), 1) for x in box], "conf": round(float(cscore), 3), "track_id": int(tid) if tid is not None else None})
            else:
                res = model.predict(quad, classes=[0], conf=conf, imgsz=imgsz, verbose=False)
                if res and res[0].boxes is not None:
                    boxes = res[0].boxes.xyxy.cpu().numpy()
                    confs = res[0].boxes.conf.cpu().numpy()
                    for box, cscore in zip(boxes, confs):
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
                        "camera": cam,
                        "ts_content": ts_content,
                        "frame_hash": fhash,
                        "geometry_version": geo_version,
                        "speed_commanded": cmd_spd,
                        "speed_observed": obs_spd,
                        "trust": trust,
                        "dedup_key": f"{cam}:{ts_content}:track:{tid}",
                        "payload": {"track_id": tid, "bbox": det["bbox"], "conf": det["conf"]},
                    },
                    dedup=True,
                )
            else:
                # Hard rule: above 2x playback, refuse track_id and emit presence only
                _RUNTIME["presence_total"] += 1
                rec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "presence",
                        "camera": cam,
                        "ts_content": ts_content,
                        "frame_hash": fhash,
                        "geometry_version": geo_version,
                        "speed_commanded": cmd_spd,
                        "speed_observed": obs_spd,
                        "trust": trust,
                        "dedup_key": f"{cam}:{ts_content}:presence:{len(detections)}",
                        "payload": {"bbox": det.get("bbox"), "conf": det.get("conf"), "reason": "speed_above_2x"},
                    },
                    dedup=True,
                )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    ctx.shared_runtime["occupied_hint"] = any_person
    _RUNTIME["state"] = "ok"
    _RUNTIME["detail"] = f"speed={eff_speed:.2f}x mode={'track' if allow_tracks else 'presence_only'} imgsz={imgsz}"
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
