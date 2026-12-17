"""
Gollum - Identity Bot.
Owns 'is this the same person' across cameras and re-entry windows.
Never merges without evidence; emits two identities rather than guessing.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional
import numpy as np

from godseye.core.geometry_utils import extract_torso_hist, hist_similarity

NAME = "gollum"
OWNS = "Owns person identity continuity across cameras and re-entry windows; splits rather than guessing."

DEFAULT_CONFIG: Dict[str, Any] = {
    "cross_cam_merge_threshold": 0.82,
    "reentry_merge_threshold": 0.86,
    "reentry_window_sec": 1800.0,
    "active_timeout_sec": 45.0,
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet run",
    "last_seq": 0,
    "id_counter": 0,
    "track_to_identity": {},      # (camera, track_id) -> identity_id
    "active_profiles": {},        # identity_id -> {"hist": np.ndarray, "last_ts": str, "camera": str}
    "exited_profiles": {},        # identity_id -> {"hist": np.ndarray, "last_ts": str, "camera": str}
    "merges": 0,
    "splits": 0,
    "recent_records": [],
    "errors": [],
}


def _parse_iso(ts: str) -> Optional[float]:
    try:
        return datetime.fromisoformat(ts).timestamp()
    except Exception:
        return None


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "identities_total": _RUNTIME["id_counter"],
            "merges": _RUNTIME["merges"],
            "splits": _RUNTIME["splits"],
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    leg_h = ctx.bus.get_bot_health("legolas")
    if leg_h and leg_h.get("state") in ("failed", "stopped"):
        ts_c = ctx.shared_runtime.get("ts_content_grid") or datetime.now().isoformat(timespec="seconds")
        fhash = getattr(ctx.current_frame, "grid_hash", None) or "waiting"
        ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "waiting_on",
                "camera": "GRID",
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"waiting_on": ["legolas"], "reason": leg_h.get("detail", "upstream stopped")},
            }
        )
        _RUNTIME["state"] = "degraded"
        _RUNTIME["detail"] = "waiting_on legolas"
        ctx.bus.update_health("degraded", _RUNTIME["detail"])
        return

    tracks = ctx.bus.read(bot="legolas", record_type="track", since_seq=_RUNTIME["last_seq"], limit=300)
    if not tracks:
        _RUNTIME["state"] = "ok"
        _RUNTIME["detail"] = f"Idle ({_RUNTIME['id_counter']} identities)"
        ctx.bus.update_health("ok", _RUNTIME["detail"], metrics=health()["metrics"])
        return

    frame = ctx.current_frame
    cross_thr = float(cfg.get("cross_cam_merge_threshold", 0.82))
    reentry_thr = float(cfg.get("reentry_merge_threshold", 0.86))
    reentry_win = float(cfg.get("reentry_window_sec", 1800.0))

    for tr in tracks:
        _RUNTIME["last_seq"] = max(_RUNTIME["last_seq"], tr["seq"])
        cam = tr["camera"]
        tid = tr["payload"].get("track_id")
        if tid is None:
            continue
        key = (cam, int(tid))
        ts_c = tr["ts_content"]
        fhash = tr["frame_hash"]
        bbox = tr["payload"].get("bbox") or []

        hist = None
        if frame is not None and cam in getattr(frame, "quads", {}) and len(bbox) == 4:
            hist = extract_torso_hist(frame.quads[cam], bbox)
        if hist is None or float(np.sum(hist)) == 0.0:
            # Test hook allows deterministic appearance vector in payload if no pixels
            vec = tr["payload"].get("appearance_vec")
            if vec:
                hist = np.array(vec, dtype=np.float32)

        if key in _RUNTIME["track_to_identity"]:
            iid = _RUNTIME["track_to_identity"][key]
            prof = _RUNTIME["active_profiles"].get(iid)
            if prof and hist is not None and float(np.sum(hist)) > 0.0:
                prof["hist"] = hist
                prof["last_ts"] = ts_c
                prof["camera"] = cam
            continue

        # Attempt evidence-backed match across active identities or exited re-entry cache
        best_id = None
        best_sim = 0.0
        match_kind = None
        if hist is not None and float(np.sum(hist)) > 0.0:
            for iid, prof in _RUNTIME["active_profiles"].items():
                if prof["camera"] == cam:
                    continue
                sim = hist_similarity(hist, prof["hist"])
                if sim > best_sim:
                    best_sim, best_id, match_kind = sim, iid, "cross_camera"

            if best_sim < cross_thr:
                cur_t = _parse_iso(ts_c)
                for iid, prof in list(_RUNTIME["exited_profiles"].items()):
                    prev_t = _parse_iso(prof["last_ts"])
                    if cur_t is not None and prev_t is not None and (cur_t - prev_t) > reentry_win:
                        continue
                    sim = hist_similarity(hist, prof["hist"])
                    if sim >= reentry_thr and sim > best_sim:
                        best_sim, best_id, match_kind = sim, iid, "reentry"

        if best_id is not None and (
            (match_kind == "cross_camera" and best_sim >= cross_thr)
            or (match_kind == "reentry" and best_sim >= reentry_thr)
        ):
            _RUNTIME["track_to_identity"][key] = best_id
            if match_kind == "reentry":
                _RUNTIME["active_profiles"][best_id] = _RUNTIME["exited_profiles"].pop(best_id)
            _RUNTIME["merges"] += 1
            rec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "identity_merge",
                    "camera": cam,
                    "ts_content": ts_c,
                    "frame_hash": fhash,
                    "geometry_version": tr.get("geometry_version"),
                    "speed_commanded": tr.get("speed_commanded"),
                    "speed_observed": tr.get("speed_observed"),
                    "trust": tr.get("trust", "high"),
                    "payload": {
                        "identity_id": best_id,
                        "track_id": int(tid),
                        "match_kind": match_kind,
                        "confidence": round(best_sim, 4),
                    },
                }
            )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]
        else:
            # Unsure or new person -> emit distinct identity (never merge without evidence)
            _RUNTIME["id_counter"] += 1
            new_id = f"ID-{_RUNTIME['id_counter']:04d}"
            _RUNTIME["track_to_identity"][key] = new_id
            if hist is not None and float(np.sum(hist)) > 0.0:
                _RUNTIME["active_profiles"][new_id] = {"hist": hist, "last_ts": ts_c, "camera": cam}
            _RUNTIME["splits"] += 1
            rec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "identity_split",
                    "camera": cam,
                    "ts_content": ts_c,
                    "frame_hash": fhash,
                    "geometry_version": tr.get("geometry_version"),
                    "speed_commanded": tr.get("speed_commanded"),
                    "speed_observed": tr.get("speed_observed"),
                    "trust": tr.get("trust", "high"),
                    "payload": {
                        "identity_id": new_id,
                        "track_id": int(tid),
                        "best_candidate_sim": round(best_sim, 4),
                        "reason": "insufficient_evidence_for_merge",
                    },
                }
            )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    _RUNTIME["state"] = "ok"
    _RUNTIME["detail"] = f"identities={_RUNTIME['id_counter']} merges={_RUNTIME['merges']} splits={_RUNTIME['splits']}"
    ctx.bus.update_health("ok", _RUNTIME["detail"], metrics=health()["metrics"])


def lane() -> Dict[str, Any]:
    return {
        "name": NAME,
        "owns": OWNS,
        "health": health(),
        "recent_records": list(_RUNTIME["recent_records"]),
        "errors": list(_RUNTIME["errors"][-10:]),
        "evidence": [r.get("crop_path") or r.get("frame_hash") for r in _RUNTIME["recent_records"][-10:]],
    }
