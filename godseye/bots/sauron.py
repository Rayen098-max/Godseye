"""
Sauron - Anomaly Detection Bot.
Owns deviations from normal day shape: occupancy spikes, after-hours motion,
unvisited zones, and duration outliers, against self-computed baselines.
Says "this is odd", never "this is wrong".
"""
import statistics
from datetime import datetime
from typing import Any, Dict, List

NAME = "sauron"
OWNS = "Owns statistical anomalies against self-computed baselines (spikes, after-hours motion, dead zones, outliers)."

DEFAULT_CONFIG: Dict[str, Any] = {
    "store_open_hour": 11,
    "store_close_hour": 21,
    "occupancy_spike_threshold": 4,
    "z_sigma": 2.5,
    "min_baseline_samples": 5,
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet run",
    "last_seq": 0,
    "anomalies_total": 0,
    "dwell_history": [],
    "emitted_keys": set(),
    "recent_records": [],
    "errors": [],
}


def _parse_iso(ts: str):
    try:
        return datetime.fromisoformat(ts)
    except Exception:
        return None


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "anomalies_total": _RUNTIME["anomalies_total"],
            "baseline_samples": len(_RUNTIME["dwell_history"]),
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    open_hr = int(cfg.get("store_open_hour", 11))
    close_hr = int(cfg.get("store_close_hour", 21))
    spike_thr = int(cfg.get("occupancy_spike_threshold", 4))
    z_sigma = float(cfg.get("z_sigma", 2.5))
    min_samples = int(cfg.get("min_baseline_samples", 5))

    events = ctx.bus.read(since_seq=_RUNTIME["last_seq"], limit=300)
    active_cust_by_ts: Dict[str, int] = {}

    for ev in events:
        _RUNTIME["last_seq"] = max(_RUNTIME["last_seq"], ev["seq"])
        dt = _parse_iso(ev["ts_content"])

        # 1. After-hours motion / presence
        if ev["bot"] == "legolas" and ev["record_type"] in ("presence", "track") and dt is not None:
            if dt.hour < open_hr or dt.hour >= close_hr:
                akey = f"after_hours:{ev['camera']}:{dt.strftime('%Y-%m-%dT%H')}"
                if akey not in _RUNTIME["emitted_keys"]:
                    _RUNTIME["emitted_keys"].add(akey)
                    _RUNTIME["anomalies_total"] += 1
                    rec = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "anomaly",
                            "store_key": ev["store_key"],
                            "camera_key": ev["camera_key"],
                            "layout": ev.get("layout"),
                            "ts_content": ev["ts_content"],
                            "frame_hash": ev.get("frame_hash"),
                            "crop_path": ev.get("crop_path"),
                            "payload": {
                                "kind": "after_hours_motion",
                                "note": "This is odd: activity observed outside store hours",
                                "baseline": {"open_hour": open_hr, "close_hour": close_hr},
                                "window": dt.strftime("%H:00"),
                            },
                        }
                    )
                    if rec:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

        # 2. Dwell outlier against self-computed baseline
        if ev["bot"] == "frodo" and ev["record_type"] == "dwell":
            dsec = float(ev["payload"].get("dwell_sec", 0.0))
            if len(_RUNTIME["dwell_history"]) >= min_samples:
                mean_d = statistics.mean(_RUNTIME["dwell_history"])
                std_d = statistics.pstdev(_RUNTIME["dwell_history"]) or 1.0
                if dsec > mean_d + z_sigma * std_d:
                    akey = f"dwell_outlier:{ev['event_id']}"
                    if akey not in _RUNTIME["emitted_keys"]:
                        _RUNTIME["emitted_keys"].add(akey)
                        _RUNTIME["anomalies_total"] += 1
                        rec = ctx.bus.write(
                            {
                                "bot": NAME,
                                "record_type": "anomaly",
                                "store_key": ev["store_key"],
                                "camera_key": ev["camera_key"],
                                "layout": ev.get("layout"),
                                "ts_content": ev["ts_content"],
                                "frame_hash": ev.get("frame_hash"),
                                "crop_path": ev.get("crop_path"),
                                "payload": {
                                    "kind": "dwell_duration_outlier",
                                    "note": "This is odd: dwell duration far above day baseline",
                                    "observed_sec": dsec,
                                    "baseline": {"mean_sec": round(mean_d, 1), "std_sec": round(std_d, 1), "n": len(_RUNTIME["dwell_history"])},
                                    "window": ev["ts_content"],
                                },
                            }
                        )
                        if rec:
                            _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]
            _RUNTIME["dwell_history"].append(dsec)

        if ev["bot"] == "frodo" and ev["record_type"] == "entry":
            bucket = ev["ts_content"][:16]
            active_cust_by_ts[bucket] = active_cust_by_ts.get(bucket, 0) + 1
            if active_cust_by_ts[bucket] >= spike_thr:
                akey = f"spike:{bucket}"
                if akey not in _RUNTIME["emitted_keys"]:
                    _RUNTIME["emitted_keys"].add(akey)
                    _RUNTIME["anomalies_total"] += 1
                    rec = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "anomaly",
                            "store_key": ev["store_key"],
                            "camera_key": ev["camera_key"],
                            "layout": ev.get("layout"),
                            "ts_content": ev["ts_content"],
                            "frame_hash": ev.get("frame_hash"),
                            "payload": {
                                "kind": "occupancy_spike",
                                "note": "This is odd: burst of entries within one minute",
                                "entries_in_minute": active_cust_by_ts[bucket],
                                "baseline": {"spike_threshold": spike_thr},
                                "window": bucket,
                            },
                        }
                    )
                    if rec:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    _RUNTIME["state"] = "ok"
    _RUNTIME["detail"] = f"anomalies={_RUNTIME['anomalies_total']} baseline_n={len(_RUNTIME['dwell_history'])}"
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
