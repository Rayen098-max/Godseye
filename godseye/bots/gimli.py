"""
Gimli - Machine Health & Resource Gatekeeper Bot.
Owns FPS per camera, CPU/RAM/disk, queue depth, OpenD3D failures, focus loss, and thermal throttling.
Holds the CPU budget and the single-vision-model lock; the only bot allowed to throttle/pause Bilbo.
"""
import threading
import time
from datetime import datetime
from typing import Any, Dict
import psutil

NAME = "gimli"
OWNS = "Owns machine health (CPU, RAM, disk, FPS, OpenD3D, restarts) and holds the single-vision-model lock."

DEFAULT_CONFIG: Dict[str, Any] = {
    "cpu_high_pct": 85.0,
    "cpu_clear_pct": 68.0,
    "min_free_ram_gb": 2.0,
    "min_free_disk_gb": 2.0,
    "require_ivms_process": False,
}

_VISION_LOCK = threading.RLock()

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet sampled",
    "last_seq": 0,
    "throttled": False,
    "paused": False,
    "tick_times": [],
    "opend3d_count": 0,
    "focus_loss_count": 0,
    "player_restarts": 0,
    "recent_records": [],
    "errors": [],
}


def _ivms_running() -> bool:
    for p in psutil.process_iter(["name"]):
        try:
            if "ivms-4200.framework" in (p.info.get("name") or "").lower():
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return False


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "throttled": _RUNTIME["throttled"],
            "paused": _RUNTIME["paused"],
            "opend3d_count": _RUNTIME["opend3d_count"],
            "focus_loss_count": _RUNTIME["focus_loss_count"],
            "player_restarts": _RUNTIME["player_restarts"],
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    ctx.shared_runtime["vision_lock"] = _VISION_LOCK

    now = time.time()
    _RUNTIME["tick_times"] = [t for t in _RUNTIME["tick_times"] if now - t <= 10.0] + [now]
    fps_est = round(len(_RUNTIME["tick_times"]) / 10.0, 2)

    cpu_pct = float(ctx.shared_runtime.get("test_cpu_pct", psutil.cpu_percent(interval=None)))
    vm = psutil.virtual_memory()
    free_ram_gb = float(ctx.shared_runtime.get("test_free_ram_gb", vm.available / (1024**3)))
    free_disk_gb = float(ctx.shared_runtime.get("test_free_disk_gb", psutil.disk_usage(".").free / (1024**3)))

    # Read bilbo health/errors from log
    bilbo_recs = ctx.bus.read(bot="bilbo", since_seq=_RUNTIME["last_seq"], limit=200)
    for r in bilbo_recs:
        _RUNTIME["last_seq"] = max(_RUNTIME["last_seq"], r["seq"])
        if r["record_type"] == "error":
            cause = str(r["payload"].get("error_code") or r["payload"].get("cause") or "")
            if "OpenD3D" in cause:
                _RUNTIME["opend3d_count"] += 1
        elif r["record_type"] == "gap":
            cause = str(r["payload"].get("cause") or "")
            if "occluded" in cause or "focus" in cause:
                _RUNTIME["focus_loss_count"] += 1
        elif r["record_type"] == "resume":
            _RUNTIME["player_restarts"] += 1

    ts_c = ctx.shared_runtime.get("ts_content_grid") or datetime.now().isoformat(timespec="seconds")
    fhash = getattr(ctx.current_frame, "grid_hash", None) or "gimli-health"

    # Throttle / pause decisions
    need_throttle = (cpu_pct >= float(cfg.get("cpu_high_pct", 85.0))) or (free_ram_gb < float(cfg.get("min_free_ram_gb", 2.0)))
    clear_throttle = (cpu_pct <= float(cfg.get("cpu_clear_pct", 68.0))) and (free_ram_gb >= float(cfg.get("min_free_ram_gb", 2.0)) + 0.5)
    need_pause = free_disk_gb < float(cfg.get("min_free_disk_gb", 2.0))

    if need_throttle and not _RUNTIME["throttled"]:
        _RUNTIME["throttled"] = True
        rec = ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "throttle",
                "camera": "GRID",
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"active": True, "cpu_pct": cpu_pct, "free_ram_gb": round(free_ram_gb, 2)},
            }
        )
        if rec:
            _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]
    elif clear_throttle and _RUNTIME["throttled"]:
        _RUNTIME["throttled"] = False
        rec = ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "throttle",
                "camera": "GRID",
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"active": False, "cpu_pct": cpu_pct, "free_ram_gb": round(free_ram_gb, 2)},
            }
        )
        if rec:
            _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    if need_pause and not _RUNTIME["paused"]:
        _RUNTIME["paused"] = True
        rec = ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "pause_request",
                "camera": "GRID",
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"active": True, "free_disk_gb": round(free_disk_gb, 2)},
            }
        )
        if rec:
            _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    ivms_ok = True if not cfg.get("require_ivms_process", False) else _ivms_running()
    if not ivms_ok:
        _RUNTIME["state"] = "failed"
        _RUNTIME["detail"] = "iVMS-4200 process missing"
        _RUNTIME["errors"].append(_RUNTIME["detail"])
        ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "alert_request",
                "camera": "GRID",
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"kind": "dead_feed", "severity": "critical", "message": "iVMS-4200 process not running"},
            }
        )
    elif _RUNTIME["throttled"] or _RUNTIME["paused"]:
        _RUNTIME["state"] = "degraded"
        _RUNTIME["detail"] = f"throttled={_RUNTIME['throttled']} cpu={cpu_pct:.0f}% ram_free={free_ram_gb:.1f}GB"
    else:
        _RUNTIME["state"] = "ok"
        _RUNTIME["detail"] = f"cpu={cpu_pct:.0f}% ram_free={free_ram_gb:.1f}GB disk_free={free_disk_gb:.1f}GB fps={fps_est}"

    metrics = {**health()["metrics"], "cpu_pct": round(cpu_pct, 1), "free_ram_gb": round(free_ram_gb, 2), "free_disk_gb": round(free_disk_gb, 2), "fps_est": fps_est}
    ctx.bus.update_health(_RUNTIME["state"], _RUNTIME["detail"], metrics=metrics, last_error=(_RUNTIME["errors"][-1] if _RUNTIME["errors"] else ""))


def lane() -> Dict[str, Any]:
    return {
        "name": NAME,
        "owns": OWNS,
        "health": health(),
        "recent_records": list(_RUNTIME["recent_records"]),
        "errors": list(_RUNTIME["errors"][-10:]),
        "evidence": [r.get("frame_hash") for r in _RUNTIME["recent_records"][-10:]],
    }
