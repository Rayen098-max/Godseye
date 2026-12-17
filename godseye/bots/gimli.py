"""
Gimli - Machine & Tablet Health Gatekeeper Bot (v4).
Owns CPU/RAM/disk, mirror decode share, grabs/sec, ADB link, tablet battery & temperature,
and queue depth. Holds the single-vision-model lock and may force Bilbo to drop layout or speed.
"""
import threading
import time
from datetime import datetime
from typing import Any, Dict
import psutil

NAME = "gimli"
OWNS = "Owns machine & tablet health (CPU, RAM, disk, mirror FPS, ADB link, tablet battery/temp) and the vision lock."

DEFAULT_CONFIG: Dict[str, Any] = {
    "cpu_high_pct": 85.0,
    "cpu_clear_pct": 68.0,
    "min_free_ram_gb": 2.0,
    "min_free_disk_gb": 2.0,
    "tablet_temp_high_c": 43.0,
    "require_tablet_usb": False,
}

_VISION_LOCK = threading.RLock()

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet sampled",
    "last_seq": 0,
    "throttled": False,
    "paused": False,
    "tick_times": [],
    "tablet_telemetry": {},
    "recent_records": [],
    "errors": [],
}


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "throttled": _RUNTIME["throttled"],
            "paused": _RUNTIME["paused"],
            "tablet": dict(_RUNTIME["tablet_telemetry"]),
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    ctx.shared_runtime["vision_lock"] = _VISION_LOCK

    now = time.time()
    _RUNTIME["tick_times"] = [t for t in _RUNTIME["tick_times"] if now - t <= 10.0] + [now]
    grabs_per_sec = round(len(_RUNTIME["tick_times"]) / 10.0, 2)

    cpu_pct = float(ctx.shared_runtime.get("test_cpu_pct", psutil.cpu_percent(interval=None)))
    vm = psutil.virtual_memory()
    free_ram_gb = float(ctx.shared_runtime.get("test_free_ram_gb", vm.available / (1024**3)))
    free_disk_gb = float(ctx.shared_runtime.get("test_free_disk_gb", psutil.disk_usage(".").free / (1024**3)))

    # Tablet + USB telemetry
    tlink = getattr(getattr(ctx.capture, "backend", None), "tablet_link", None) if ctx.capture else None
    t_tel = ctx.shared_runtime.get("test_tablet_telemetry") or (tlink.device_telemetry() if tlink is not None else {"adb_state": "offline", "usb_connected": False, "mirror_fps": getattr(ctx.current_frame, "mirror_fps", 0.0), "battery_pct": None, "temp_c": None})
    _RUNTIME["tablet_telemetry"] = t_tel

    ts_c = ctx.shared_runtime.get("ts_content_grid") or datetime.now().isoformat(timespec="seconds")
    fhash = getattr(ctx.current_frame, "grid_hash", None) or "gimli-health"

    temp_c = t_tel.get("temp_c")
    temp_hot = temp_c is not None and float(temp_c) >= float(cfg.get("tablet_temp_high_c", 43.0))
    need_throttle = (cpu_pct >= float(cfg.get("cpu_high_pct", 85.0))) or (free_ram_gb < float(cfg.get("min_free_ram_gb", 2.0))) or temp_hot
    clear_throttle = (cpu_pct <= float(cfg.get("cpu_clear_pct", 68.0))) and (free_ram_gb >= float(cfg.get("min_free_ram_gb", 2.0)) + 0.5) and not temp_hot
    need_pause = free_disk_gb < float(cfg.get("min_free_disk_gb", 2.0))

    if need_throttle and not _RUNTIME["throttled"]:
        _RUNTIME["throttled"] = True
        rec = ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "throttle",
                "store_key": ctx.store_name,
                "camera_key": "GRID",
                "layout": getattr(ctx.current_frame, "layout", "12up"),
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"active": True, "cpu_pct": cpu_pct, "free_ram_gb": round(free_ram_gb, 2), "tablet_temp_c": temp_c},
            }
        )
        if rec:
            _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]
        ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "alert_request",
                "store_key": ctx.store_name,
                "camera_key": "GRID",
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"kind": "throttling", "severity": "medium", "message": f"Gimli throttling: CPU={cpu_pct:.0f}% temp={temp_c}C"},
            }
        )
    elif clear_throttle and _RUNTIME["throttled"]:
        _RUNTIME["throttled"] = False
        rec = ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "throttle",
                "store_key": ctx.store_name,
                "camera_key": "GRID",
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"active": False, "cpu_pct": cpu_pct, "free_ram_gb": round(free_ram_gb, 2)},
            }
        )
        if rec:
            _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    if need_pause and not _RUNTIME["paused"]:
        _RUNTIME["paused"] = True
        ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "pause_request",
                "store_key": ctx.store_name,
                "camera_key": "GRID",
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"active": True, "free_disk_gb": round(free_disk_gb, 2)},
            }
        )

    usb_ok = True if not cfg.get("require_tablet_usb", False) else bool(t_tel.get("usb_connected"))
    if not usb_ok:
        _RUNTIME["state"] = "failed"
        _RUNTIME["detail"] = f"USB/ADB disconnected ({t_tel.get('adb_state')})"
        _RUNTIME["errors"].append(_RUNTIME["detail"])
        ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "alert_request",
                "store_key": ctx.store_name,
                "camera_key": "GRID",
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"kind": "cable_loss", "severity": "critical", "message": _RUNTIME["detail"]},
            }
        )
    elif _RUNTIME["throttled"] or _RUNTIME["paused"]:
        _RUNTIME["state"] = "degraded"
        _RUNTIME["detail"] = f"throttled={_RUNTIME['throttled']} cpu={cpu_pct:.0f}% ram_free={free_ram_gb:.1f}GB temp={temp_c}"
    else:
        _RUNTIME["state"] = "ok"
        _RUNTIME["detail"] = f"cpu={cpu_pct:.0f}% grabs/s={grabs_per_sec} adb={t_tel.get('adb_state')} bat={t_tel.get('battery_pct')}%"

    metrics = {**health()["metrics"], "cpu_pct": round(cpu_pct, 1), "free_ram_gb": round(free_ram_gb, 2), "free_disk_gb": round(free_disk_gb, 2), "grabs_per_sec": grabs_per_sec}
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
