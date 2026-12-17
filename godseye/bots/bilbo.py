"""
Bilbo - Tablet Playback & Layout Controller Bot (v4).
Owns the tablet session: open playback, choose stores, set layout (12up / 4up / 1up),
set & verify speed, seek by content time, switch layouts between passes, and run one
unexpected-stop watchdog. Zero 5-min chunking, seam overlap, or resume-verify ladder.
"""
import os
import subprocess
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from godseye.core.clock import ClockNormalizer, ocr_text_region

NAME = "bilbo"
OWNS = "Owns tablet playback, store selection, layout switching (12up/4up/1up), speed verification, seek, and unexpected-stop recovery."

SPEED_LADDER = [1, 2, 4, 8]
LAYOUT_ORDER = ["12up", "4up", "1up"]

DEFAULT_CONFIG: Dict[str, Any] = {
    "stores": ["andheri_lux", "bandra_west"],
    "default_layout": "12up",
    "default_speed": 8,
    "tracked_layout": "4up",
    "tracked_speed": 2,
    "frozen_hash_sec": 3.0,
    "frozen_osd_sec": 5.0,
    "seek_tolerance_sec": 30.0,
    "max_recovery_attempts": 3,
    "expected_day_hours": 11.5,
    "tablet_app_package": "",
    "tablet_app_activity": "",
    "tablet_controls": {
        "play_pause_xy": None,
        "playback_tab_xy": None,
        "layout_12up_xy": None,
        "layout_4up_xy": None,
        "layout_1up_xy": None,
        "speed_buttons": {},
        "store_buttons": {},
        "timeline_bar_bbox": None,
        "grid_roi_norm": [0.0, 0.0, 1.0, 1.0],
    },
    # Kept for legacy desktop window fallback
    "ivms_exe_path": r"C:\Program Files (x86)\iVMS-4200 Site\iVMS-4200 Client\iVMS-4200.Framework.C.exe",
    "ui_controls": {
        "play_pause_xy": None,
        "speed_up_xy": None,
        "speed_down_xy": None,
        "speed_buttons": {},
        "timeline_bar_bbox": None,
        "remote_playback_tab_xy": None,
    },
    "hotkeys": {"play_pause": "space"},
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "sm_state": "IDLE",  # IDLE | ARM | CONFIGURE | RUN | SWITCH | DONE | RECOVER | HALT
    "detail": "Idle",
    "layout": "12up",
    "speed_commanded": 8,
    "speed_observed": None,
    "layouts_used": [],
    "last_grid_hash": None,
    "last_hash_change_wall": None,
    "last_content_ts": None,
    "last_content_advance_wall": None,
    "recovery_attempts": 0,
    "gaps": [],
    "open_gap": None,
    "active_seconds_covered": 0.0,
    "last_tick_wall": None,
    "last_gimli_seq": 0,
    "throttled_by_gimli": False,
    "recent_records": [],
    "errors": [],
}


class TabletPlaybackDriver:
    """Drives the Android tablet playback app via ADB TabletLink (preserves 6-verb seam)."""

    def __init__(self, tablet_link=None) -> None:
        self.tablet_link = tablet_link
        self.driver_speed = 1

    def click(self, xy: Optional[List[int]]) -> bool:
        if not xy or len(xy) != 2 or self.tablet_link is None:
            return False
        return self.tablet_link.tap(int(xy[0]), int(xy[1]))

    def press_key(self, key_name: Optional[str]) -> bool:
        if not key_name or self.tablet_link is None:
            return False
        keycode = "KEYCODE_MEDIA_PLAY_PAUSE" if key_name == "space" else str(key_name)
        return self.tablet_link.keyevent(keycode)

    def set_speed(self, speed: int, cfg: Dict[str, Any]) -> bool:
        btns = cfg.get("tablet_controls", {}).get("speed_buttons", {})
        xy = btns.get(str(speed))
        if xy:
            ok = self.click(xy)
            if ok:
                self.driver_speed = speed
            return ok
        return False

    def seek_to_content_ts(self, target_ts: datetime, cfg: Dict[str, Any]) -> bool:
        bar = cfg.get("tablet_controls", {}).get("timeline_bar_bbox")
        if not bar or len(bar) != 4:
            return False
        x1, y1, x2, y2 = bar
        sec_of_day = target_ts.hour * 3600 + target_ts.minute * 60 + target_ts.second
        frac = max(0.0, min(1.0, sec_of_day / 86400.0))
        tx = int(x1 + frac * (x2 - x1))
        ty = int((y1 + y2) / 2)
        return self.click([tx, ty])

    def enter_remote_playback(self, cfg: Dict[str, Any]) -> bool:
        self.driver_speed = 1
        return self.click(cfg.get("tablet_controls", {}).get("playback_tab_xy"))

    def restart_app(self, cfg: Dict[str, Any]) -> bool:
        self.driver_speed = 1
        if self.tablet_link is None:
            return False
        pkg = cfg.get("tablet_app_package", "")
        act = cfg.get("tablet_app_activity", "")
        if not pkg:
            return self.tablet_link.connect()
        self.tablet_link.force_stop_app(pkg)
        time.sleep(1.0)
        return self.tablet_link.launch_app(pkg, act or None)

    def set_layout(self, layout: str, cfg: Dict[str, Any]) -> bool:
        self.driver_speed = 1  # Mobile players reset speed on layout change
        key = f"layout_{layout}_xy"
        return self.click(cfg.get("tablet_controls", {}).get(key))

    def select_stores(self, stores: List[str], cfg: Dict[str, Any]) -> bool:
        smap = cfg.get("tablet_controls", {}).get("store_buttons", {})
        ok_any = False
        for s in stores:
            if s in smap:
                ok_any = self.click(smap[s]) or ok_any
                time.sleep(0.2)
        return ok_any


class LiveIVMSDriver:
    """Legacy desktop iVMS-4200 driver preserved for window fallback backend (6-verb seam)."""

    def __init__(self) -> None:
        self.driver_speed = 1

    def click(self, xy: Optional[List[int]]) -> bool:
        if not xy or len(xy) != 2:
            return False
        import pyautogui
        pyautogui.click(int(xy[0]), int(xy[1]))
        return True

    def press_key(self, key_name: Optional[str]) -> bool:
        if not key_name:
            return False
        import pyautogui
        pyautogui.press(key_name)
        return True

    def set_speed(self, speed: int, cfg: Dict[str, Any]) -> bool:
        ui = cfg.get("ui_controls", {})
        up_xy, down_xy = ui.get("speed_up_xy"), ui.get("speed_down_xy")
        if up_xy and down_xy and speed in SPEED_LADDER and self.driver_speed in SPEED_LADDER:
            steps = SPEED_LADDER.index(speed) - SPEED_LADDER.index(self.driver_speed)
            btn = up_xy if steps > 0 else down_xy
            for _ in range(abs(steps)):
                self.click(btn)
                time.sleep(0.15)
            self.driver_speed = speed
            return True
        return False

    def seek_to_content_ts(self, target_ts: datetime, cfg: Dict[str, Any]) -> bool:
        bar = cfg.get("ui_controls", {}).get("timeline_bar_bbox")
        if not bar or len(bar) != 4:
            return False
        x1, y1, x2, y2 = bar
        frac = max(0.0, min(1.0, (target_ts.hour * 3600 + target_ts.minute * 60 + target_ts.second) / 86400.0))
        return self.click([int(x1 + frac * (x2 - x1)), int((y1 + y2) / 2)])

    def enter_remote_playback(self, cfg: Dict[str, Any]) -> bool:
        self.driver_speed = 1
        return self.click(cfg.get("ui_controls", {}).get("remote_playback_tab_xy"))

    def restart_app(self, cfg: Dict[str, Any]) -> bool:
        self.driver_speed = 1
        exe = cfg.get("ivms_exe_path")
        if not exe or not os.path.exists(exe):
            return False
        subprocess.Popen([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True

    def set_layout(self, layout: str, cfg: Dict[str, Any]) -> bool:
        self.driver_speed = 1
        return True

    def select_stores(self, stores: List[str], cfg: Dict[str, Any]) -> bool:
        return True


def _get_driver(ctx):
    drv = ctx.shared_runtime.get("bilbo_driver")
    if drv is None:
        cap = ctx.capture
        tlink = getattr(getattr(cap, "backend", None), "tablet_link", None) if cap else None
        drv = TabletPlaybackDriver(tlink) if tlink is not None else LiveIVMSDriver()
        ctx.shared_runtime["bilbo_driver"] = drv
    return drv


def _emit(
    ctx,
    record_type: str,
    ts_content: str,
    frame_hash: str,
    payload: Dict[str, Any],
    store_key: Optional[str] = None,
    camera_key: str = "GRID",
    trust: str = "high",
) -> None:
    rec = ctx.bus.write(
        {
            "bot": NAME,
            "record_type": record_type,
            "store_key": store_key or ctx.store_name,
            "camera_key": camera_key,
            "layout": _RUNTIME["layout"],
            "ts_content": ts_content,
            "frame_hash": frame_hash,
            "speed_commanded": float(_RUNTIME["speed_commanded"]),
            "speed_observed": _RUNTIME["speed_observed"],
            "trust": trust,
            "payload": payload,
        }
    )
    if rec:
        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]


def _alert(ctx, kind: str, severity: str, ts_content: str, frame_hash: str, message: str, extra: Optional[Dict[str, Any]] = None) -> None:
    _emit(ctx, "alert_request", ts_content, frame_hash, {"kind": kind, "severity": severity, "message": message, **(extra or {})})


def _open_gap(ctx, start_ts: str, cause: str, frame_hash: str, cameras: List[str]) -> None:
    if _RUNTIME["open_gap"] is None:
        _RUNTIME["open_gap"] = {"start_ts": start_ts, "cause": cause, "cameras": cameras}
        _emit(ctx, "gap", start_ts, frame_hash, {"phase": "start", "status": "MISSING", "start_ts": start_ts, "cause": cause, "cameras": cameras})


def _close_gap(ctx, end_ts: str, frame_hash: str) -> None:
    g = _RUNTIME["open_gap"]
    if g is not None:
        g["end_ts"] = end_ts
        _RUNTIME["gaps"].append(dict(g))
        _emit(ctx, "gap", end_ts, frame_hash, {"phase": "end", "status": "MISSING", "start_ts": g["start_ts"], "end_ts": end_ts, "cause": g["cause"], "cameras": g["cameras"]})
        _RUNTIME["open_gap"] = None


def _read_gimli_directives(ctx) -> tuple[bool, Optional[str]]:
    recs = ctx.bus.read(bot="gimli", since_seq=_RUNTIME["last_gimli_seq"], limit=50)
    drop_layout = None
    for r in recs:
        _RUNTIME["last_gimli_seq"] = max(_RUNTIME["last_gimli_seq"], r["seq"])
        if r["record_type"] == "throttle":
            _RUNTIME["throttled_by_gimli"] = bool(r["payload"].get("active", True))
        elif r["record_type"] == "drop_layout":
            drop_layout = r["payload"].get("layout")
    return _RUNTIME["throttled_by_gimli"], drop_layout


def switch_layout_and_speed(
    ctx,
    target_layout: str,
    target_speed: int,
    ts_content: str,
    frame_hash: str,
) -> None:
    """Switches tablet layout between passes, then re-sets speed & resets speed verification window."""
    drv = _get_driver(ctx)
    cfg = ctx.config.get_all()
    clock: Optional[ClockNormalizer] = ctx.clock

    _RUNTIME["sm_state"] = "SWITCH"
    _RUNTIME["layout"] = target_layout
    if target_layout not in _RUNTIME["layouts_used"]:
        _RUNTIME["layouts_used"].append(target_layout)

    if ctx.capture is not None and hasattr(ctx.capture, "set_layout"):
        ctx.capture.set_layout(target_layout)

    drv.set_layout(target_layout, cfg)
    _RUNTIME["speed_commanded"] = int(target_speed)
    _RUNTIME["speed_observed"] = None
    drv.set_speed(int(target_speed), cfg)
    if clock is not None:
        clock.reset_speed_window()

    ctx.shared_runtime["layout"] = target_layout
    ctx.shared_runtime["speed_commanded"] = _RUNTIME["speed_commanded"]
    ctx.shared_runtime["speed_observed"] = None

    _emit(
        ctx,
        "layout_switch",
        ts_content,
        frame_hash,
        {"layout": target_layout, "speed_commanded": _RUNTIME["speed_commanded"]},
    )
    _emit(
        ctx,
        "speed_set",
        ts_content,
        frame_hash,
        {"layout": target_layout, "speed_commanded": _RUNTIME["speed_commanded"]},
    )
    _RUNTIME["sm_state"] = "RUN"


def seek_and_verify(ctx, target_ts: datetime, ts_content: str, frame_hash: str) -> bool:
    """Seeks by content time, re-sets speed, and verifies OSD clock landed within tolerance."""
    drv = _get_driver(ctx)
    cfg = ctx.config.get_all()
    clock: Optional[ClockNormalizer] = ctx.clock

    drv.seek_to_content_ts(target_ts, cfg)
    drv.set_speed(_RUNTIME["speed_commanded"], cfg)
    if clock is not None:
        clock.reset_speed_window()
    _RUNTIME["speed_observed"] = None
    ctx.shared_runtime["speed_observed"] = None

    try:
        osd_dt = datetime.fromisoformat(ts_content)
        delta = abs((osd_dt - target_ts).total_seconds())
        accepted = delta <= float(cfg.get("seek_tolerance_sec", 30.0))
    except Exception:
        delta = None
        accepted = False

    _emit(
        ctx,
        "seek",
        ts_content,
        frame_hash,
        {"target_ts": target_ts.isoformat(timespec="seconds"), "accepted": accepted, "delta_sec": delta},
    )
    return accepted


def _watchdog_recover(ctx, drv, cfg: Dict[str, Any], ts_content: str, grid_hash: str, cause: str, cameras: List[str]) -> None:
    _RUNTIME["recovery_attempts"] += 1
    attempt = _RUNTIME["recovery_attempts"]
    max_attempts = int(cfg.get("max_recovery_attempts", 3))
    _open_gap(ctx, ts_content, cause, grid_hash, cameras)
    _emit(ctx, "error", ts_content, grid_hash, {"cause": cause, "attempt": attempt})

    if attempt > max_attempts:
        _RUNTIME["sm_state"] = "HALT"
        _RUNTIME["state"] = "failed"
        _RUNTIME["detail"] = f"HALT after {max_attempts} failed recoveries ({cause})"
        _RUNTIME["errors"].append(_RUNTIME["detail"])
        kind = "cable_loss" if "cable" in cause or "link" in cause else "failed_recovery"
        _alert(ctx, kind, "critical", ts_content, grid_hash, _RUNTIME["detail"])
        ctx.bus.update_health("failed", _RUNTIME["detail"], last_error=cause)
        return

    _RUNTIME["sm_state"] = "RECOVER"
    if attempt == 1:
        drv.click(cfg.get("tablet_controls", {}).get("play_pause_xy")) or drv.press_key(cfg["hotkeys"].get("play_pause"))
    elif attempt == 2:
        drv.enter_remote_playback(cfg)
    else:
        drv.restart_app(cfg)
        drv.enter_remote_playback(cfg)

    drv.set_layout(_RUNTIME["layout"], cfg)
    drv.set_speed(_RUNTIME["speed_commanded"], cfg)
    if ctx.clock is not None:
        ctx.clock.reset_speed_window()
    _RUNTIME["sm_state"] = "RUN"


def finish_day(ctx, ts_content: str, frame_hash: str) -> Dict[str, Any]:
    cfg = ctx.config.get_all()
    if _RUNTIME["open_gap"]:
        _close_gap(ctx, ts_content, frame_hash)
    expected_sec = float(cfg.get("expected_day_hours", 11.5)) * 3600.0
    covered = _RUNTIME["active_seconds_covered"]
    cov_pct = round(min(100.0, (covered / max(1.0, expected_sec)) * 100.0), 2)
    _RUNTIME["sm_state"] = "DONE"
    payload = {
        "coverage_pct": cov_pct,
        "covered_content_sec": round(covered, 1),
        "expected_day_sec": round(expected_sec, 1),
        "layouts_used": list(_RUNTIME["layouts_used"]),
        "gaps": list(_RUNTIME["gaps"]),
    }
    _emit(ctx, "coverage", ts_content, frame_hash, payload)
    if cov_pct < 90.0:
        _alert(ctx, "coverage_gap_gt_10pct", "critical", ts_content, frame_hash, f"Coverage {cov_pct}% (<90%), {len(_RUNTIME['gaps'])} gap(s)", extra=payload)
    ctx.bus.update_health("ok", f"DONE coverage={cov_pct}%", metrics=payload)
    return payload


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "sm_state": _RUNTIME["sm_state"],
            "layout": _RUNTIME["layout"],
            "speed_commanded": _RUNTIME["speed_commanded"],
            "speed_observed": _RUNTIME["speed_observed"],
            "layouts_used": list(_RUNTIME["layouts_used"]),
            "gaps_count": len(_RUNTIME["gaps"]),
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    frame = ctx.current_frame
    drv = _get_driver(ctx)
    clock: Optional[ClockNormalizer] = ctx.clock

    # Handle unexpected USB/mirror link drop (no frame or link_ok=False)
    if frame is None or not getattr(frame, "link_ok", True):
        ts_c = ctx.shared_runtime.get("ts_content_grid") or _RUNTIME["last_content_ts"] or datetime.now().isoformat(timespec="seconds")
        fhash = getattr(frame, "grid_hash", None) or _RUNTIME["last_grid_hash"] or "link-dropped"
        cause = "cable_loss_or_link_dropped"
        if _RUNTIME["sm_state"] == "HALT":
            ctx.bus.update_health("failed", _RUNTIME["detail"], last_error=cause)
            return
        _watchdog_recover(ctx, drv, cfg, ts_c, fhash, cause, list(cfg.get("stores", [ctx.store_name])))
        return

    if _RUNTIME["sm_state"] == "HALT":
        ctx.bus.update_health("failed", _RUNTIME["detail"], last_error="HALT")
        return

    wall_ts = float(frame.wall_ts)
    grid_hash = frame.grid_hash

    # Normalize timestamps across active tiles (ensure ClockNormalizer tracks an active tile key)
    if clock is not None and frame.tiles and clock.reference_camera not in frame.tiles:
        clock.set_reference_camera(next(iter(frame.tiles)))
    tile_times: Dict[str, Dict[str, Any]] = {}
    for tkey, tile_bgr in frame.tiles.items():
        if clock is not None:
            tile_times[tkey] = clock.normalize(tkey, tile_bgr, wall_ts, speed_hint=float(_RUNTIME["speed_commanded"]))
        else:
            tile_times[tkey] = {"ts_content": datetime.fromtimestamp(wall_ts).isoformat(timespec="seconds"), "trust": "low", "ocr_ok": False}

    ref_key = clock.reference_camera if (clock and clock.reference_camera in tile_times) else next(iter(tile_times))
    ref_info = tile_times[ref_key]
    ts_content = str(ref_info["ts_content"])
    trust = str(ref_info.get("trust", "high"))
    ctx.shared_runtime["ts_content_grid"] = ts_content
    ctx.shared_runtime["tile_times"] = tile_times
    ctx.shared_runtime["cam_times"] = tile_times

    measured = clock.measured_speed() if clock else None
    _RUNTIME["speed_observed"] = measured
    ctx.shared_runtime["layout"] = _RUNTIME["layout"]
    ctx.shared_runtime["speed_commanded"] = _RUNTIME["speed_commanded"]
    ctx.shared_runtime["speed_observed"] = measured

    # Active covered content time (only while advancing)
    if _RUNTIME["last_tick_wall"] is not None and _RUNTIME["sm_state"] == "RUN":
        dt_w = max(0.0, wall_ts - _RUNTIME["last_tick_wall"])
        spd = measured if measured is not None else float(_RUNTIME["speed_commanded"])
        if grid_hash != _RUNTIME["last_grid_hash"]:
            _RUNTIME["active_seconds_covered"] += dt_w * max(0.0, spd)
    _RUNTIME["last_tick_wall"] = wall_ts

    # IDLE -> ARM -> CONFIGURE -> RUN
    if _RUNTIME["sm_state"] == "IDLE":
        _RUNTIME["sm_state"] = "ARM"
        stores = list(cfg.get("stores", [ctx.store_name]))
        init_layout = str(ctx.shared_runtime.get("requested_layout") or cfg.get("default_layout", "12up"))
        init_speed = int(ctx.shared_runtime.get("requested_speed") or cfg.get("default_speed", 8))

        drv.enter_remote_playback(cfg)
        _RUNTIME["sm_state"] = "CONFIGURE"
        drv.select_stores(stores, cfg)
        drv.set_layout(init_layout, cfg)
        drv.set_speed(init_speed, cfg)

        _RUNTIME["layout"] = init_layout
        if init_layout not in _RUNTIME["layouts_used"]:
            _RUNTIME["layouts_used"].append(init_layout)
        _RUNTIME["speed_commanded"] = init_speed
        _RUNTIME["last_grid_hash"] = grid_hash
        _RUNTIME["last_hash_change_wall"] = wall_ts
        _RUNTIME["last_content_ts"] = ts_content
        _RUNTIME["last_content_advance_wall"] = wall_ts
        _RUNTIME["sm_state"] = "RUN"

        ctx.shared_runtime["layout"] = init_layout
        ctx.shared_runtime["speed_commanded"] = init_speed
        _emit(ctx, "playback_start", ts_content, grid_hash, {"stores": stores, "layout": init_layout, "speed_commanded": init_speed}, trust=trust)
        _emit(ctx, "speed_set", ts_content, grid_hash, {"layout": init_layout, "speed_commanded": init_speed}, trust=trust)
        ctx.bus.update_health("ok", f"RUN {init_layout} @ {init_speed}x", metrics=health()["metrics"])
        return

    # Handle mid-pass layout/speed switch requests (from scheduler or Gimli)
    throttled, drop_layout = _read_gimli_directives(ctx)
    req_layout = ctx.shared_runtime.pop("requested_layout", None) or drop_layout
    req_speed = ctx.shared_runtime.pop("requested_speed", None)
    if req_layout and req_layout != _RUNTIME["layout"]:
        tgt_spd = int(req_speed or (cfg.get("tracked_speed", 2) if req_layout in ("4up", "1up") else cfg.get("default_speed", 8)))
        switch_layout_and_speed(ctx, req_layout, tgt_spd, ts_content, grid_hash)
    elif req_speed is not None and int(req_speed) != _RUNTIME["speed_commanded"]:
        _RUNTIME["speed_commanded"] = int(req_speed)
        drv.set_speed(int(req_speed), cfg)
        if clock:
            clock.reset_speed_window()
        ctx.shared_runtime["speed_commanded"] = int(req_speed)
        _emit(ctx, "speed_set", ts_content, grid_hash, {"layout": _RUNTIME["layout"], "speed_commanded": int(req_speed)}, trust=trust)

    if throttled and _RUNTIME["speed_commanded"] in SPEED_LADDER:
        idx = SPEED_LADDER.index(_RUNTIME["speed_commanded"])
        if idx > 0:
            new_spd = SPEED_LADDER[idx - 1]
            _RUNTIME["speed_commanded"] = new_spd
            drv.set_speed(new_spd, cfg)
            if clock:
                clock.reset_speed_window()
            ctx.shared_runtime["speed_commanded"] = new_spd
            _emit(ctx, "speed_set", ts_content, grid_hash, {"layout": _RUNTIME["layout"], "speed_commanded": new_spd, "throttled": True}, trust=trust)

    # Track frame/OSD movement & single unexpected-stop watchdog
    if grid_hash != _RUNTIME["last_grid_hash"]:
        _RUNTIME["last_grid_hash"] = grid_hash
        _RUNTIME["last_hash_change_wall"] = wall_ts
        if _RUNTIME["open_gap"] is not None:
            _close_gap(ctx, ts_content, grid_hash)
            _RUNTIME["recovery_attempts"] = 0

    if _RUNTIME["last_content_ts"] != ts_content:
        _RUNTIME["last_content_ts"] = ts_content
        _RUNTIME["last_content_advance_wall"] = wall_ts

    if (wall_ts - float(_RUNTIME["last_hash_change_wall"] or wall_ts)) > float(cfg.get("frozen_hash_sec", 3.0)):
        _watchdog_recover(ctx, drv, cfg, ts_content, grid_hash, "unexpected_stop_frozen_frame", list(frame.tiles.keys()))
        return

    if measured is not None:
        _emit(ctx, "speed_observed", ts_content, grid_hash, {"layout": _RUNTIME["layout"], "speed_observed": measured}, trust=trust)

    _RUNTIME["state"] = "ok"
    _RUNTIME["detail"] = f"{_RUNTIME['sm_state']} {_RUNTIME['layout']} cmd={_RUNTIME['speed_commanded']}x obs={_RUNTIME['speed_observed']}"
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
