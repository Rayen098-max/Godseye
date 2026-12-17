"""
Bilbo - Playback Controller Bot.
Owns getting footage onto the machine: window focus, Remote Playback, speed, chunk boundaries, and restarts.
Never interprets a frame for person/SOP content.
"""
import os
import subprocess
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from godseye.core.capture import check_ivms_foreground, detect_opend3d_quadrant
from godseye.core.clock import ClockNormalizer, ocr_text_region

NAME = "bilbo"
OWNS = "Owns getting iVMS-4200 playback onto the machine: focus, Remote Playback, speed, 4:30 chunk cuts, seams, and recovery."

SPEED_LADDER = [1, 2, 4, 8, 16]

DEFAULT_CONFIG: Dict[str, Any] = {
    "planned_cut_wall_sec": 270.0,  # 4:30 proactive cut before ~5:00 player limit
    "overlap_content_sec": 45.0,    # 30-60s seam overlap
    "frozen_hash_sec": 2.0,
    "frozen_osd_sec": 4.0,
    "resume_verify_min_content_sec": 5.0,
    "resume_verify_timeout_wall_sec": 12.0,
    "max_recovery_attempts": 3,
    "expected_day_hours": 11.5,
    "default_speed": 16,
    "occupied_speed": 4,
    "tracked_speed": 2,
    "motion_spike_threshold": 0.06,
    "whitelisted_dialogs": ["tip", "notice", "playback finished"],
    "ivms_exe_path": r"C:\Program Files (x86)\iVMS-4200 Site\iVMS-4200 Client\iVMS-4200.Framework.C.exe",
    "vault_service_name": "Godseye-iVMS-4200",
    "vault_username": "",
    "ui_controls": {
        "play_pause_xy": None,
        "speed_dropdown_xy": None,
        "speed_up_xy": None,
        "speed_down_xy": None,
        "speed_buttons": {},
        "timeline_bar_bbox": None,
        "remote_playback_tab_xy": None,
        "progress_end_roi": [0.85, 0.93, 0.99, 0.99],
        "player_clock_roi": [0.05, 0.93, 0.30, 0.99],
        "dialog_roi": [0.25, 0.25, 0.75, 0.75],
    },
    "hotkeys": {
        "play_pause": "space",
        "speed_up": None,
        "speed_down": None,
    },
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "sm_state": "IDLE",
    "detail": "Idle",
    "speed_commanded": 1,
    "speed_observed": None,
    "chunk_index": 0,
    "chunk_start_wall": None,
    "last_grid_hash": None,
    "last_hash_change_wall": None,
    "last_content_ts": None,
    "last_content_advance_wall": None,
    "last_player_clock_text": None,
    "last_player_clock_wall": None,
    "recovery_attempts": 0,
    "opend3d_retries": {},
    "missing_cameras": set(),
    "gaps": [],
    "open_gap": None,
    "active_seconds_covered": 0.0,
    "last_tick_wall": None,
    "last_gimli_seq": 0,
    "last_relook_seq": 0,
    "throttled_by_gimli": False,
    "recent_records": [],
    "errors": [],
}


class LiveIVMSDriver:
    """Drives iVMS-4200 using calibrated UI coordinates, hotkeys, and keyring vault."""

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
        up_xy = ui.get("speed_up_xy")
        down_xy = ui.get("speed_down_xy")
        if up_xy and down_xy and speed in SPEED_LADDER and self.driver_speed in SPEED_LADDER:
            cur_idx = SPEED_LADDER.index(self.driver_speed)
            tgt_idx = SPEED_LADDER.index(speed)
            steps = tgt_idx - cur_idx
            btn = up_xy if steps > 0 else down_xy
            for _ in range(abs(steps)):
                self.click(btn)
                time.sleep(0.15)
            self.driver_speed = speed
            return True

        btns = ui.get("speed_buttons", {})
        target = btns.get(str(speed))
        if target and len(set(tuple(v) for v in btns.values() if v)) > 1:
            ok = self.click(target)
            if ok:
                self.driver_speed = speed
            return ok
        return False

    def seek_to_content_ts(self, target_ts: datetime, cfg: Dict[str, Any]) -> bool:
        bar = cfg.get("ui_controls", {}).get("timeline_bar_bbox")
        if not bar or len(bar) != 4:
            return False
        # Map time of day (e.g., 10:30-22:00 or 00:00-24:00) proportionally on calibrated timeline bar
        x1, y1, x2, y2 = bar
        sec_of_day = target_ts.hour * 3600 + target_ts.minute * 60 + target_ts.second
        frac = max(0.0, min(1.0, sec_of_day / 86400.0))
        tx = int(x1 + frac * (x2 - x1))
        ty = int((y1 + y2) / 2)
        import pyautogui
        pyautogui.click(tx, ty)
        return True

    def enter_remote_playback(self, cfg: Dict[str, Any]) -> bool:
        self.driver_speed = 1
        return self.click(cfg.get("ui_controls", {}).get("remote_playback_tab_xy"))

    def restart_ivms(self, cfg: Dict[str, Any]) -> bool:
        self.driver_speed = 1
        exe = cfg.get("ivms_exe_path")
        if not exe or not os.path.exists(exe):
            return False
        subprocess.Popen([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(5.0)
        # Try Windows Credential Manager via keyring
        user = cfg.get("vault_username", "")
        svc = cfg.get("vault_service_name", "Godseye-iVMS-4200")
        pwd = None
        if user:
            try:
                import keyring
                pwd = keyring.get_password(svc, user)
            except Exception:
                pwd = os.getenv("IVMS_PASSWORD")
        if pwd:
            import pyautogui
            pyautogui.write(pwd, interval=0.03)
            pyautogui.press("enter")
        return True


def _get_driver(ctx):
    drv = ctx.shared_runtime.get("bilbo_driver")
    if drv is None:
        drv = LiveIVMSDriver()
        ctx.shared_runtime["bilbo_driver"] = drv
    return drv


def _emit(ctx, record_type: str, camera: str, ts_content: str, frame_hash: str, payload: Dict[str, Any], trust: str = "high") -> None:
    rec = ctx.bus.write(
        {
            "bot": NAME,
            "record_type": record_type,
            "camera": camera,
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


def _alert(ctx, kind: str, severity: str, camera: str, ts_content: str, frame_hash: str, message: str, extra: Optional[Dict[str, Any]] = None) -> None:
    _emit(
        ctx,
        "alert_request",
        camera,
        ts_content,
        frame_hash,
        {"kind": kind, "severity": severity, "message": message, **(extra or {})},
    )


def _open_gap(ctx, camera: str, start_ts: str, cause: str, frame_hash: str) -> None:
    if _RUNTIME["open_gap"] is None:
        _RUNTIME["open_gap"] = {"camera": camera, "start_ts": start_ts, "cause": cause}
        _emit(ctx, "gap", camera, start_ts, frame_hash, {"phase": "start", "start_ts": start_ts, "cause": cause})


def _close_gap(ctx, end_ts: str, frame_hash: str) -> None:
    g = _RUNTIME["open_gap"]
    if g is not None:
        g["end_ts"] = end_ts
        _RUNTIME["gaps"].append(dict(g))
        _emit(
            ctx,
            "gap",
            g["camera"],
            end_ts,
            frame_hash,
            {"phase": "end", "start_ts": g["start_ts"], "end_ts": end_ts, "cause": g["cause"]},
        )
        _RUNTIME["open_gap"] = None


def _read_external_directives(ctx) -> Tuple[bool, bool, bool]:
    """Reads ONLY gimli throttle/pause and re_look_request records from the log."""
    gimli_recs = ctx.bus.read(bot="gimli", since_seq=_RUNTIME["last_gimli_seq"], limit=50)
    pause_req = False
    for r in gimli_recs:
        _RUNTIME["last_gimli_seq"] = max(_RUNTIME["last_gimli_seq"], r["seq"])
        if r["record_type"] == "throttle":
            _RUNTIME["throttled_by_gimli"] = bool(r["payload"].get("active", True))
        elif r["record_type"] == "pause_request":
            pause_req = bool(r["payload"].get("active", True))

    relook_recs = ctx.bus.read(record_type="re_look_request", since_seq=_RUNTIME["last_relook_seq"], limit=20)
    relook = False
    for r in relook_recs:
        _RUNTIME["last_relook_seq"] = max(_RUNTIME["last_relook_seq"], r["seq"])
        relook = True

    return _RUNTIME["throttled_by_gimli"], pause_req, relook


def _choose_target_speed(cfg: Dict[str, Any], max_motion: float, throttled: bool, relook: bool, occupied_hint: bool) -> int:
    if relook:
        target = int(cfg.get("tracked_speed", 2))
    elif occupied_hint or max_motion >= float(cfg.get("motion_spike_threshold", 0.06)):
        target = int(cfg.get("tracked_speed", 2))
    elif max_motion >= 0.015:
        target = int(cfg.get("occupied_speed", 4))
    else:
        target = int(cfg.get("default_speed", 16))

    if throttled and target in SPEED_LADDER:
        idx = SPEED_LADDER.index(target)
        target = SPEED_LADDER[max(0, idx - 1)]
    return target


def _recover_step(ctx, drv, cfg: Dict[str, Any], ts_content: str, grid_hash: str, cause: str) -> None:
    _RUNTIME["recovery_attempts"] += 1
    attempt = _RUNTIME["recovery_attempts"]
    max_attempts = int(cfg.get("max_recovery_attempts", 3))
    _open_gap(ctx, "GRID", ts_content, cause, grid_hash)
    _emit(ctx, "error", "GRID", ts_content, grid_hash, {"cause": cause, "attempt": attempt})

    if attempt > max_attempts:
        _RUNTIME["sm_state"] = "HALT"
        _RUNTIME["state"] = "failed"
        _RUNTIME["detail"] = f"Halted after {max_attempts} failed recoveries ({cause})"
        _RUNTIME["errors"].append(_RUNTIME["detail"])
        _alert(ctx, "failed_recovery", "critical", "GRID", ts_content, grid_hash, _RUNTIME["detail"])
        return

    _RUNTIME["sm_state"] = "RECOVER"
    overlap = float(cfg.get("overlap_content_sec", 45.0))
    last_dt = None
    if _RUNTIME["last_content_ts"]:
        try:
            last_dt = datetime.fromisoformat(_RUNTIME["last_content_ts"]) - timedelta(seconds=overlap)
        except ValueError:
            last_dt = None

    # Escalating retry ladder (Section 6.6)
    if attempt == 1:
        drv.click(cfg["ui_controls"].get("play_pause_xy")) or drv.press_key(cfg["hotkeys"].get("play_pause"))
        if last_dt:
            drv.seek_to_content_ts(last_dt, cfg)
    elif attempt == 2:
        drv.press_key(cfg["hotkeys"].get("play_pause"))
        drv.enter_remote_playback(cfg)
        if last_dt:
            drv.seek_to_content_ts(last_dt, cfg)
    else:
        drv.restart_ivms(cfg)
        drv.enter_remote_playback(cfg)
        if last_dt:
            drv.seek_to_content_ts(last_dt, cfg)

    drv.set_speed(_RUNTIME["speed_commanded"], cfg)
    _RUNTIME["sm_state"] = "VERIFY"
    _RUNTIME["verify_start_wall"] = time.time()
    _RUNTIME["verify_start_content_ts"] = _RUNTIME["last_content_ts"]


def finish_day(ctx, ts_content: str, frame_hash: str) -> Dict[str, Any]:
    """Closes session (DAY_DONE) and reports coverage % with every gap listed."""
    cfg = ctx.config.get_all()
    if _RUNTIME["open_gap"]:
        _close_gap(ctx, ts_content, frame_hash)
    expected_sec = float(cfg.get("expected_day_hours", 11.5)) * 3600.0
    covered = _RUNTIME["active_seconds_covered"]
    cov_pct = round(min(100.0, (covered / max(1.0, expected_sec)) * 100.0), 2)
    _RUNTIME["sm_state"] = "DAY_DONE"
    payload = {
        "coverage_pct": cov_pct,
        "covered_content_sec": round(covered, 1),
        "expected_day_sec": round(expected_sec, 1),
        "missing_cameras": sorted(_RUNTIME["missing_cameras"]),
        "gaps": list(_RUNTIME["gaps"]),
        "chunks": _RUNTIME["chunk_index"],
    }
    _emit(ctx, "coverage", "GRID", ts_content, frame_hash, payload)
    if cov_pct < 90.0:
        _alert(
            ctx,
            "coverage_gap_gt_10pct",
            "critical",
            "GRID",
            ts_content,
            frame_hash,
            f"Day coverage {cov_pct}% (<90%), {len(_RUNTIME['gaps'])} gap(s)",
            extra=payload,
        )
    ctx.bus.update_health("ok", f"DAY_DONE coverage={cov_pct}%", metrics=payload)
    return payload


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "sm_state": _RUNTIME["sm_state"],
            "chunk_index": _RUNTIME["chunk_index"],
            "speed_commanded": _RUNTIME["speed_commanded"],
            "speed_observed": _RUNTIME["speed_observed"],
            "missing_cameras": sorted(_RUNTIME["missing_cameras"]),
            "gaps_count": len(_RUNTIME["gaps"]),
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

    if _RUNTIME["sm_state"] == "HALT":
        ctx.bus.update_health("failed", _RUNTIME["detail"], last_error="HALT")
        return

    drv = _get_driver(ctx)
    clock: Optional[ClockNormalizer] = ctx.clock
    wall_ts = float(frame.wall_ts)
    grid_hash = frame.grid_hash

    # Normalize timestamps for all 4 quadrants
    cam_times: Dict[str, Dict[str, Any]] = {}
    ocr_fn = ctx.shared_runtime.get("ocr_fn")
    for cam, quad in frame.quads.items():
        if clock is not None:
            cam_times[cam] = clock.normalize(cam, quad, wall_ts, speed_hint=float(_RUNTIME["speed_commanded"]))
        else:
            cam_times[cam] = {"ts_content": datetime.fromtimestamp(wall_ts).isoformat(timespec="seconds"), "trust": "low", "ocr_ok": False}

    ref_cam = clock.reference_camera if clock else "Camera_08"
    ref_info = cam_times.get(ref_cam, next(iter(cam_times.values())))
    ts_content = str(ref_info["ts_content"])
    trust = str(ref_info.get("trust", "high"))
    ctx.shared_runtime["ts_content_grid"] = ts_content
    ctx.shared_runtime["cam_times"] = cam_times

    # Update measured speed from >= 20 samples
    measured = clock.measured_speed() if clock else None
    _RUNTIME["speed_observed"] = measured
    ctx.shared_runtime["speed_commanded"] = _RUNTIME["speed_commanded"]
    ctx.shared_runtime["speed_observed"] = measured

    # Track active covered seconds only when playback is advancing
    if _RUNTIME["last_tick_wall"] is not None and _RUNTIME["sm_state"] == "WATCH":
        dt_w = max(0.0, wall_ts - _RUNTIME["last_tick_wall"])
        spd = measured if measured is not None else float(_RUNTIME["speed_commanded"])
        if frame.grid_hash != _RUNTIME["last_grid_hash"]:
            _RUNTIME["active_seconds_covered"] += dt_w * max(0.0, spd)
    _RUNTIME["last_tick_wall"] = wall_ts

    # Initial ARM -> PLAY -> WATCH transition
    if _RUNTIME["sm_state"] == "IDLE":
        _RUNTIME["sm_state"] = "ARM"
        target_spd = int(cfg.get("default_speed", 16))
        _RUNTIME["speed_commanded"] = target_spd
        ctx.shared_runtime["speed_commanded"] = target_spd
        drv.set_speed(target_spd, cfg)
        _RUNTIME["chunk_index"] += 1
        _RUNTIME["chunk_start_wall"] = wall_ts
        _RUNTIME["last_grid_hash"] = grid_hash
        _RUNTIME["last_hash_change_wall"] = wall_ts
        _RUNTIME["last_content_ts"] = ts_content
        _RUNTIME["last_content_advance_wall"] = wall_ts
        _RUNTIME["sm_state"] = "WATCH"
        _emit(
            ctx,
            "chunk_start",
            "GRID",
            ts_content,
            grid_hash,
            {"chunk_index": _RUNTIME["chunk_index"], "speed_commanded": target_spd},
            trust=trust,
        )
        _emit(ctx, "speed_set", "GRID", ts_content, grid_hash, {"speed_commanded": target_spd}, trust=trust)
        ctx.bus.update_health("ok", f"Chunk {_RUNTIME['chunk_index']} started at {target_spd}x")
        return

    # Track frame hash & OSD clock movement
    if grid_hash != _RUNTIME["last_grid_hash"]:
        _RUNTIME["last_grid_hash"] = grid_hash
        _RUNTIME["last_hash_change_wall"] = wall_ts

    content_advanced = _RUNTIME["last_content_ts"] != ts_content
    if content_advanced:
        _RUNTIME["last_content_ts"] = ts_content
        _RUNTIME["last_content_advance_wall"] = wall_ts

    # VERIFY state after cut/recovery: require OSD advance > 5s content
    if _RUNTIME["sm_state"] == "VERIFY":
        start_c = _RUNTIME.get("verify_start_content_ts")
        advanced_sec = 0.0
        if start_c:
            try:
                advanced_sec = (datetime.fromisoformat(ts_content) - datetime.fromisoformat(start_c)).total_seconds()
            except ValueError:
                advanced_sec = 0.0
        if advanced_sec > float(cfg.get("resume_verify_min_content_sec", 5.0)):
            _RUNTIME["recovery_attempts"] = 0
            _close_gap(ctx, ts_content, grid_hash)
            drv.set_speed(_RUNTIME["speed_commanded"], cfg)
            _RUNTIME["sm_state"] = "WATCH"
            _emit(
                ctx,
                "resume",
                "GRID",
                ts_content,
                grid_hash,
                {"advanced_content_sec": advanced_sec, "chunk_index": _RUNTIME["chunk_index"]},
                trust=trust,
            )
        elif (wall_ts - float(_RUNTIME.get("verify_start_wall", wall_ts))) > float(cfg.get("resume_verify_timeout_wall_sec", 12.0)):
            _recover_step(ctx, drv, cfg, ts_content, grid_hash, "resume_failed_osd_stalled")
            return

    # Per-quadrant OpenD3D 24586 detection
    for cam, quad in frame.quads.items():
        is_d3d, d3d_msg = detect_opend3d_quadrant(quad, ocr_fn=ocr_fn)
        if is_d3d:
            retries = _RUNTIME["opend3d_retries"].get(cam, 0) + 1
            _RUNTIME["opend3d_retries"][cam] = retries
            _RUNTIME["missing_cameras"].add(cam)
            _emit(
                ctx,
                "error",
                cam,
                ts_content,
                frame.quad_hashes[cam],
                {"error_code": "OpenD3D_24586", "detail": d3d_msg, "retry": retries},
                trust="high",
            )
            _emit(
                ctx,
                "gap",
                cam,
                ts_content,
                frame.quad_hashes[cam],
                {"phase": "missing", "camera": cam, "cause": "OpenD3D_24586"},
            )
            if retries == 1:
                # Retry channel once per Section 6.7
                drv.click(cfg["ui_controls"].get("play_pause_xy"))
            else:
                _alert(
                    ctx,
                    "dead_feed",
                    "critical",
                    cam,
                    ts_content,
                    frame.quad_hashes[cam],
                    f"{cam} OpenD3D 24586 persisted; marked MISSING; switch iVMS to software decode",
                )

    # Cutoff & failure detection in Section 6.4 priority order
    if _RUNTIME["sm_state"] == "WATCH":
        # 1. End of playback toast / progress bar
        toast_txt, _ = ocr_text_region(frame.full_bgr, tuple(cfg["ui_controls"].get("progress_end_roi", [0.85, 0.93, 0.99, 0.99])), ocr_fn=ocr_fn)
        if "playback ended" in toast_txt.lower() or "end of playback" in toast_txt.lower():
            finish_day(ctx, ts_content, grid_hash)
            return

        # 2. Frame hash unchanged > 2s
        if wall_ts - float(_RUNTIME["last_hash_change_wall"] or wall_ts) > float(cfg.get("frozen_hash_sec", 2.0)):
            _recover_step(ctx, drv, cfg, ts_content, grid_hash, "frozen_frame_hash")
            return

        # 3. OSD clock stopped while state is PLAY/WATCH
        if wall_ts - float(_RUNTIME["last_content_advance_wall"] or wall_ts) > float(cfg.get("frozen_osd_sec", 4.0)):
            _recover_step(ctx, drv, cfg, ts_content, grid_hash, "osd_clock_stopped")
            return

        # 4. Player clock text stopped (if configured/readable)
        p_txt, _ = ocr_text_region(frame.full_bgr, tuple(cfg["ui_controls"].get("player_clock_roi", [0.05, 0.93, 0.30, 0.99])), ocr_fn=ocr_fn)
        if p_txt.strip():
            if _RUNTIME["last_player_clock_text"] == p_txt.strip():
                if wall_ts - float(_RUNTIME["last_player_clock_wall"] or wall_ts) > float(cfg.get("frozen_osd_sec", 4.0)):
                    _recover_step(ctx, drv, cfg, ts_content, grid_hash, "player_clock_stopped")
                    return
            else:
                _RUNTIME["last_player_clock_text"] = p_txt.strip()
                _RUNTIME["last_player_clock_wall"] = wall_ts

        # 5. Unknown dialog OCR (optional hook via shared_runtime or dialog_roi)
        dlg_text = ctx.shared_runtime.get("dialog_ocr_text", "")
        if dlg_text:
            wl = [w.lower() for w in cfg.get("whitelisted_dialogs", [])]
            if not any(w in dlg_text.lower() for w in wl):
                _RUNTIME["sm_state"] = "HALT"
                _RUNTIME["state"] = "failed"
                _RUNTIME["detail"] = f"Unknown dialog halted playback: {dlg_text}"
                _alert(ctx, "unknown_dialog", "critical", "GRID", ts_content, grid_hash, _RUNTIME["detail"])
                return

        # 6. OSD clock jumped to present (silent live fallback)
        if ref_info.get("ocr_ok") and clock is not None:
            try:
                osd_dt = datetime.fromisoformat(str(ref_info.get("ts_osd_raw")))
                if clock.looks_like_live_fallback(osd_dt, datetime.fromtimestamp(wall_ts)):
                    _recover_step(ctx, drv, cfg, ts_content, grid_hash, "silent_fallback_to_live")
                    return
            except Exception:
                pass

        # 7. Window title bar / foreground occlusion check
        fg_ok, fg_detail = (frame.foreground_ok, frame.foreground_detail)
        if not fg_ok:
            _open_gap(ctx, "GRID", ts_content, f"occluded_focus_lost:{fg_detail}", grid_hash)
            drv.press_key(cfg["hotkeys"].get("play_pause"))
            check_ivms_foreground()
            _RUNTIME["state"] = "degraded"
            _RUNTIME["detail"] = f"Window occluded ({fg_detail})"
            ctx.bus.update_health("degraded", _RUNTIME["detail"], last_error=fg_detail)
            return

        # Planned proactive cut at 4:30 (270s) wall clock
        chunk_elapsed = wall_ts - float(_RUNTIME["chunk_start_wall"] or wall_ts)
        if chunk_elapsed >= float(cfg.get("planned_cut_wall_sec", 270.0)):
            _RUNTIME["sm_state"] = "CUT"
            _emit(
                ctx,
                "cut",
                "GRID",
                ts_content,
                grid_hash,
                {"chunk_index": _RUNTIME["chunk_index"], "chunk_wall_sec": round(chunk_elapsed, 2), "planned": True},
                trust=trust,
            )
            drv.click(cfg["ui_controls"].get("play_pause_xy")) or drv.press_key(cfg["hotkeys"].get("play_pause"))
            _RUNTIME["sm_state"] = "REPLAY"
            overlap = float(cfg.get("overlap_content_sec", 45.0))
            try:
                seek_dt = datetime.fromisoformat(ts_content) - timedelta(seconds=overlap)
                drv.seek_to_content_ts(seek_dt, cfg)
            except ValueError:
                pass
            drv.click(cfg["ui_controls"].get("play_pause_xy")) or drv.press_key(cfg["hotkeys"].get("play_pause"))
            drv.set_speed(_RUNTIME["speed_commanded"], cfg)
            _RUNTIME["chunk_index"] += 1
            _RUNTIME["chunk_start_wall"] = wall_ts
            _RUNTIME["verify_start_wall"] = wall_ts
            _RUNTIME["verify_start_content_ts"] = ts_content
            _RUNTIME["sm_state"] = "VERIFY"
            _emit(
                ctx,
                "chunk_start",
                "GRID",
                ts_content,
                grid_hash,
                {"chunk_index": _RUNTIME["chunk_index"], "overlap_sec": overlap, "speed_commanded": _RUNTIME["speed_commanded"]},
                trust=trust,
            )
            return

        # Adaptive speed policy (Section 6.5)
        throttled, pause_req, relook = _read_external_directives(ctx)
        if pause_req:
            _RUNTIME["sm_state"] = "PAUSE"
            drv.press_key(cfg["hotkeys"].get("play_pause"))
            _open_gap(ctx, "GRID", ts_content, "gimli_pause_request", grid_hash)
            ctx.bus.update_health("degraded", "Paused by Gimli", metrics={"sm_state": "PAUSE"})
            return

        max_motion = max(frame.motion_ratios.values()) if frame.motion_ratios else 0.0
        occupied_hint = bool(ctx.shared_runtime.get("occupied_hint", False))
        desired_speed = _choose_target_speed(cfg, max_motion, throttled, relook, occupied_hint)
        if desired_speed != _RUNTIME["speed_commanded"]:
            _RUNTIME["speed_commanded"] = desired_speed
            ctx.shared_runtime["speed_commanded"] = desired_speed
            drv.set_speed(desired_speed, cfg)
            if clock:
                clock.reset_speed_window()
            _emit(ctx, "speed_set", "GRID", ts_content, grid_hash, {"speed_commanded": desired_speed, "throttled": throttled}, trust=trust)

        if measured is not None:
            _emit(ctx, "speed_observed", "GRID", ts_content, grid_hash, {"speed_observed": measured}, trust=trust)

    _RUNTIME["state"] = "ok"
    _RUNTIME["detail"] = f"{_RUNTIME['sm_state']} chunk={_RUNTIME['chunk_index']} cmd={_RUNTIME['speed_commanded']}x obs={_RUNTIME['speed_observed']}"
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
