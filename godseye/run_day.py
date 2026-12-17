"""
Overnight Entry Point: One Store, One Date.
Supervises all 13 isolated bots (or Phase 1 subset via --phase 1)
and optionally serves the 13-tile FastAPI rail UI on http://127.0.0.1:8765.
"""
import argparse
import importlib
import signal
import threading
import time
from datetime import datetime
from typing import Any, Dict, Optional
import cv2

from godseye.bots import (
    aragorn, bilbo, elrond, frodo, gandalf, gimli,
    gollum, legolas, sam, saruman, sauron, theoden, treebeard,
)
from godseye.core.bot_api import make_bot_context, validate_bot_contract
from godseye.core.bus import EventBus
from godseye.core.capture import CaptureManager
from godseye.core.clock import ClockNormalizer

PHASE1_BOTS = [elrond, bilbo, legolas]
FULL_PIPELINE_ORDER = [
    gimli, elrond, bilbo, legolas,
    gollum, sam, frodo, aragorn,
    sauron, gandalf, saruman, treebeard, theoden,
]


def _reset_bot_runtime(mod: Any) -> None:
    rt = getattr(mod, "_RUNTIME", None)
    if isinstance(rt, dict):
        if "last_seq" in rt:
            rt["last_seq"] = 0
        if "state" in rt:
            rt["state"] = "ok"
        if "detail" in rt:
            rt["detail"] = "Restarted"
        if "errors" in rt and isinstance(rt["errors"], list):
            rt["errors"].clear()


def run_day_session(
    store_name: str,
    date_str: str,
    phase: str = "full",
    max_ticks: Optional[int] = None,
    test_image: Optional[str] = None,
    tick_sleep: float = 0.05,
    start_ui: bool = False,
    ui_port: int = 8765,
) -> EventBus:
    bots = PHASE1_BOTS if str(phase) == "1" else FULL_PIPELINE_ORDER
    for mod in bots:
        validate_bot_contract(mod)

    bus = EventBus(
        db_path=f"data/{store_name}_{date_str}_events.db",
        jsonl_path=f"data/{store_name}_{date_str}_events.jsonl",
    )
    capture = CaptureManager(check_foreground=(test_image is None))
    clock = ClockNormalizer()
    shared_runtime: Dict[str, Any] = {}

    static_img = cv2.imread(test_image) if test_image else None
    if test_image and static_img is None:
        raise FileNotFoundError(f"Test image not found: {test_image}")
    if static_img is not None and static_img.shape[:2] == (794, 1280):
        static_img = static_img[74:, :]

    if static_img is not None:
        class _NoOpDriver:
            def click(self, xy): return True
            def press_key(self, key): return True
            def set_speed(self, speed, cfg): return True
            def seek_to_content_ts(self, target_ts, cfg): return True
            def enter_remote_playback(self, cfg): return True
            def restart_ivms(self, cfg): return True
        shared_runtime["bilbo_driver"] = _NoOpDriver()

    ctxs = {
        mod.NAME: make_bot_context(
            mod.NAME,
            bus,
            getattr(mod, "DEFAULT_CONFIG", {}),
            store_name,
            date_str,
            capture=capture,
            clock=clock,
            shared_runtime=shared_runtime,
        )
        for mod in bots
    }
    mod_map = {m.NAME: m for m in bots}
    restart_lock = threading.Lock()

    def restart_single_bot(bot_name: str) -> Dict[str, Any]:
        with restart_lock:
            if bot_name in mod_map:
                mod_map[bot_name] = importlib.reload(mod_map[bot_name])
                _reset_bot_runtime(mod_map[bot_name])
                bus.update_health(bot_name, state="ok", detail="Single-bot restart complete", increment_restart=True)
                return {"status": "restarted", "bot": bot_name}
        return {"status": "not_in_phase", "bot": bot_name}

    if start_ui:
        from godseye.ui.rail import create_app
        import uvicorn
        app = create_app(bus, bot_modules=mod_map, restart_cb=restart_single_bot)
        ui_thread = threading.Thread(
            target=lambda: uvicorn.run(app, host="127.0.0.1", port=ui_port, log_level="warning"),
            daemon=True,
        )
        ui_thread.start()
        print(f"Godseye 13-Bot Rail UI listening at http://127.0.0.1:{ui_port}")

    running = True

    def _stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    ticks = 0
    last_cf = None
    try:
        while running:
            cf = capture.frame_from_grid_image(static_img) if static_img is not None else capture.grab()
            last_cf = cf
            for ctx in ctxs.values():
                ctx.current_frame = cf

            for name in [m.NAME for m in bots]:
                with restart_lock:
                    mod = mod_map[name]
                try:
                    mod.run(ctxs[name])
                except Exception as exc:
                    # One bot failing degrades ONLY its own output
                    bus.update_health(name, state="failed", detail=f"Exception: {exc}", last_error=str(exc))

            ticks += 1
            if ticks == 1 or ticks % 10 == 0:
                bh = mod_map["bilbo"].health()
                lh = mod_map["legolas"].health()
                print(
                    f"[tick {ticks}] bilbo={bh['metrics']['sm_state']} "
                    f"cmd={bh['metrics']['speed_commanded']}x obs={bh['metrics']['speed_observed']} "
                    f"| legolas={lh['detail']} det={lh['metrics']['detections_total']}",
                    flush=True,
                )
            if max_ticks is not None and ticks >= max_ticks:
                break
            if mod_map["bilbo"].health()["metrics"]["sm_state"] in ("DAY_DONE", "HALT"):
                break
            time.sleep(tick_sleep)
    finally:
        if last_cf is not None and mod_map["bilbo"].health()["metrics"]["sm_state"] not in ("DAY_DONE", "HALT"):
            ts_c = shared_runtime.get("ts_content_grid") or datetime.now().isoformat(timespec="seconds")
            mod_map["bilbo"].finish_day(ctxs["bilbo"], ts_c, last_cf.grid_hash)
        if "gandalf" in mod_map:
            shared_runtime["close_session"] = True
            for tail_bot in ("gandalf", "saruman", "treebeard", "theoden"):
                if tail_bot in mod_map:
                    try:
                        mod_map[tail_bot].run(ctxs[tail_bot])
                    except Exception as exc:
                        bus.update_health(tail_bot, state="failed", detail=str(exc), last_error=str(exc))
    return bus


def main() -> None:
    parser = argparse.ArgumentParser(description="Godseye Overnight Day Runner")
    parser.add_argument("--store", default="Andheri_Lux")
    parser.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--phase", default="full", choices=["1", "full"])
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--image", default=None, help="Optional static 2x2 image for dry-run")
    parser.add_argument("--ui", action="store_true", help="Serve the 13-tile FastAPI UI rail on port 8765")
    parser.add_argument("--ui-port", type=int, default=8765)
    args = parser.parse_args()

    run_day_session(
        args.store,
        args.date,
        phase=args.phase,
        max_ticks=args.max_ticks,
        test_image=args.image,
        start_ui=args.ui,
        ui_port=args.ui_port,
    )


if __name__ == "__main__":
    main()
