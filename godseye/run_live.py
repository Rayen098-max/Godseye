"""
Live Always-On Loop (v4): Door + Tablet/Feed Health Only.
"""
import argparse
import signal
import time
from datetime import datetime
from typing import Optional
import cv2

from godseye.bots import bilbo, elrond, gimli, legolas, theoden
from godseye.core.bot_api import make_bot_context, validate_bot_contract
from godseye.core.bus import EventBus
from godseye.core.capture import CaptureManager
from godseye.core.clock import ClockNormalizer


def run_live_loop(
    store_key: str,
    date_str: str,
    backend: str = "tablet",
    layout: str = "12up",
    max_ticks: Optional[int] = None,
    test_image: Optional[str] = None,
    interval_sec: float = 1.0,
) -> None:
    for mod in (gimli, bilbo, elrond, legolas, theoden):
        validate_bot_contract(mod)

    bus = EventBus(
        db_path=f"data/{store_key}_{date_str}_live_events.db",
        jsonl_path=f"data/{store_key}_{date_str}_live_events.jsonl",
    )
    capture = CaptureManager(backend=backend, layout=layout, check_foreground=(test_image is None))
    clock = ClockNormalizer()
    shared_runtime = {"requested_layout": layout, "requested_speed": 8}

    static_img = cv2.imread(test_image) if test_image else None
    if static_img is not None:
        class _NoOpDriver:
            def click(self, xy): return True
            def press_key(self, key): return True
            def set_speed(self, speed, cfg): return True
            def seek_to_content_ts(self, target_ts, cfg): return True
            def enter_remote_playback(self, cfg): return True
            def restart_app(self, cfg): return True
            def set_layout(self, layout, cfg): return True
            def select_stores(self, stores, cfg): return True
        shared_runtime["bilbo_driver"] = _NoOpDriver()

    ctxs = {
        m.NAME: make_bot_context(m.NAME, bus, m.DEFAULT_CONFIG, store_key, date_str, capture=capture, clock=clock, shared_runtime=shared_runtime)
        for m in (gimli, bilbo, elrond, legolas, theoden)
    }

    signal.signal(signal.SIGINT, lambda s, f: None)
    ticks = 0
    while True:
        cf = capture.frame_from_grid_image(static_img, layout=layout) if static_img is not None else capture.grab()
        for ctx in ctxs.values():
            ctx.current_frame = cf

        for m in (gimli, bilbo, elrond, legolas, theoden):
            m.run(ctxs[m.NAME])

        ticks += 1
        if max_ticks is not None and ticks >= max_ticks:
            break
        time.sleep(interval_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Godseye v4 Always-On Live Watcher")
    parser.add_argument("--store", default="andheri_lux")
    parser.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--backend", default="tablet", choices=["tablet", "window"])
    parser.add_argument("--layout", default="12up", choices=["12up", "4up", "1up"])
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--image", default=None)
    args = parser.parse_args()
    run_live_loop(args.store, args.date, backend=args.backend, layout=args.layout, max_ticks=args.max_ticks, test_image=args.image)


if __name__ == "__main__":
    main()
