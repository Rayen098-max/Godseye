"""
Live Always-On Loop: Door + Feed Health Only.
Runs lightweight monitoring (Gimli + Bilbo watch + Elrond + Legolas presence + Theoden)
without heavy crop/audit pipelines so daytime laptop usage stays responsive.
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
    store_name: str,
    date_str: str,
    max_ticks: Optional[int] = None,
    test_image: Optional[str] = None,
    interval_sec: float = 1.0,
) -> None:
    for mod in (gimli, elrond, bilbo, legolas, theoden):
        validate_bot_contract(mod)

    bus = EventBus(
        db_path=f"data/{store_name}_{date_str}_live_events.db",
        jsonl_path=f"data/{store_name}_{date_str}_live_events.jsonl",
    )
    capture = CaptureManager(check_foreground=(test_image is None))
    clock = ClockNormalizer()
    shared_runtime = {}

    static_img = cv2.imread(test_image) if test_image else None
    if static_img is not None and static_img.shape[:2] == (794, 1280):
        static_img = static_img[74:, :]

    ctxs = {
        m.NAME: make_bot_context(m.NAME, bus, m.DEFAULT_CONFIG, store_name, date_str, capture=capture, clock=clock, shared_runtime=shared_runtime)
        for m in (gimli, elrond, bilbo, legolas, theoden)
    }
    # Force presence-only low-CPU watch in live mode
    shared_runtime["speed_commanded"] = 4.0

    running = True
    signal.signal(signal.SIGINT, lambda s, f: None)
    ticks = 0
    while running:
        cf = capture.frame_from_grid_image(static_img) if static_img is not None else capture.grab()
        for ctx in ctxs.values():
            ctx.current_frame = cf

        gimli.run(ctxs["gimli"])
        elrond.run(ctxs["elrond"])
        bilbo.run(ctxs["bilbo"])
        legolas.run(ctxs["legolas"])
        theoden.run(ctxs["theoden"])

        ticks += 1
        if max_ticks is not None and ticks >= max_ticks:
            break
        time.sleep(interval_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Godseye Always-On Live Watcher (Door + Feed Health)")
    parser.add_argument("--store", default="Andheri_Lux")
    parser.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--image", default=None)
    args = parser.parse_args()
    run_live_loop(args.store, args.date, max_ticks=args.max_ticks, test_image=args.image)


if __name__ == "__main__":
    main()
