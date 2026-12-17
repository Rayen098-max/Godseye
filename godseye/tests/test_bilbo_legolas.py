"""Section 13 Tests 6, 7, 9, 10: Grid mode 0 IDs, Tile mode speed gate, layout switch speed reverify, USB cable pull."""
from datetime import datetime, timedelta
import numpy as np

from godseye.bots import bilbo, legolas, theoden
from godseye.core.bot_api import make_bot_context
from godseye.core.bus import EventBus
from godseye.core.capture import CaptureManager
from godseye.core.clock import ClockNormalizer


class FakeTabletDriver:
    def __init__(self):
        self.calls = []
        self.driver_speed = 1

    def click(self, xy):
        self.calls.append(("click", xy))
        return True

    def press_key(self, key):
        self.calls.append(("key", key))
        return True

    def set_speed(self, speed, cfg):
        self.calls.append(("set_speed", speed))
        self.driver_speed = speed
        return True

    def seek_to_content_ts(self, target_ts, cfg):
        self.calls.append(("seek", target_ts.isoformat()))
        return True

    def enter_remote_playback(self, cfg):
        self.calls.append(("enter_playback",))
        return True

    def restart_app(self, cfg):
        self.calls.append(("restart_app",))
        return True

    def set_layout(self, layout, cfg):
        self.calls.append(("set_layout", layout))
        self.driver_speed = 1
        return True

    def select_stores(self, stores, cfg):
        self.calls.append(("select_stores", stores))
        return True


def _reset_bilbo_legolas():
    bilbo._RUNTIME.update({
        "state": "ok", "sm_state": "IDLE", "detail": "Idle", "layout": "12up",
        "speed_commanded": 8, "speed_observed": None, "layouts_used": [],
        "last_grid_hash": None, "last_hash_change_wall": None,
        "last_content_ts": None, "last_content_advance_wall": None,
        "recovery_attempts": 0, "gaps": [], "open_gap": None,
        "active_seconds_covered": 0.0, "last_tick_wall": None,
        "last_gimli_seq": 0, "throttled_by_gimli": False,
        "recent_records": [], "errors": [],
    })
    legolas._RUNTIME.update({
        "state": "ok", "detail": "", "last_sample_wall": {},
        "detections_total": 0, "tracks_total": 0, "presence_total": 0,
        "recent_records": [], "errors": [],
    })
    theoden._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "escalated_total": 0,
        "suppressed_total": 0, "active_alerts": [], "recent_records": [], "errors": [],
    })


def _make_grid(seed: int, w: int = 960, h: int = 544) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)


def test_grid_mode_8x_emits_zero_track_ids(tmp_path):
    _reset_bilbo_legolas()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(backend="tablet", layout="12up")
    cf = cap.frame_from_grid_image(_make_grid(1), layout="12up", wall_ts=1000.0)

    shared = {
        "layout": "12up",
        "speed_commanded": 8.0,
        "speed_observed": 8.0,
        "ts_content_grid": "2026-12-16T11:00:00",
        "legolas_detector_fn": lambda cam, img, allow_tracks, imgsz: [{"bbox": [40, 40, 90, 120], "conf": 0.9, "track_id": 99}],
    }
    ctx_l = make_bot_context(legolas.NAME, bus, legolas.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)
    legolas.run(ctx_l)

    assert bus.query(bot="legolas", record_type="track") == []
    pres = bus.query(bot="legolas", record_type="presence")
    assert len(pres) == 12
    assert all(p["layout"] == "12up" and p["payload"]["mode"] == "grid" for p in pres)


def test_tile_mode_4x_refuses_track_id_and_2x_emits_track(tmp_path):
    _reset_bilbo_legolas()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(backend="tablet", layout="4up")
    cf = cap.frame_from_grid_image(_make_grid(2), layout="4up", wall_ts=1000.0)

    shared = {
        "layout": "4up",
        "speed_commanded": 4.0,
        "speed_observed": 4.0,
        "ts_content_grid": "2026-12-16T11:05:00",
        "legolas_detector_fn": lambda cam, img, allow_tracks, imgsz: [{"bbox": [10, 20, 40, 80], "conf": 0.88, "track_id": 7 if allow_tracks else None}],
    }
    ctx_l = make_bot_context(legolas.NAME, bus, legolas.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)
    legolas.run(ctx_l)

    assert bus.query(bot="legolas", record_type="track") == []
    assert len(bus.query(bot="legolas", record_type="presence")) == 4

    # Now drop to 2x on next sample -> emits track IDs
    shared["speed_commanded"] = 2.0
    shared["speed_observed"] = 2.0
    cf2 = cap.frame_from_grid_image(_make_grid(3), layout="4up", wall_ts=1002.0)
    ctx_l.current_frame = cf2
    legolas.run(ctx_l)
    tracks = bus.query(bot="legolas", record_type="track")
    assert len(tracks) == 4
    assert tracks[0]["layout"] == "4up" and tracks[0]["speed_observed"] == 2.0


def test_layout_switch_resets_and_reverifies_speed(tmp_path):
    _reset_bilbo_legolas()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(backend="tablet", layout="12up")
    ocr_state = {"text": "16-12-2026 Wed 11:00:00"}
    clock = ClockNormalizer(min_speed_samples=5, ocr_fn=lambda crop: (ocr_state["text"], 0.95))
    drv = FakeTabletDriver()
    shared = {"bilbo_driver": drv}

    ctx_b = make_bot_context(bilbo.NAME, bus, bilbo.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), capture=cap, clock=clock, shared_runtime=shared)

    base = datetime(2026, 12, 16, 11, 0, 0)
    for i in range(6):
        ocr_state["text"] = (base + timedelta(seconds=i * 8)).strftime("%d-%m-%Y Wed %H:%M:%S")
        ctx_b.current_frame = cap.frame_from_grid_image(_make_grid(10 + i), layout="12up", wall_ts=1000.0 + i)
        bilbo.run(ctx_b)

    # Request layout switch to 4up @ 2x mid-pass
    shared["requested_layout"] = "4up"
    shared["requested_speed"] = 2
    for j in range(6):
        ocr_state["text"] = (base + timedelta(seconds=48 + j * 2)).strftime("%d-%m-%Y Wed %H:%M:%S")
        ctx_b.current_frame = cap.frame_from_grid_image(_make_grid(30 + j), layout="4up", wall_ts=1006.0 + j)
        bilbo.run(ctx_b)

    assert ("set_layout", "4up") in drv.calls
    assert ("set_speed", 2) in drv.calls
    obs_recs = bus.query(bot="bilbo", record_type="speed_observed")
    assert obs_recs[-1]["speed_commanded"] == 2.0
    assert abs(obs_recs[-1]["speed_observed"] - 2.0) < 0.05


def test_usb_cable_pull_logs_missing_recovers_and_theoden_only_alerts(tmp_path):
    _reset_bilbo_legolas()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(backend="tablet", layout="12up")
    drv = FakeTabletDriver()
    shared = {"bilbo_driver": drv, "ts_content_grid": "2026-12-16T11:30:00"}

    ctx_b = make_bot_context(bilbo.NAME, bus, bilbo.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), capture=cap, shared_runtime=shared)
    t_cfg = {**theoden.DEFAULT_CONFIG, "alerts_jsonl_path": str(tmp_path / "alerts.jsonl"), "enable_windows_toast": False}
    ctx_t = make_bot_context(theoden.NAME, bus, t_cfg, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), shared_runtime=shared)

    # Start RUN
    ctx_b.current_frame = cap.frame_from_grid_image(_make_grid(1), layout="12up", wall_ts=1000.0)
    bilbo.run(ctx_b)

    # Simulate USB cable pulled -> frame is None across 4 watchdog ticks -> HALT + alert
    ctx_b.current_frame = None
    for _ in range(4):
        bilbo.run(ctx_b)
    theoden.run(ctx_t)

    assert bilbo.health()["metrics"]["sm_state"] == "HALT"
    gaps = bus.query(bot="bilbo", record_type="gap")
    assert gaps and gaps[0]["payload"]["status"] == "MISSING"
    human_alerts = bus.query(bot="theoden", record_type="human_alert")
    assert len(human_alerts) == 1
    assert human_alerts[0]["payload"]["kind"] == "cable_loss"
