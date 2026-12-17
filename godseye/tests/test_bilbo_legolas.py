"""Phase 1 Acceptance Tests (Section 10): Bilbo playback controller & Legolas speed gate."""
from datetime import datetime, timedelta
import numpy as np

from godseye.bots import bilbo, legolas
from godseye.core.bot_api import make_bot_context
from godseye.core.bus import EventBus
from godseye.core.capture import CaptureManager
from godseye.core.clock import ClockNormalizer


class FakeDriver:
    def __init__(self):
        self.calls = []

    def click(self, xy):
        self.calls.append(("click", xy))
        return True

    def press_key(self, key):
        self.calls.append(("key", key))
        return True

    def set_speed(self, speed, cfg):
        self.calls.append(("set_speed", speed))
        return True

    def seek_to_content_ts(self, target_ts, cfg):
        self.calls.append(("seek", target_ts.isoformat()))
        return True

    def enter_remote_playback(self, cfg):
        self.calls.append(("remote_playback",))
        return True

    def restart_ivms(self, cfg):
        self.calls.append(("restart_ivms",))
        return True


def _reset_bilbo():
    bilbo._RUNTIME.update({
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
    })


def _make_grid_with_seed(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(180, 320, 3), dtype=np.uint8)


def _make_subtle_grid(tick: int) -> np.ndarray:
    """Changes a tiny 4x4 patch per tick so grid_hash changes without triggering motion_ratio >= 0.015."""
    img = np.full((180, 320, 3), 40, dtype=np.uint8)
    img[5:9, 5:9] = (tick * 17) % 255
    return img


def test_speed_16x_commanded_but_10x_observed_blocks_track_ids(tmp_path):
    _reset_bilbo()
    legolas._RUNTIME["last_sample_wall"].clear()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(check_foreground=False)

    ocr_state = {"text": "16-12-2026 Wed 11:00:00"}
    clock = ClockNormalizer(min_speed_samples=20, ocr_fn=lambda crop: (ocr_state["text"], 0.95))
    drv = FakeDriver()
    # Legolas detects someone on tick 23 while observed speed is 10x (> 2x) -> must emit presence only, no track
    def det_fn(cam, q, allow_tracks, imgsz):
        return [{"bbox": [10, 10, 50, 90], "conf": 0.9, "track_id": 42}]

    shared = {
        "bilbo_driver": drv,
        "ocr_fn": lambda crop: ("", 0.0),
        "legolas_detector_fn": det_fn,
    }
    ctx_b = make_bot_context(bilbo.NAME, bus, bilbo.DEFAULT_CONFIG, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), clock=clock, shared_runtime=shared)
    ctx_l = make_bot_context(legolas.NAME, bus, legolas.DEFAULT_CONFIG, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), clock=clock, shared_runtime=shared)

    base = datetime(2026, 12, 16, 11, 0, 0)
    for i in range(25):
        # Advance 10s content per 1s wall despite commanded 16x; keep occupied_hint False until tick 23
        if i < 23:
            shared["legolas_detector_fn"] = lambda cam, q, allow_tracks, imgsz: []
        else:
            shared["legolas_detector_fn"] = det_fn
        ocr_state["text"] = (base + timedelta(seconds=i * 10)).strftime("%d-%m-%Y Wed %H:%M:%S")
        cf = cap.frame_from_grid_image(_make_subtle_grid(i + 1), wall_ts=1000.0 + i)
        ctx_b.current_frame = cf
        ctx_l.current_frame = cf
        bilbo.run(ctx_b)
        if i == 23:
            # Measure at 16x commanded / 10x observed before speed policy reacts on next tick
            legolas.run(ctx_l)
        else:
            legolas.run(ctx_l)

    spd_obs_recs = bus.query(bot="bilbo", record_type="speed_observed")
    assert spd_obs_recs
    # Check the 16x window sample
    sixteen_recs = [r for r in spd_obs_recs if r["speed_commanded"] == 16.0]
    assert sixteen_recs
    assert abs(sixteen_recs[-1]["speed_observed"] - 10.0) < 0.05

    # Legolas must NOT emit any 'track' records above 2x
    assert bus.query(bot="legolas", record_type="track") == []
    pres = bus.query(bot="legolas", record_type="presence")
    assert len(pres) > 0
    assert any(p["speed_commanded"] == 16.0 and abs(p["speed_observed"] - 10.0) < 0.05 for p in pres)


def test_planned_cut_at_430_and_overlap_verify(tmp_path):
    _reset_bilbo()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(check_foreground=False)
    ocr_state = {"text": "16-12-2026 Wed 11:00:00"}
    clock = ClockNormalizer(min_speed_samples=5, ocr_fn=lambda crop: (ocr_state["text"], 0.95))
    drv = FakeDriver()
    shared = {"bilbo_driver": drv, "ocr_fn": lambda crop: ("", 0.0)}
    ctx_b = make_bot_context(bilbo.NAME, bus, bilbo.DEFAULT_CONFIG, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), clock=clock, shared_runtime=shared)

    # Start chunk at t=1000
    ctx_b.current_frame = cap.frame_from_grid_image(_make_subtle_grid(1), wall_ts=1000.0)
    bilbo.run(ctx_b)
    assert bilbo._RUNTIME["chunk_index"] == 1

    # Advance within chunk before 270s
    ocr_state["text"] = "16-12-2026 Wed 11:20:00"
    ctx_b.current_frame = cap.frame_from_grid_image(_make_subtle_grid(2), wall_ts=1150.0)
    bilbo.run(ctx_b)
    assert bilbo._RUNTIME["sm_state"] == "WATCH"

    # Cross 270s (4:30) wall clock -> planned cut + chunk 2 + VERIFY
    ocr_state["text"] = "16-12-2026 Wed 11:36:00"
    ctx_b.current_frame = cap.frame_from_grid_image(_make_subtle_grid(3), wall_ts=1271.0)
    bilbo.run(ctx_b)
    assert bilbo._RUNTIME["chunk_index"] == 2
    assert bilbo._RUNTIME["sm_state"] == "VERIFY"
    cuts = bus.query(bot="bilbo", record_type="cut")
    assert len(cuts) == 1 and cuts[0]["payload"]["planned"] is True

    # Verify succeeds once OSD advances > 5s content
    ocr_state["text"] = "16-12-2026 Wed 11:36:08"
    ctx_b.current_frame = cap.frame_from_grid_image(_make_subtle_grid(4), wall_ts=1272.5)
    bilbo.run(ctx_b)
    assert bilbo._RUNTIME["sm_state"] == "WATCH"


def test_legolas_emits_tracks_at_2x_or_below(tmp_path):
    legolas._RUNTIME["last_sample_wall"].clear()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(check_foreground=False)
    shared = {
        "ts_content_grid": "2026-12-16T11:05:00",
        "speed_commanded": 2.0,
        "speed_observed": 1.9,
        "geometry_version": "v1-abc",
        "legolas_detector_fn": lambda cam, q, allow_tracks, imgsz: [{"bbox": [10, 20, 40, 80], "conf": 0.88, "track_id": 7}],
    }
    cf = cap.frame_from_grid_image(_make_grid_with_seed(99), wall_ts=2000.0)
    ctx_l = make_bot_context(legolas.NAME, bus, legolas.DEFAULT_CONFIG, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)
    legolas.run(ctx_l)

    tracks = bus.query(bot="legolas", record_type="track")
    assert len(tracks) == 4
    assert tracks[0]["payload"]["track_id"] == 7
    assert tracks[0]["geometry_version"] == "v1-abc"


def test_early_cutoff_at_3min_recovers_and_kills_dont_count_as_empty(tmp_path):
    _reset_bilbo()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(check_foreground=False)
    ocr_state = {"text": "16-12-2026 Wed 11:00:00"}
    clock = ClockNormalizer(min_speed_samples=5, ocr_fn=lambda crop: (ocr_state["text"], 0.95))
    drv = FakeDriver()
    shared = {"bilbo_driver": drv, "ocr_fn": lambda crop: ("", 0.0)}
    ctx_b = make_bot_context(bilbo.NAME, bus, bilbo.DEFAULT_CONFIG, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), clock=clock, shared_runtime=shared)

    base = datetime(2026, 12, 16, 11, 0, 0)
    # Normal playback ticks for 3 ticks
    for i in range(3):
        ocr_state["text"] = (base + timedelta(seconds=i * 8)).strftime("%d-%m-%Y Wed %H:%M:%S")
        ctx_b.current_frame = cap.frame_from_grid_image(_make_grid_with_seed(10 + i), wall_ts=1000.0 + i)
        bilbo.run(ctx_b)

    covered_before_freeze = bilbo._RUNTIME["active_seconds_covered"]

    # Freeze frame hash for > 2s (feed killed / early cutoff at 3:00)
    frozen_img = _make_grid_with_seed(12)
    ctx_b.current_frame = cap.frame_from_grid_image(frozen_img, wall_ts=1005.5)
    bilbo.run(ctx_b)

    assert bilbo._RUNTIME["sm_state"] == "VERIFY"
    assert bilbo._RUNTIME["open_gap"] is not None
    # Frozen frame must NOT add to covered active time
    assert bilbo._RUNTIME["active_seconds_covered"] == covered_before_freeze

    # Resume succeeds when OSD advances > 5s content
    ocr_state["text"] = (base + timedelta(seconds=30)).strftime("%d-%m-%Y Wed %H:%M:%S")
    ctx_b.current_frame = cap.frame_from_grid_image(_make_grid_with_seed(50), wall_ts=1007.0)
    bilbo.run(ctx_b)

    assert bilbo._RUNTIME["sm_state"] == "WATCH"
    assert bilbo._RUNTIME["open_gap"] is None
    assert len(bilbo._RUNTIME["gaps"]) == 1
    assert any(r["record_type"] == "resume" for r in bus.query(bot="bilbo"))


def test_opend3d_marks_camera_missing_in_coverage(tmp_path):
    _reset_bilbo()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(check_foreground=False)

    def fake_ocr(crop):
        # Return OpenD3D text when inspecting flat-grey quadrant center, else OSD timestamp
        if float(np.std(crop)) < 2.0:
            return "Playback failed. Error code: OpenD3D, ErrMsgErrorCode24586", 0.9
        return "16-12-2026 Wed 11:00:10", 0.95

    clock = ClockNormalizer(min_speed_samples=5, ocr_fn=fake_ocr)
    drv = FakeDriver()
    shared = {"bilbo_driver": drv, "ocr_fn": fake_ocr}
    ctx_b = make_bot_context(bilbo.NAME, bus, bilbo.DEFAULT_CONFIG, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), clock=clock, shared_runtime=shared)

    # Make top-right quadrant (Camera_09) flat grey (OpenD3D 24586)
    grid = _make_grid_with_seed(77)
    grid[0:90, 160:320] = 90  # flat grey Camera_09
    ctx_b.current_frame = cap.frame_from_grid_image(grid, wall_ts=1000.0)
    bilbo.run(ctx_b)  # IDLE -> WATCH

    grid2 = _make_grid_with_seed(78)
    grid2[0:90, 160:320] = 90
    ctx_b.current_frame = cap.frame_from_grid_image(grid2, wall_ts=1001.0)
    bilbo.run(ctx_b)

    cov = bilbo.finish_day(ctx_b, "2026-12-16T11:00:10", ctx_b.current_frame.grid_hash)
    assert "Camera_09" in cov["missing_cameras"]
    err_recs = bus.query(bot="bilbo", record_type="error", camera="Camera_09")
    assert len(err_recs) >= 1
    assert err_recs[0]["payload"]["error_code"] == "OpenD3D_24586"
