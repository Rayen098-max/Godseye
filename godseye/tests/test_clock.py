"""Tests for core/clock.py OSD parsing, camera clock skew normalization, speed measurement, and fallbacks."""
from datetime import datetime, timedelta
import numpy as np

from godseye.core.clock import ClockNormalizer, parse_timestamp_text


def test_parse_ivms_osd_formats():
    assert parse_timestamp_text("16-12-2026 Wed 11:00:08") == datetime(2026, 12, 16, 11, 0, 8)
    assert parse_timestamp_text("2026-12-16 11:00:12 1x") == datetime(2026, 12, 16, 11, 0, 12)
    assert parse_timestamp_text("unreadable noise") is None


def test_per_camera_offset_and_measured_speed():
    # Synthetic OCR reads Camera_08 at t0 and Camera_09 +13s ahead
    t_map = {"idx": 0}
    base = datetime(2026, 12, 16, 11, 0, 0)

    def fake_ocr(crop):
        # We encode current simulated string inside crop[0,0] channel? Easier: switch via attribute
        return fake_ocr.next_text, 0.92

    fake_ocr.next_text = "16-12-2026 Wed 11:00:00"
    clock = ClockNormalizer(reference_camera="Camera_08", min_speed_samples=20, ocr_fn=fake_ocr)
    dummy_quad = np.zeros((100, 200, 3), dtype=np.uint8)

    # Feed 25 wall-clock samples advancing 10s content per 1s wall (10x real rate)
    for i in range(25):
        c_dt = base + timedelta(seconds=i * 10)
        fake_ocr.next_text = c_dt.strftime("%d-%m-%Y Wed %H:%M:%S")
        r8 = clock.normalize("Camera_08", dummy_quad, wall_ts=1000.0 + i, speed_hint=16.0)
        assert r8["trust"] == "high"

        # Camera_09 is 13s ahead of Camera_08
        c9_dt = c_dt + timedelta(seconds=13)
        fake_ocr.next_text = c9_dt.strftime("%d-%m-%Y Wed %H:%M:%S")
        r9 = clock.normalize("Camera_09", dummy_quad, wall_ts=1000.0 + i, speed_hint=16.0)
        assert r9["ts_content"] == r8["ts_content"]

    spd = clock.measured_speed()
    assert spd is not None
    assert abs(spd - 10.0) < 0.05


def test_unreadable_ocr_falls_back_low_trust():
    clock = ClockNormalizer(ocr_fn=lambda crop: ("???", 0.1))
    clock.set_chunk_anchor(datetime(2026, 12, 16, 11, 0, 0), wall_ts=100.0)
    res = clock.normalize("Camera_08", np.zeros((100, 200, 3), dtype=np.uint8), wall_ts=105.0, speed_hint=2.0)
    assert res["trust"] == "low"
    assert res["ocr_ok"] is False
    assert res["ts_content"] == "2026-12-16T11:00:10"


def test_live_fallback_detection():
    now = datetime(2026, 12, 17, 12, 0, 0)
    assert ClockNormalizer.looks_like_live_fallback(datetime(2026, 12, 17, 11, 59, 30), now_dt=now) is True
    assert ClockNormalizer.looks_like_live_fallback(datetime(2026, 12, 16, 11, 0, 0), now_dt=now) is False
