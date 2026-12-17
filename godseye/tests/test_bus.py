"""Tests for core/bus.py v4 evidence gate (store_key + camera_key + ts_content + frame_hash/crop_path)."""
import json
import pytest

from godseye.core.bus import EventBus, EvidenceError


def test_reject_missing_evidence_at_write_time(tmp_path):
    db = tmp_path / "events.db"
    jsonl = tmp_path / "events.jsonl"
    bus = EventBus(db_path=str(db), jsonl_path=str(jsonl))

    # Missing store_key
    with pytest.raises(EvidenceError):
        bus.append({"bot": "legolas", "record_type": "track", "camera_key": "cam08", "ts_content": "2026-12-16T11:00:00", "frame_hash": "abc123"})

    # Missing camera_key
    with pytest.raises(EvidenceError):
        bus.append({"bot": "legolas", "record_type": "track", "store_key": "andheri_lux", "ts_content": "2026-12-16T11:00:00", "frame_hash": "abc123"})

    # Missing ts_content
    with pytest.raises(EvidenceError):
        bus.append({"bot": "legolas", "record_type": "track", "store_key": "andheri_lux", "camera_key": "cam08", "frame_hash": "abc123"})

    # Missing both frame_hash and crop_path
    with pytest.raises(EvidenceError):
        bus.append({"bot": "legolas", "record_type": "track", "store_key": "andheri_lux", "camera_key": "cam08", "ts_content": "2026-12-16T11:00:00"})

    assert bus.query() == []
    assert not jsonl.exists() or jsonl.read_text(encoding="utf-8") == ""


def test_reject_cross_bot_write(tmp_path):
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    with pytest.raises(EvidenceError):
        bus.append(
            {
                "bot": "frodo",
                "record_type": "entry",
                "store_key": "andheri_lux",
                "camera_key": "cam08",
                "ts_content": "2026-12-16T11:00:00",
                "frame_hash": "deadbeef1234",
            },
            caller_bot="bilbo",
        )


def test_append_mirrors_to_jsonl_and_dedups_seams(tmp_path):
    jsonl = tmp_path / "e.jsonl"
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(jsonl))

    rec1 = {
        "bot": "legolas",
        "record_type": "track",
        "store_key": "andheri_lux",
        "camera_key": "cam08",
        "layout": "4up",
        "ts_content": "2026-12-16T11:04:15",
        "frame_hash": "hash_1",
        "dedup_key": "andheri_lux:cam08:2026-12-16T11:04:15:track:7",
        "payload": {"track_id": 7},
    }
    rec2_dup = {**rec1, "frame_hash": "hash_2"}

    assert bus.append(rec1, caller_bot="legolas", dedup=True) is not None
    assert bus.append(rec2_dup, caller_bot="legolas", dedup=True) is None
    rows = bus.query()
    assert len(rows) == 1
    lines = jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["store_key"] == "andheri_lux"
