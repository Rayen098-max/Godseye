"""Tests for core/bus.py evidence gate, cross-bot rejection, JSONL mirror, and seam dedup."""
import json
import pytest

from godseye.core.bus import EventBus, EvidenceError


def test_reject_missing_evidence_at_write_time(tmp_path):
    db = tmp_path / "events.db"
    jsonl = tmp_path / "events.jsonl"
    bus = EventBus(db_path=str(db), jsonl_path=str(jsonl))

    # Missing camera
    with pytest.raises(EvidenceError):
        bus.append({"bot": "legolas", "record_type": "track", "ts_content": "2026-12-16T11:00:00", "frame_hash": "abc123"})

    # Missing ts_content
    with pytest.raises(EvidenceError):
        bus.append({"bot": "legolas", "record_type": "track", "camera": "Camera_08", "frame_hash": "abc123"})

    # Missing both frame_hash and crop_path
    with pytest.raises(EvidenceError):
        bus.append({"bot": "legolas", "record_type": "track", "camera": "Camera_08", "ts_content": "2026-12-16T11:00:00"})

    assert bus.query() == []
    assert not jsonl.exists() or jsonl.read_text(encoding="utf-8") == ""


def test_reject_cross_bot_write(tmp_path):
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    with pytest.raises(EvidenceError):
        bus.append(
            {
                "bot": "frodo",
                "record_type": "entry",
                "camera": "Camera_08",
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
        "camera": "Camera_08",
        "ts_content": "2026-12-16T11:04:15",
        "frame_hash": "hash_chunk1",
        "dedup_key": "Camera_08:2026-12-16T11:04:15:track:7",
        "payload": {"track_id": 7},
    }
    rec2_dup = {
        "bot": "legolas",
        "record_type": "track",
        "camera": "Camera_08",
        "ts_content": "2026-12-16T11:04:15",
        "frame_hash": "hash_chunk2_overlap",
        "dedup_key": "Camera_08:2026-12-16T11:04:15:track:7",
        "payload": {"track_id": 7},
    }

    r1 = bus.append(rec1, caller_bot="legolas", dedup=True)
    r2 = bus.append(rec2_dup, caller_bot="legolas", dedup=True)

    assert r1 is not None
    assert r2 is None
    rows = bus.query()
    assert len(rows) == 1
    lines = jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["frame_hash"] == "hash_chunk1"
