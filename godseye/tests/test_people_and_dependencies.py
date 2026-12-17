"""Phase 2 & Section 13 Tests: Gollum, Frodo, Sam, Aragorn (v4 camera-keyed zones & waiting_on)."""
import numpy as np

from godseye.bots import aragorn, frodo, gollum, sam
from godseye.core.bot_api import make_bot_context
from godseye.core.bus import EventBus
from godseye.core.capture import CaptureManager


def _reset_phase2():
    gollum._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "id_counter": 0,
        "track_to_identity": {}, "active_profiles": {}, "exited_profiles": {},
        "merges": 0, "splits": 0, "recent_records": [], "errors": [],
    })
    sam._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "identity_map": {},
        "staff_identities": {}, "crops_used_today": 0, "zone_crop_done": set(),
        "recent_records": [], "errors": [],
    })
    frodo._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "cust_counter": 0,
        "group_counter": 0, "last_entry_ts": None, "current_group_id": "GRP-001",
        "identity_map": {}, "staff_ids": set(), "id_to_customer": {},
        "customers": {}, "recent_records": [], "errors": [],
    })
    aragorn._RUNTIME.update({
        "state": "ok", "detail": "", "last_frodo_seq": 0, "last_sam_seq": 0,
        "last_track_seq": 0, "customer_entries": {}, "paired": set(),
        "served_by": {}, "latest_cust_boxes": {}, "latest_staff_boxes": {},
        "recent_records": [], "errors": [],
    })


def test_gollum_splits_without_evidence_and_merges_with_strong_evidence(tmp_path):
    _reset_phase2()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))

    v1 = [1.0, 0.0, 0.0, 0.0]
    v2_diff = [0.0, 1.0, 0.0, 0.0]
    bus.append({"bot": "legolas", "record_type": "track", "store_key": "andheri_lux", "camera_key": "cam08", "layout": "4up", "ts_content": "2026-12-16T11:00:00", "frame_hash": "h1", "payload": {"track_id": 1, "bbox": [10, 10, 50, 90], "appearance_vec": v1}}, caller_bot="legolas")
    bus.append({"bot": "legolas", "record_type": "track", "store_key": "andheri_lux", "camera_key": "cam09", "layout": "4up", "ts_content": "2026-12-16T11:00:05", "frame_hash": "h2", "payload": {"track_id": 2, "bbox": [10, 10, 50, 90], "appearance_vec": v2_diff}}, caller_bot="legolas")
    bus.append({"bot": "legolas", "record_type": "track", "store_key": "andheri_lux", "camera_key": "cam10", "layout": "4up", "ts_content": "2026-12-16T11:00:10", "frame_hash": "h3", "payload": {"track_id": 3, "bbox": [10, 10, 50, 90], "appearance_vec": v1}}, caller_bot="legolas")

    ctx_g = make_bot_context(gollum.NAME, bus, gollum.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"))
    gollum.run(ctx_g)

    assert len(bus.query(bot="gollum", record_type="identity_split")) == 2
    merges = bus.query(bot="gollum", record_type="identity_merge")
    assert len(merges) == 1 and merges[0]["payload"]["identity_id"] == "ID-0001"


def test_stop_sam_mid_run_sets_waiting_on_for_frodo_and_aragorn(tmp_path):
    _reset_phase2()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    bus.update_health("sam", state="stopped", detail="Stopped by operator")

    shared = {"ts_content_grid": "2026-12-16T11:10:00"}
    ctx_f = make_bot_context(frodo.NAME, bus, frodo.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), shared_runtime=shared)
    ctx_a = make_bot_context(aragorn.NAME, bus, aragorn.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), shared_runtime=shared)

    frodo.run(ctx_f)
    aragorn.run(ctx_a)

    assert bus.query(bot="frodo", record_type="waiting_on")
    assert bus.query(bot="aragorn", record_type="waiting_on")


def test_sam_crop_budget_exhaustion_writes_needs_review(tmp_path):
    _reset_phase2()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(backend="tablet", layout="4up")
    grid = np.zeros((360, 640, 3), dtype=np.uint8)
    cf = cap.frame_from_grid_image(grid, layout="4up", wall_ts=1000.0)

    bus.append(
        {
            "bot": "legolas",
            "record_type": "track",
            "store_key": "andheri_lux",
            "camera_key": "cam08",
            "layout": "4up",
            "ts_content": "2026-12-16T11:15:00",
            "frame_hash": cf.tile_hashes["tile_00"],
            "payload": {"track_id": 5, "bbox": [40, 40, 120, 140], "forced_cre_suit": "CRE_Blue_Coat"},
        },
        caller_bot="legolas",
    )

    cfg = {**sam.DEFAULT_CONFIG, "daily_crop_budget": 0, "crops_root": str(tmp_path / "crops")}
    shared = {
        "resolved_tiles": {
            "tile_00": {
                "store_key": "andheri_lux",
                "camera_key": "cam08",
                "status": "mapped",
                "video_rect": (0, 0, 320, 180),
                "zones": [{"name": "Sleep Lab", "type": "sop", "polygon_norm": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}],
            }
        }
    }
    ctx_s = make_bot_context(sam.NAME, bus, cfg, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)
    sam.run(ctx_s)

    nr = bus.query(bot="sam", record_type="needs_review")
    assert len(nr) == 1
    assert nr[0]["payload"]["reason"] == "daily_crop_budget_exhausted"
    assert nr[0]["crop_path"]


def test_frodo_sam_aragorn_end_to_end_pairing(tmp_path):
    _reset_phase2()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(backend="tablet", layout="4up")
    grid = np.zeros((360, 640, 3), dtype=np.uint8)
    cf = cap.frame_from_grid_image(grid, layout="4up", wall_ts=1000.0)

    shared = {
        "resolved_tiles": {
            "tile_00": {
                "store_key": "andheri_lux",
                "camera_key": "cam08",
                "status": "mapped",
                "video_rect": (0, 0, 320, 180),
                "zones": [
                    {"name": "Door", "type": "door", "polygon_norm": [[0.0, 0.0], [0.3, 0.0], [0.3, 0.4], [0.0, 0.4]]},
                    {"name": "Sleep Lab", "type": "sop", "polygon_norm": [[0.4, 0.2], [0.9, 0.2], [0.9, 0.9], [0.4, 0.9]]},
                ],
            }
        },
        "sam_vision_fn": lambda crop, z, iid, crit: {"observation": "CRE demonstrating Sleep Lab", "customer_performing_action": True, "staff_present": True, "confidence": "HIGH"},
    }
    sam_cfg = {**sam.DEFAULT_CONFIG, "crops_root": str(tmp_path / "crops")}
    frodo_cfg = {**frodo.DEFAULT_CONFIG, "crops_root": str(tmp_path / "crops"), "min_dwell_sec": 3.0}

    ctx_g = make_bot_context(gollum.NAME, bus, gollum.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)
    ctx_s = make_bot_context(sam.NAME, bus, sam_cfg, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)
    ctx_f = make_bot_context(frodo.NAME, bus, frodo_cfg, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)
    ctx_a = make_bot_context(aragorn.NAME, bus, aragorn.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)

    events = [
        (10, "2026-12-16T11:00:00", [15, 10, 45, 50], None),
        (10, "2026-12-16T11:00:05", [200, 80, 240, 140], None),
        (20, "2026-12-16T11:00:06", [210, 80, 250, 140], "CRE_Blue_Coat"),
        (10, "2026-12-16T11:00:10", [200, 80, 240, 140], None),
    ]
    for tid, ts, bbox, suit in events:
        pl = {"track_id": tid, "bbox": bbox, "appearance_vec": [1.0, 0.0] if tid == 10 else [0.0, 1.0]}
        if suit:
            pl["forced_cre_suit"] = suit
        bus.append({"bot": "legolas", "record_type": "track", "store_key": "andheri_lux", "camera_key": "cam08", "layout": "4up", "ts_content": ts, "frame_hash": cf.tile_hashes["tile_00"], "speed_observed": 2.0, "payload": pl}, caller_bot="legolas")
        gollum.run(ctx_g)
        sam.run(ctx_s)
        frodo.run(ctx_f)
        aragorn.run(ctx_a)

    assert len(bus.query(bot="frodo", record_type="entry")) == 1
    assert len(bus.query(bot="frodo", record_type="dwell")) == 1
    assert len(bus.query(bot="sam", record_type="staff_conduct")) == 1
    assert len(bus.query(bot="aragorn", record_type="pair")) == 1
