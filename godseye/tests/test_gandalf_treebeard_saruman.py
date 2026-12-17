"""Phase 3 & Section 10 Tests: Gandalf verification rules, Treebeard workbook, and Saruman adversary."""
from godseye.bots import gandalf, saruman, treebeard
from godseye.core.bot_api import make_bot_context
from godseye.core.bus import EventBus


def _reset_phase3():
    gandalf._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "verdicts_total": 0,
        "bot_stats": {}, "scored_customers": set(), "session_degraded": False,
        "recent_records": [], "errors": [],
    })
    treebeard._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "rollups_written": 0,
        "workbook_rows": 0, "recent_records": [], "errors": [],
    })
    saruman._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "reviewed_today": 0,
        "broken_to_review": 0, "recent_records": [], "errors": [],
    })


def test_gandalf_rejects_20min_time_mismatch():
    claim = {
        "camera": "Camera_08",
        "ts_content": "2026-12-16T12:19:00",
        "frame_hash": "hash1",
        "speed_observed": 2.0,
        "trust": "high",
        "payload": {"claim_ts": "2026-12-16T12:19:00"},
    }
    evidence = {
        "camera": "Camera_08",
        "ts_content": "2026-12-16T12:41:00",  # 22 minutes off
        "frame_hash": "hash2",
        "trust": "high",
        "payload": {},
    }
    disp, rcode, _ = gandalf.verify_claim_against_evidence(claim, evidence, [], [], gandalf.DEFAULT_CONFIG)
    assert disp == "reject"
    assert rcode == "time_mismatch"


def test_gandalf_rejects_three_mattresses_backed_by_two_dwells():
    claim = {
        "camera": "Camera_08",
        "ts_content": "2026-12-16T12:10:00",
        "frame_hash": "hash1",
        "speed_observed": 2.0,
        "trust": "high",
        "payload": {"parameter_id": "P09", "claim_kind": "lay_on_three_mattresses"},
    }
    dwells = [
        {"record_type": "dwell", "payload": {"zone": "Mattress_1", "dwell_sec": 12.0}},
        {"record_type": "dwell", "payload": {"zone": "Mattress_2", "dwell_sec": 15.0}},
    ]
    disp, rcode, _ = gandalf.verify_claim_against_evidence(claim, claim, dwells, [], gandalf.DEFAULT_CONFIG)
    assert disp == "reject"
    assert rcode == "count_mismatch"


def test_gandalf_rejects_high_speed_and_handles_two_source_8pt():
    # Speed > 2x -> speed_too_high
    fast_claim = {
        "camera": "Camera_08",
        "ts_content": "2026-12-16T12:10:00",
        "frame_hash": "h1",
        "speed_commanded": 16.0,
        "speed_observed": 10.0,
        "trust": "high",
        "payload": {},
    }
    disp, rcode, _ = gandalf.verify_claim_against_evidence(fast_claim, fast_claim, [], [], gandalf.DEFAULT_CONFIG)
    assert disp == "reject"
    assert rcode == "speed_too_high"

    # 8-pt P06 with tracker dwell ONLY (no vision crop) -> needs_review
    p06_claim = {
        "camera": "Camera_08",
        "ts_content": "2026-12-16T12:10:00",
        "frame_hash": "h1",
        "speed_observed": 2.0,
        "trust": "high",
        "payload": {"parameter_id": "P06"},
    }
    dwells = [{"record_type": "dwell", "payload": {"zone": "Sleep_Lab", "dwell_sec": 10.0}}]
    disp2, _, _ = gandalf.verify_claim_against_evidence(p06_claim, p06_claim, dwells, [], gandalf.DEFAULT_CONFIG)
    assert disp2 == "needs_review"

    # P06 with tracker + HIGH confidence vision crop -> pass
    vision = [{"payload": {"customer_performing_action": True, "confidence": "HIGH"}}]
    disp3, _, _ = gandalf.verify_claim_against_evidence(p06_claim, p06_claim, dwells, vision, gandalf.DEFAULT_CONFIG)
    assert disp3 == "pass"


def test_gandalf_marks_unverifiable_when_sam_stopped(tmp_path):
    _reset_phase3()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    bus.update_health("sam", state="stopped", detail="Stopped")
    bus.append({"bot": "frodo", "record_type": "entry", "camera": "Camera_08", "ts_content": "2026-12-16T11:00:00", "frame_hash": "h1", "payload": {"customer_id": "CUST-001", "group_id": "GRP-001"}}, caller_bot="frodo")
    bus.append({"bot": "frodo", "record_type": "dwell", "camera": "Camera_08", "ts_content": "2026-12-16T11:02:00", "frame_hash": "h2", "speed_observed": 2.0, "payload": {"customer_id": "CUST-001", "zone": "Sleep_Lab", "dwell_sec": 10.0}}, caller_bot="frodo")
    bus.append({"bot": "frodo", "record_type": "exit", "camera": "Camera_08", "ts_content": "2026-12-16T11:12:00", "frame_hash": "h3", "payload": {"customer_id": "CUST-001", "group_id": "GRP-001"}}, caller_bot="frodo")

    ctx_g = make_bot_context(gandalf.NAME, bus, gandalf.DEFAULT_CONFIG, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"))
    gandalf.run(ctx_g)

    verdicts = bus.query(bot="gandalf", record_type="verdict")
    assert verdicts and verdicts[0]["payload"]["disposition"] == "unverifiable"
    scorecards = bus.query(bot="gandalf", record_type="sop_scorecard")
    assert scorecards and scorecards[0]["payload"]["unverifiable"] is True


def test_gandalf_treebeard_workbook_and_saruman_adversary(tmp_path):
    _reset_phase3()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))

    # Complete customer visit with Sleep_Lab + Sam HIGH crop + exit
    bus.append({"bot": "frodo", "record_type": "entry", "camera": "Camera_08", "ts_content": "2026-12-16T11:00:00", "frame_hash": "h1", "payload": {"customer_id": "CUST-001", "group_id": "GRP-001"}}, caller_bot="frodo")
    bus.append({"bot": "frodo", "record_type": "dwell", "camera": "Camera_08", "ts_content": "2026-12-16T11:03:00", "frame_hash": "h2", "speed_observed": 2.0, "payload": {"customer_id": "CUST-001", "zone": "Sleep_Lab", "dwell_sec": 15.0}}, caller_bot="frodo")
    bus.append({"bot": "sam", "record_type": "staff_conduct", "camera": "Camera_08", "ts_content": "2026-12-16T11:03:05", "frame_hash": "h2c", "speed_observed": 2.0, "payload": {"identity_id": "ID-1", "zone": "Sleep_Lab", "conduct": "demonstration", "customer_performing_action": True, "confidence": "HIGH"}}, caller_bot="sam")
    bus.append({"bot": "frodo", "record_type": "exit", "camera": "Camera_08", "ts_content": "2026-12-16T11:15:00", "frame_hash": "h3", "payload": {"customer_id": "CUST-001", "group_id": "GRP-001"}}, caller_bot="frodo")

    wb_path = str(tmp_path / "audit.xlsx")
    ctx_g = make_bot_context(gandalf.NAME, bus, gandalf.DEFAULT_CONFIG, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), shared_runtime={"close_session": True})
    ctx_t = make_bot_context(treebeard.NAME, bus, {**treebeard.DEFAULT_CONFIG, "workbook_path": wb_path}, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"))
    ctx_sar = make_bot_context(saruman.NAME, bus, saruman.DEFAULT_CONFIG, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), shared_runtime={"saruman_adversary_fn": lambda vr: (True, "hand gesture only")})

    gandalf.run(ctx_g)
    saruman.run(ctx_sar)
    treebeard.run(ctx_t)

    assert (tmp_path / "audit.xlsx").exists()
    assert len(bus.query(bot="treebeard", record_type="rollup")) == 1
    adv = bus.query(bot="saruman", record_type="adversarial_challenge")
    assert adv and adv[0]["payload"]["new_disposition"] == "needs_review"
