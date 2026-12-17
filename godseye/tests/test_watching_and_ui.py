"""Phase 4 Tests: Gimli throttling, Sauron anomalies, Theoden triage, and 13-Tile FastAPI Rail."""
from fastapi.testclient import TestClient

from godseye.bots import gimli, sauron, theoden
from godseye.core.bot_api import make_bot_context
from godseye.core.bus import EventBus
from godseye.ui.rail import BOT_ROSTER, create_app


def _reset_phase4():
    gimli._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "throttled": False, "paused": False,
        "tick_times": [], "opend3d_count": 0, "focus_loss_count": 0, "player_restarts": 0,
        "recent_records": [], "errors": [],
    })
    sauron._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "anomalies_total": 0,
        "dwell_history": [], "emitted_keys": set(), "recent_records": [], "errors": [],
    })
    theoden._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "escalated_total": 0,
        "suppressed_total": 0, "active_alerts": [], "recent_records": [], "errors": [],
    })


def test_gimli_emits_throttle_on_high_cpu(tmp_path):
    _reset_phase4()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    ctx = make_bot_context(
        gimli.NAME, bus, gimli.DEFAULT_CONFIG, "Andheri_Lux", "2026-12-16",
        config_dir=str(tmp_path / "cfg"),
        shared_runtime={"test_cpu_pct": 94.0, "test_free_ram_gb": 4.0, "test_free_disk_gb": 20.0, "ts_content_grid": "2026-12-16T11:00:00"},
    )
    gimli.run(ctx)
    th = bus.query(bot="gimli", record_type="throttle")
    assert len(th) == 1 and th[0]["payload"]["active"] is True


def test_sauron_detects_after_hours_motion(tmp_path):
    _reset_phase4()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    bus.append({"bot": "legolas", "record_type": "presence", "camera": "Camera_08", "ts_content": "2026-12-16T23:15:00", "frame_hash": "h_night", "payload": {}}, caller_bot="legolas")
    ctx = make_bot_context(sauron.NAME, bus, sauron.DEFAULT_CONFIG, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"))
    sauron.run(ctx)
    anoms = bus.query(bot="sauron", record_type="anomaly")
    assert len(anoms) == 1
    assert anoms[0]["payload"]["kind"] == "after_hours_motion"


def test_theoden_escalates_only_critical_allowlist(tmp_path):
    _reset_phase4()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    bus.append({"bot": "bilbo", "record_type": "alert_request", "camera": "Camera_09", "ts_content": "2026-12-16T12:00:00", "frame_hash": "h1", "payload": {"kind": "dead_feed", "message": "OpenD3D dead"}}, caller_bot="bilbo")
    bus.append({"bot": "sauron", "record_type": "alert_request", "camera": "Camera_08", "ts_content": "2026-12-16T12:05:00", "frame_hash": "h2", "payload": {"kind": "minor_occupancy_note", "message": "Busy"}}, caller_bot="sauron")

    cfg = {**theoden.DEFAULT_CONFIG, "alerts_jsonl_path": str(tmp_path / "alerts.jsonl"), "enable_windows_toast": False}
    ctx = make_bot_context(theoden.NAME, bus, cfg, "Andheri_Lux", "2026-12-16", config_dir=str(tmp_path / "cfg"))
    theoden.run(ctx)

    escalated = bus.query(bot="theoden", record_type="human_alert")
    suppressed = bus.query(bot="theoden", record_type="alert_suppressed")
    assert len(escalated) == 1 and escalated[0]["payload"]["kind"] == "dead_feed"
    assert len(suppressed) == 1


def test_ui_13_tile_rail_and_single_bot_restart(tmp_path):
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    restarted = []
    app = create_app(bus, restart_cb=lambda name: (restarted.append(name) or {"status": "restarted", "bot": name}))
    client = TestClient(app)

    r = client.get("/api/rail")
    assert r.status_code == 200
    tiles = r.json()["tiles"]
    assert [t["name"] for t in tiles] == BOT_ROSTER
    assert len(tiles) == 13

    lane = client.get("/api/bots/bilbo/lane")
    assert lane.status_code == 200
    assert lane.json()["name"] == "bilbo"

    rst = client.post("/api/bots/sam/restart")
    assert rst.status_code == 200
    assert restarted == ["sam"]

    day = client.get("/api/day")
    assert day.status_code == 200
