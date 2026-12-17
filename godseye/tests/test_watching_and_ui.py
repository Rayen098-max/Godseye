"""Phase 4 & v4 Rail Tests: Gimli tablet/USB health, Sauron anomalies, Theoden triage, 15-tile Rail UI."""
from fastapi.testclient import TestClient

from godseye.bots import gimli, sauron, theoden
from godseye.core.bot_api import make_bot_context
from godseye.core.bus import EventBus
from godseye.ui.rail import BOT_ROSTER, create_app


def _reset_phase4():
    gimli._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "throttled": False, "paused": False,
        "tick_times": [], "tablet_telemetry": {}, "recent_records": [], "errors": [],
    })
    sauron._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "anomalies_total": 0,
        "dwell_history": [], "emitted_keys": set(), "recent_records": [], "errors": [],
    })
    theoden._RUNTIME.update({
        "state": "ok", "detail": "", "last_seq": 0, "escalated_total": 0,
        "suppressed_total": 0, "active_alerts": [], "recent_records": [], "errors": [],
    })


def test_gimli_emits_throttle_and_cable_loss(tmp_path):
    _reset_phase4()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    ctx = make_bot_context(
        gimli.NAME, bus, {**gimli.DEFAULT_CONFIG, "require_tablet_usb": True}, "andheri_lux", "2026-12-16",
        config_dir=str(tmp_path / "cfg"),
        shared_runtime={
            "test_cpu_pct": 94.0,
            "test_free_ram_gb": 4.0,
            "test_free_disk_gb": 20.0,
            "test_tablet_telemetry": {"adb_state": "disconnected", "usb_connected": False, "mirror_fps": 0.0, "battery_pct": 80, "temp_c": 36.0},
            "ts_content_grid": "2026-12-16T11:00:00",
        },
    )
    gimli.run(ctx)
    assert bus.query(bot="gimli", record_type="throttle")[0]["payload"]["active"] is True
    alerts = bus.query(bot="gimli", record_type="alert_request")
    assert any(a["payload"]["kind"] == "cable_loss" for a in alerts)


def test_sauron_detects_after_hours_motion(tmp_path):
    _reset_phase4()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    bus.append({"bot": "legolas", "record_type": "presence", "store_key": "andheri_lux", "camera_key": "cam08", "layout": "12up", "ts_content": "2026-12-16T23:15:00", "frame_hash": "h_night", "payload": {}}, caller_bot="legolas")
    ctx = make_bot_context(sauron.NAME, bus, sauron.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"))
    sauron.run(ctx)
    anoms = bus.query(bot="sauron", record_type="anomaly")
    assert len(anoms) == 1 and anoms[0]["payload"]["kind"] == "after_hours_motion"


def test_theoden_escalates_only_critical_allowlist(tmp_path):
    _reset_phase4()
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    bus.append({"bot": "gimli", "record_type": "alert_request", "store_key": "andheri_lux", "camera_key": "GRID", "ts_content": "2026-12-16T12:00:00", "frame_hash": "h1", "payload": {"kind": "cable_loss", "message": "USB lost"}}, caller_bot="gimli")
    bus.append({"bot": "sauron", "record_type": "alert_request", "store_key": "andheri_lux", "camera_key": "cam08", "ts_content": "2026-12-16T12:05:00", "frame_hash": "h2", "payload": {"kind": "minor_occupancy_note", "message": "Busy"}}, caller_bot="sauron")

    cfg = {**theoden.DEFAULT_CONFIG, "alerts_jsonl_path": str(tmp_path / "alerts.jsonl"), "enable_windows_toast": False}
    ctx = make_bot_context(theoden.NAME, bus, cfg, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"))
    theoden.run(ctx)

    escalated = bus.query(bot="theoden", record_type="human_alert")
    suppressed = bus.query(bot="theoden", record_type="alert_suppressed")
    assert len(escalated) == 1 and escalated[0]["payload"]["kind"] == "cable_loss"
    assert len(suppressed) == 1


def test_ui_15_tile_rail_and_single_bot_restart(tmp_path):
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    restarted = []
    app = create_app(bus, restart_cb=lambda name: (restarted.append(name) or {"status": "restarted", "bot": name}))
    client = TestClient(app)

    r = client.get("/api/rail")
    assert r.status_code == 200
    data = r.json()
    assert [t["name"] for t in data["tiles"]] == BOT_ROSTER
    assert [h["name"] for h in data["hardware_tiles"]] == ["tablet", "usb"]

    lane = client.get("/api/bots/bilbo/lane")
    assert lane.status_code == 200 and lane.json()["name"] == "bilbo"

    rst = client.post("/api/bots/sam/restart")
    assert rst.status_code == 200 and restarted == ["sam"]

    day = client.get("/api/day")
    assert day.status_code == 200 and "layouts_used" in day.json()
