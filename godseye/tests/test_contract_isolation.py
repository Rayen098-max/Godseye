"""Tests for bot contract compliance, AST cross-bot import isolation, and config isolation."""
import ast
import glob
import os

from godseye.bots import (
    aragorn, bilbo, elrond, frodo, gandalf, gimli,
    gollum, legolas, sam, saruman, sauron, theoden, treebeard,
)
from godseye.core.bot_api import make_bot_context, validate_bot_contract
from godseye.core.bus import EventBus
from godseye.core.capture import CaptureManager
from godseye.core.config import BotConfigView


ALL_BOTS = [
    bilbo, legolas, elrond, frodo, sam, aragorn,
    gollum, sauron, treebeard, gandalf, saruman, gimli, theoden,
]


def test_bot_contracts_valid():
    assert len(ALL_BOTS) == 13
    for mod in ALL_BOTS:
        validate_bot_contract(mod)
        h = mod.health()
        assert h["state"] in ("ok", "degraded", "failed")
        assert isinstance(h["detail"], str)
        assert isinstance(h["metrics"], dict)
        ln = mod.lane()
        assert ln["name"] == mod.NAME
        assert ln["owns"] == mod.OWNS


def test_no_cross_bot_imports():
    bots_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "bots")
    for path in glob.glob(os.path.join(bots_dir, "*.py")):
        fname = os.path.basename(path)
        if fname == "__init__.py":
            continue
        self_mod = fname[:-3]
        with open(path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("godseye.bots."), f"{fname} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "godseye.bots":
                    for alias in node.names:
                        assert alias.name == self_mod, f"{fname} imports sibling bot {alias.name}"
                elif mod.startswith("godseye.bots."):
                    assert mod == f"godseye.bots.{self_mod}", f"{fname} imports sibling {mod}"


def test_config_hot_reload_and_isolation(tmp_path):
    cfg_dir = str(tmp_path / "configs")
    b_cfg = BotConfigView("bilbo", defaults={"default_speed": 16}, config_dir=cfg_dir)
    l_cfg = BotConfigView("legolas", defaults={"conf_threshold": 0.35}, config_dir=cfg_dir)

    assert b_cfg.get("default_speed") == 16
    assert l_cfg.get("default_speed") is None

    # Simulate live edit on disk (hot reload)
    b_cfg.save({"default_speed": 8})
    assert b_cfg.get("default_speed") == 8
    assert l_cfg.get("conf_threshold") == 0.35


def test_restart_one_bot_does_not_alter_other_bot_records(tmp_path):
    import numpy as np

    bus = EventBus(db_path=str(tmp_path / "events.db"), jsonl_path=str(tmp_path / "events.jsonl"))
    cap = CaptureManager(backend="tablet", layout="4up")
    grid = np.zeros((360, 640, 3), dtype=np.uint8)
    cf = cap.frame_from_grid_image(grid, layout="4up", wall_ts=1000.0)
    shared = {"ts_content_grid": "2026-12-16T11:00:00", "ocr_label_fn": lambda tkey, img: "Camera 08"}

    elrond._RUNTIME.update({"last_tile_status": {}, "recent_records": [], "errors": []})
    ctx_e = make_bot_context(elrond.NAME, bus, elrond.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)
    elrond.run(ctx_e)
    before_elrond = bus.query(bot="elrond")
    assert len(bus.query(bot="elrond", record_type="tile_mapping")) == 4
    assert len(before_elrond) == 8  # 4 tile_mapping + 4 alert_request (unmapped)

    # Restart / re-run legolas with injected detector
    shared["legolas_detector_fn"] = lambda cam, q, allow_tracks, imgsz: [{"bbox": [1, 2, 3, 4], "conf": 0.9, "track_id": 1}]
    shared["speed_observed"] = 2.0
    ctx_l = make_bot_context(legolas.NAME, bus, legolas.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)
    legolas._RUNTIME["last_sample_wall"].clear()
    legolas.run(ctx_l)

    after_elrond = bus.query(bot="elrond")
    assert after_elrond == before_elrond
    assert len(bus.query(bot="legolas")) >= 1
