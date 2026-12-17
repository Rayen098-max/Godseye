"""Section 13 Tests 1-5: Mixed two-store matching, tile move + layout switch, letterbox tilerect, re-mark versioning, unmarked camera."""
import cv2
import numpy as np

from godseye.bots import elrond, frodo, gollum, legolas, sam
from godseye.core.bot_api import make_bot_context
from godseye.core.bus import EventBus
from godseye.core.capture import CaptureManager
from godseye.core.registry import CameraRegistry
from godseye.core.tilerect import find_video_rect, norm_poly_to_tile_px


def _make_distinct_scene(seed: int, w: int = 320, h: int = 180) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 75, dtype=np.uint8)
    # Add subtle texture across whole scene + bold geometric shapes so video_rect is distinct from black bars
    noise = rng.integers(-15, 16, size=(h, w, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for _ in range(18):
        x1, y1 = int(rng.integers(10, w - 50)), int(rng.integers(10, h - 40))
        x2, y2 = x1 + int(rng.integers(20, 70)), y1 + int(rng.integers(15, 50))
        col = tuple(int(c) for c in rng.integers(50, 240, size=3))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
        cv2.circle(img, (x1 + 10, y1 + 10), 8, (255, 255, 255), 2)
    return img


def test_mixed_two_store_grid_with_shared_osd_label_and_tile_move(tmp_path):
    reg = CameraRegistry(root_dir=str(tmp_path / "reg"))
    scene_a = _make_distinct_scene(101)
    scene_b = _make_distinct_scene(999)
    scene_unmarked = _make_distinct_scene(555)

    zones_a = [{"name": "Sleep Lab", "type": "sop", "polygon": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]}]
    zones_b = [{"name": "Door", "type": "door", "polygon": [[0.0, 0.0], [0.4, 0.0], [0.4, 0.5], [0.0, 0.5]]}]

    # Both stores share the exact same OSD label "Camera 09"
    reg.save_camera("andheri_lux", "cam09", scene_a, zones_a, label_osd="Camera 09")
    reg.save_camera("bandra_west", "cam09", scene_b, zones_b, label_osd="Camera 09")

    # Test 1: Mixed grid resolves each tile to the right (store_key, camera_key), and unmarked stays unmapped
    m_a = reg.resolve_tile(scene_a, ocr_label="Camera 09")
    m_b = reg.resolve_tile(scene_b, ocr_label="Camera 09")
    m_u = reg.resolve_tile(scene_unmarked, ocr_label="Camera 09")  # Same OSD label must NOT map unmarked!

    assert m_a.status == "mapped" and (m_a.store_key, m_a.camera_key) == ("andheri_lux", "cam09")
    assert m_b.status == "mapped" and (m_b.store_key, m_b.camera_key) == ("bandra_west", "cam09")
    assert m_u.status == "camera_unmapped"

    # Test 2: Move camera_a into a 12up tile vs 4up tile (different resolution) -> zones rescale cleanly
    tile_12up = cv2.resize(scene_a, (640, 272))
    tile_4up = cv2.resize(scene_a, (960, 540))
    res_12 = reg.resolve_tile(tile_12up, ocr_label="Camera 09")
    res_4 = reg.resolve_tile(tile_4up, ocr_label="Camera 09")
    assert res_12.status == "mapped" and res_4.status == "mapped"
    assert res_12.rescaled_zones[0]["polygon_norm"] == zones_a[0]["polygon"]
    assert res_4.rescaled_zones[0]["polygon_px"][1][0] > res_12.rescaled_zones[0]["polygon_px"][1][0]


def test_letterboxed_tile_maps_zones_into_video_rect_not_cell():
    scene = _make_distinct_scene(77, w=320, h=180)
    # Embed 320x180 video inside a 400x260 cell with 40px black bars top/bottom & left/right
    cell = np.zeros((260, 400, 3), dtype=np.uint8)
    cell[40:220, 40:360] = scene

    vrect = find_video_rect(cell)
    vx, vy, vw, vh = vrect
    assert 36 <= vx <= 44
    assert 36 <= vy <= 44
    assert 312 <= vw <= 328
    assert 172 <= vh <= 188

    pts = norm_poly_to_tile_px([[0.0, 0.0], [1.0, 1.0]], vrect)
    assert pts[0][0] == vx and pts[0][1] == vy
    assert pts[1][0] == vx + vw and pts[1][1] == vy + vh


def test_remark_bumps_version_and_preserves_older_records(tmp_path):
    reg = CameraRegistry(root_dir=str(tmp_path / "reg"))
    scene = _make_distinct_scene(33)
    z1 = [{"name": "Sleep Lab", "type": "sop", "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]}]
    e1 = reg.save_camera("andheri_lux", "cam08", scene, z1, label_osd="Camera 08")
    assert e1["version"] == 1

    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    bus.append({"bot": "elrond", "record_type": "tile_mapping", "store_key": "andheri_lux", "camera_key": "cam08", "ts_content": "2026-12-16T11:00:00", "frame_hash": "h1", "geometry_version": "v1", "payload": {}}, caller_bot="elrond")

    z2 = [{"name": "Mattress Zone", "type": "sop", "polygon": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]}]
    e2 = reg.save_camera("andheri_lux", "cam08", scene, z2, label_osd="Camera 08")
    assert e2["version"] == 2

    bus.append({"bot": "elrond", "record_type": "tile_mapping", "store_key": "andheri_lux", "camera_key": "cam08", "ts_content": "2026-12-16T12:00:00", "frame_hash": "h2", "geometry_version": "v2", "payload": {}}, caller_bot="elrond")
    rows = bus.query(bot="elrond", record_type="tile_mapping")
    assert [r["geometry_version"] for r in rows] == ["v1", "v2"]


def test_unmarked_camera_produces_no_zone_claims_and_flags_elrond(tmp_path):
    reg = CameraRegistry(root_dir=str(tmp_path / "reg"))  # Empty registry -> all tiles unmarked
    bus = EventBus(db_path=str(tmp_path / "e.db"), jsonl_path=str(tmp_path / "e.jsonl"))
    cap = CaptureManager(backend="tablet", layout="4up")
    grid = np.zeros((360, 640, 3), dtype=np.uint8)
    cf = cap.frame_from_grid_image(grid, layout="4up", wall_ts=1000.0)

    elrond._RUNTIME.update({"last_tile_status": {}, "recent_records": [], "errors": []})
    frodo._RUNTIME.update({"last_seq": 0, "cust_counter": 0, "customers": {}, "id_to_customer": {}, "identity_map": {}, "staff_ids": set(), "recent_records": []})

    shared = {
        "camera_registry": reg,
        "ts_content_grid": "2026-12-16T11:00:00",
        "ocr_label_fn": lambda tkey, img: "Camera 08",
    }
    ctx_e = make_bot_context(elrond.NAME, bus, elrond.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)
    elrond.run(ctx_e)
    assert elrond.health()["state"] == "degraded"
    assert elrond.health()["metrics"]["unmapped_count"] == 4

    # Even if a track lands on tile_00, Frodo refuses to emit any zone claims
    bus.append({"bot": "legolas", "record_type": "track", "store_key": "andheri_lux", "camera_key": "tile_00", "layout": "4up", "ts_content": "2026-12-16T11:00:05", "frame_hash": "h1", "speed_observed": 2.0, "payload": {"track_id": 1, "bbox": [10, 10, 40, 80], "allow_floor_entry": True}}, caller_bot="legolas")
    ctx_f = make_bot_context(frodo.NAME, bus, frodo.DEFAULT_CONFIG, "andheri_lux", "2026-12-16", config_dir=str(tmp_path / "cfg"), current_frame=cf, shared_runtime=shared)
    frodo.run(ctx_f)
    assert bus.query(bot="frodo", record_type="dwell") == []
    assert bus.query(bot="frodo", record_type="zone_enter") == []
