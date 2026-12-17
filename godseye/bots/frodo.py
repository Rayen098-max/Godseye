"""
Frodo - The Customer Bot (v4).
Owns one journey record stream per visitor: entry, zone_enter, zone_exit, dwell, exit, revisit.
Resolves zones inside the camera's true video rectangle (tilerect) via Elrond's registry
and emits zero zone claims for unmapped, unmarked, or stale cameras. Never describes staff.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional

from godseye.core.capture import save_evidence_crop
from godseye.core.geometry_utils import crop_box_padded, point_in_poly

NAME = "frodo"
OWNS = "Owns customer visitor journeys (entry, zone_enter, zone_exit, dwell, exit, revisit); never describes staff."

DEFAULT_CONFIG: Dict[str, Any] = {
    "min_dwell_sec": 3.0,
    "exit_timeout_sec": 30.0,
    "group_merge_window_sec": 4.0,
    "crops_root": "data/crops",
    "save_zone_crops": True,
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet run",
    "last_seq": 0,
    "cust_counter": 0,
    "group_counter": 0,
    "last_entry_ts": None,
    "current_group_id": "GRP-001",
    "identity_map": {},
    "staff_ids": set(),
    "id_to_customer": {},
    "customers": {},
    "recent_records": [],
    "errors": [],
}


def _parse_iso(ts: str) -> Optional[float]:
    try:
        return datetime.fromisoformat(ts).timestamp()
    except Exception:
        return None


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "customers_total": _RUNTIME["cust_counter"],
            "active_customers": sum(1 for c in _RUNTIME["customers"].values() if c["active"]),
        },
    }


def _lookup_camera_zones(frame, skey: str, ckey: str, resolved_tiles: Dict[str, Any]):
    for tkey, info in resolved_tiles.items():
        if info.get("store_key") == skey and info.get("camera_key") == ckey:
            tile = frame.tiles.get(tkey) if frame else None
            vx, vy, vw, vh = info.get("video_rect", (0, 0, 640, 360))
            crop = (tile[vy : vy + vh, vx : vx + vw] if (tile is not None and vw > 0 and vh > 0) else tile)
            return crop, vw or 640, vh or 360, info.get("zones", []), info.get("status", "camera_unmapped")
    return None, 640, 360, [], "camera_unmapped"


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    missing_deps: List[str] = []
    for dep in ("legolas", "elrond", "gollum", "sam"):
        dh = ctx.bus.get_bot_health(dep)
        if dh and dh.get("state") in ("failed", "stopped"):
            missing_deps.append(dep)
    if missing_deps:
        ts_c = ctx.shared_runtime.get("ts_content_grid") or datetime.now().isoformat(timespec="seconds")
        fhash = getattr(ctx.current_frame, "grid_hash", None) or "waiting"
        ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "waiting_on",
                "store_key": ctx.store_name,
                "camera_key": "GRID",
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"waiting_on": missing_deps},
            }
        )
        _RUNTIME["state"] = "degraded"
        _RUNTIME["detail"] = f"waiting_on {', '.join(missing_deps)}"
        ctx.bus.update_health("degraded", _RUNTIME["detail"])
        return

    for ir in ctx.bus.read(bot="gollum", record_types=["identity_merge", "identity_split"], since_seq=0, limit=500):
        tid = ir["payload"].get("track_id")
        iid = ir["payload"].get("identity_id")
        if tid is not None and iid:
            _RUNTIME["identity_map"][(ir["store_key"], ir["camera_key"], int(tid))] = iid

    for sr in ctx.bus.read(bot="sam", record_type="staff_present", since_seq=0, limit=500):
        iid = sr["payload"].get("identity_id")
        if iid:
            _RUNTIME["staff_ids"].add(iid)

    tracks = ctx.bus.read(bot="legolas", record_type="track", since_seq=_RUNTIME["last_seq"], limit=300)
    resolved_tiles = ctx.shared_runtime.get("resolved_tiles", {})
    frame = ctx.current_frame
    min_dwell = float(cfg.get("min_dwell_sec", 3.0))
    exit_timeout = float(cfg.get("exit_timeout_sec", 30.0))
    group_win = float(cfg.get("group_merge_window_sec", 4.0))

    latest_ts_seen = None
    for tr in tracks:
        _RUNTIME["last_seq"] = max(_RUNTIME["last_seq"], tr["seq"])
        skey = tr["store_key"]
        ckey = tr["camera_key"]
        tid = tr["payload"].get("track_id")
        if tid is None:
            continue
        iid = _RUNTIME["identity_map"].get((skey, ckey, int(tid)), f"{skey}:{ckey}:{tid}")
        if iid in _RUNTIME["staff_ids"]:
            continue

        ts_c = tr["ts_content"]
        latest_ts_seen = ts_c
        t_sec = _parse_iso(ts_c) or 0.0
        fhash = tr["frame_hash"]
        bbox = tr["payload"].get("bbox") or []
        if len(bbox) != 4:
            continue

        video_crop, vw, vh, cam_zones, m_status = _lookup_camera_zones(frame, skey, ckey, resolved_tiles)
        # Do NOT produce any zone claims for unmarked, unmapped, or stale cameras
        if m_status != "mapped" or not cam_zones:
            continue

        cx, cy = (bbox[0] + bbox[2]) / 2.0, bbox[3]
        door_zones = [z for z in cam_zones if z.get("type") == "door" or z["name"].lower() == "door"]
        sop_zones = [z for z in cam_zones if z.get("type") not in ("door", "ignore") and z["name"].lower() not in ("door", "ignore")]

        in_door = any(point_in_poly((cx, cy), z["polygon_norm"], vw, vh) for z in door_zones)

        cid = _RUNTIME["id_to_customer"].get(iid)
        if cid is None:
            if not in_door and not tr["payload"].get("allow_floor_entry"):
                continue
            _RUNTIME["cust_counter"] += 1
            cid = f"CUST-{_RUNTIME['cust_counter']:03d}"
            if _RUNTIME["last_entry_ts"] is None or (t_sec - _RUNTIME["last_entry_ts"]) > group_win:
                _RUNTIME["group_counter"] += 1
                _RUNTIME["current_group_id"] = f"GRP-{_RUNTIME['group_counter']:03d}"
            _RUNTIME["last_entry_ts"] = t_sec
            _RUNTIME["id_to_customer"][iid] = cid
            _RUNTIME["customers"][cid] = {
                "customer_id": cid,
                "group_id": _RUNTIME["current_group_id"],
                "identity_id": iid,
                "store_key": skey,
                "active": True,
                "has_entered_floor": not in_door,
                "entry_ts": ts_c,
                "last_seen_ts": ts_c,
                "last_camera": ckey,
                "last_hash": fhash,
                "last_layout": tr.get("layout"),
                "zone_enter_ts": {},
                "dwell_emitted": set(),
            }
            rec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "entry",
                    "store_key": skey,
                    "camera_key": ckey,
                    "layout": tr.get("layout"),
                    "ts_content": ts_c,
                    "frame_hash": fhash,
                    "geometry_version": tr.get("geometry_version"),
                    "speed_commanded": tr.get("speed_commanded"),
                    "speed_observed": tr.get("speed_observed"),
                    "trust": tr.get("trust", "high"),
                    "payload": {"customer_id": cid, "group_id": _RUNTIME["current_group_id"], "identity_id": iid, "mapping_status": m_status},
                }
            )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

        cust = _RUNTIME["customers"][cid]
        if not cust["active"]:
            cust["active"] = True
            cust["last_seen_ts"] = ts_c
            rec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "revisit",
                    "store_key": skey,
                    "camera_key": ckey,
                    "layout": tr.get("layout"),
                    "ts_content": ts_c,
                    "frame_hash": fhash,
                    "geometry_version": tr.get("geometry_version"),
                    "speed_commanded": tr.get("speed_commanded"),
                    "speed_observed": tr.get("speed_observed"),
                    "trust": tr.get("trust", "high"),
                    "payload": {"customer_id": cid, "group_id": cust["group_id"], "identity_id": iid, "mapping_status": m_status},
                }
            )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

        cust["last_seen_ts"] = ts_c
        cust["last_camera"] = ckey
        cust["last_hash"] = fhash
        cust["last_layout"] = tr.get("layout")

        if not in_door:
            cust["has_entered_floor"] = True
        elif in_door and cust["has_entered_floor"]:
            ent_t = _parse_iso(cust["entry_ts"]) or t_sec
            if (t_sec - ent_t) > 5.0:
                cust["active"] = False
                rec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "exit",
                        "store_key": skey,
                        "camera_key": ckey,
                        "layout": tr.get("layout"),
                        "ts_content": ts_c,
                        "frame_hash": fhash,
                        "geometry_version": tr.get("geometry_version"),
                        "speed_commanded": tr.get("speed_commanded"),
                        "speed_observed": tr.get("speed_observed"),
                        "trust": tr.get("trust", "high"),
                        "payload": {"customer_id": cid, "group_id": cust["group_id"], "reason": "door_exit", "mapping_status": m_status},
                    }
                )
                if rec:
                    _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]
                continue

        inside_now = set()
        for z in sop_zones:
            zname = z["name"]
            if point_in_poly((cx, cy), z["polygon_norm"], vw, vh):
                inside_now.add(zname)
                if zname not in cust["zone_enter_ts"]:
                    cust["zone_enter_ts"][zname] = ts_c
                    rec = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "zone_enter",
                            "store_key": skey,
                            "camera_key": ckey,
                            "layout": tr.get("layout"),
                            "ts_content": ts_c,
                            "frame_hash": fhash,
                            "geometry_version": tr.get("geometry_version"),
                            "speed_commanded": tr.get("speed_commanded"),
                            "speed_observed": tr.get("speed_observed"),
                            "trust": tr.get("trust", "high"),
                            "payload": {"customer_id": cid, "group_id": cust["group_id"], "zone": zname, "mapping_status": m_status},
                        }
                    )
                    if rec:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

                z_start = _parse_iso(cust["zone_enter_ts"][zname]) or t_sec
                dwell_sec = max(0.0, t_sec - z_start)
                if dwell_sec >= min_dwell and zname not in cust["dwell_emitted"]:
                    cust["dwell_emitted"].add(zname)
                    crop_path = None
                    if cfg.get("save_zone_crops", True) and video_crop is not None:
                        crop_bgr = crop_box_padded(video_crop, bbox, pad=50)
                        crop_path, fhash = save_evidence_crop(crop_bgr, cfg.get("crops_root", "data/crops"), ctx.date_str, NAME, f"{skey}_{ckey}", ts_c)
                    rec = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "dwell",
                            "store_key": skey,
                            "camera_key": ckey,
                            "layout": tr.get("layout"),
                            "ts_content": ts_c,
                            "frame_hash": fhash,
                            "crop_path": crop_path,
                            "geometry_version": tr.get("geometry_version"),
                            "speed_commanded": tr.get("speed_commanded"),
                            "speed_observed": tr.get("speed_observed"),
                            "trust": tr.get("trust", "high"),
                            "payload": {"customer_id": cid, "group_id": cust["group_id"], "zone": zname, "dwell_sec": round(dwell_sec, 1), "mapping_status": m_status},
                        }
                    )
                    if rec:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

        cam_znames = {z["name"] for z in sop_zones}
        for zname in list(cust["zone_enter_ts"].keys()):
            if zname in cam_znames and zname not in inside_now:
                z_start = _parse_iso(cust["zone_enter_ts"].pop(zname)) or t_sec
                rec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "zone_exit",
                        "store_key": skey,
                        "camera_key": ckey,
                        "layout": tr.get("layout"),
                        "ts_content": ts_c,
                        "frame_hash": fhash,
                        "geometry_version": tr.get("geometry_version"),
                        "speed_commanded": tr.get("speed_commanded"),
                        "speed_observed": tr.get("speed_observed"),
                        "trust": tr.get("trust", "high"),
                        "payload": {"customer_id": cid, "group_id": cust["group_id"], "zone": zname, "dwell_sec": round(max(0.0, t_sec - z_start), 1), "mapping_status": m_status},
                    }
                )
                if rec:
                    _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    if latest_ts_seen:
        now_c = _parse_iso(latest_ts_seen) or 0.0
        for cid, cust in _RUNTIME["customers"].items():
            if cust["active"]:
                last_c = _parse_iso(cust["last_seen_ts"]) or now_c
                if (now_c - last_c) > exit_timeout:
                    cust["active"] = False
                    rec = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "exit",
                            "store_key": cust["store_key"],
                            "camera_key": cust["last_camera"],
                            "layout": cust.get("last_layout"),
                            "ts_content": latest_ts_seen,
                            "frame_hash": cust["last_hash"],
                            "payload": {"customer_id": cid, "group_id": cust["group_id"], "reason": "timeout"},
                        }
                    )
                    if rec:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    _RUNTIME["state"] = "ok"
    _RUNTIME["detail"] = f"customers={_RUNTIME['cust_counter']} active={health()['metrics']['active_customers']}"
    ctx.bus.update_health("ok", _RUNTIME["detail"], metrics=health()["metrics"])


def lane() -> Dict[str, Any]:
    return {
        "name": NAME,
        "owns": OWNS,
        "health": health(),
        "recent_records": list(_RUNTIME["recent_records"]),
        "errors": list(_RUNTIME["errors"][-10:]),
        "evidence": [r.get("crop_path") or r.get("frame_hash") for r in _RUNTIME["recent_records"][-10:]],
    }
