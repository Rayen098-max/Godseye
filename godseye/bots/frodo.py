"""
Frodo - The Customer Bot.
Owns one journey record stream per visitor: entry, zone_enter, zone_exit, dwell, exit, revisit.
Must never describe staff. Emits waiting_on if upstream dependencies are missing/stopped.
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
    "critical_8pt_zones": ["Sleep_Lab", "Mattress_Zone", "Mattress_Recommender_T", "Foot_Massager", "Bedding"],
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet run",
    "last_seq": 0,
    "cust_counter": 0,
    "group_counter": 0,
    "last_entry_ts": None,
    "current_group_id": "GRP-001",
    "identity_map": {},          # (camera, track_id) -> identity_id
    "staff_ids": set(),
    "id_to_customer": {},        # identity_id -> customer_id
    "customers": {},             # customer_id -> state dict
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
                "camera": "GRID",
                "ts_content": ts_c,
                "frame_hash": fhash,
                "payload": {"waiting_on": missing_deps},
            }
        )
        _RUNTIME["state"] = "degraded"
        _RUNTIME["detail"] = f"waiting_on {', '.join(missing_deps)}"
        ctx.bus.update_health("degraded", _RUNTIME["detail"])
        return

    # Sync identity map & staff exclusions from the log
    for ir in ctx.bus.read(bot="gollum", record_types=["identity_merge", "identity_split"], since_seq=0, limit=500):
        tid = ir["payload"].get("track_id")
        iid = ir["payload"].get("identity_id")
        if tid is not None and iid:
            _RUNTIME["identity_map"][(ir["camera"], int(tid))] = iid

    for sr in ctx.bus.read(bot="sam", record_type="staff_present", since_seq=0, limit=500):
        iid = sr["payload"].get("identity_id")
        if iid:
            _RUNTIME["staff_ids"].add(iid)

    tracks = ctx.bus.read(bot="legolas", record_type="track", since_seq=_RUNTIME["last_seq"], limit=300)
    geo_map = ctx.shared_runtime.get("geometry_map") or {"doors": {}, "zones": {}}
    doors_by_cam = geo_map.get("doors", {})
    zones_by_cam = geo_map.get("zones", {})
    frame = ctx.current_frame
    min_dwell = float(cfg.get("min_dwell_sec", 3.0))
    exit_timeout = float(cfg.get("exit_timeout_sec", 30.0))
    group_win = float(cfg.get("group_merge_window_sec", 4.0))

    latest_ts_seen = None
    for tr in tracks:
        _RUNTIME["last_seq"] = max(_RUNTIME["last_seq"], tr["seq"])
        cam = tr["camera"]
        tid = tr["payload"].get("track_id")
        if tid is None:
            continue
        iid = _RUNTIME["identity_map"].get((cam, int(tid)), f"{cam}:{tid}")
        if iid in _RUNTIME["staff_ids"]:
            continue  # Never describe staff

        ts_c = tr["ts_content"]
        latest_ts_seen = ts_c
        t_sec = _parse_iso(ts_c) or 0.0
        fhash = tr["frame_hash"]
        bbox = tr["payload"].get("bbox") or []
        if len(bbox) != 4:
            continue

        # Image dimensions for normalized polygon test
        if frame is not None and cam in getattr(frame, "quads", {}):
            qh, qw = frame.quads[cam].shape[:2]
        else:
            qw, qh = 640, 360
        cx, cy = (bbox[0] + bbox[2]) / 2.0, bbox[3]

        in_door = any(point_in_poly((cx, cy), poly, qw, qh) for poly in doors_by_cam.get(cam, {}).values())

        cid = _RUNTIME["id_to_customer"].get(iid)
        if cid is None:
            if not in_door and not tr["payload"].get("allow_floor_entry"):
                # Wait for door trigger unless floor-entry flag is set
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
                "active": True,
                "has_entered_floor": not in_door,
                "entry_ts": ts_c,
                "last_seen_ts": ts_c,
                "last_camera": cam,
                "last_hash": fhash,
                "zone_enter_ts": {},  # zone_name -> ts_str
                "dwell_emitted": set(),
            }
            rec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "entry",
                    "camera": cam,
                    "ts_content": ts_c,
                    "frame_hash": fhash,
                    "geometry_version": tr.get("geometry_version"),
                    "speed_commanded": tr.get("speed_commanded"),
                    "speed_observed": tr.get("speed_observed"),
                    "trust": tr.get("trust", "high"),
                    "payload": {"customer_id": cid, "group_id": _RUNTIME["current_group_id"], "identity_id": iid},
                }
            )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

        cust = _RUNTIME["customers"][cid]
        if not cust["active"]:
            # Re-entry of previously exited identity -> revisit
            cust["active"] = True
            cust["last_seen_ts"] = ts_c
            rec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "revisit",
                    "camera": cam,
                    "ts_content": ts_c,
                    "frame_hash": fhash,
                    "geometry_version": tr.get("geometry_version"),
                    "speed_commanded": tr.get("speed_commanded"),
                    "speed_observed": tr.get("speed_observed"),
                    "trust": tr.get("trust", "high"),
                    "payload": {"customer_id": cid, "group_id": cust["group_id"], "identity_id": iid},
                }
            )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

        cust["last_seen_ts"] = ts_c
        cust["last_camera"] = cam
        cust["last_hash"] = fhash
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
                        "camera": cam,
                        "ts_content": ts_c,
                        "frame_hash": fhash,
                        "geometry_version": tr.get("geometry_version"),
                        "speed_commanded": tr.get("speed_commanded"),
                        "speed_observed": tr.get("speed_observed"),
                        "trust": tr.get("trust", "high"),
                        "payload": {"customer_id": cid, "group_id": cust["group_id"], "reason": "door_exit"},
                    }
                )
                if rec:
                    _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]
                continue

        # Zone enter / exit / dwell checks
        inside_now = set()
        for zname, poly in zones_by_cam.get(cam, {}).items():
            if point_in_poly((cx, cy), poly, qw, qh):
                inside_now.add(zname)
                if zname not in cust["zone_enter_ts"]:
                    cust["zone_enter_ts"][zname] = ts_c
                    rec = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "zone_enter",
                            "camera": cam,
                            "ts_content": ts_c,
                            "frame_hash": fhash,
                            "geometry_version": tr.get("geometry_version"),
                            "speed_commanded": tr.get("speed_commanded"),
                            "speed_observed": tr.get("speed_observed"),
                            "trust": tr.get("trust", "high"),
                            "payload": {"customer_id": cid, "group_id": cust["group_id"], "zone": zname},
                        }
                    )
                    if rec:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

                z_start = _parse_iso(cust["zone_enter_ts"][zname]) or t_sec
                dwell_sec = max(0.0, t_sec - z_start)
                if dwell_sec >= min_dwell and zname not in cust["dwell_emitted"]:
                    cust["dwell_emitted"].add(zname)
                    crop_path = None
                    if cfg.get("save_zone_crops", True) and frame is not None and cam in getattr(frame, "quads", {}):
                        crop_bgr = crop_box_padded(frame.quads[cam], bbox, pad=50)
                        crop_path, fhash = save_evidence_crop(crop_bgr, cfg.get("crops_root", "data/crops"), ctx.date_str, NAME, cam, ts_c)
                    rec = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "dwell",
                            "camera": cam,
                            "ts_content": ts_c,
                            "frame_hash": fhash,
                            "crop_path": crop_path,
                            "geometry_version": tr.get("geometry_version"),
                            "speed_commanded": tr.get("speed_commanded"),
                            "speed_observed": tr.get("speed_observed"),
                            "trust": tr.get("trust", "high"),
                            "payload": {
                                "customer_id": cid,
                                "group_id": cust["group_id"],
                                "zone": zname,
                                "dwell_sec": round(dwell_sec, 1),
                            },
                        }
                    )
                    if rec:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

        # Check zone_exit for zones no longer occupied on this camera
        for zname in list(cust["zone_enter_ts"].keys()):
            if zname in zones_by_cam.get(cam, {}) and zname not in inside_now:
                z_start = _parse_iso(cust["zone_enter_ts"].pop(zname)) or t_sec
                rec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "zone_exit",
                        "camera": cam,
                        "ts_content": ts_c,
                        "frame_hash": fhash,
                        "geometry_version": tr.get("geometry_version"),
                        "speed_commanded": tr.get("speed_commanded"),
                        "speed_observed": tr.get("speed_observed"),
                        "trust": tr.get("trust", "high"),
                        "payload": {
                            "customer_id": cid,
                            "group_id": cust["group_id"],
                            "zone": zname,
                            "dwell_sec": round(max(0.0, t_sec - z_start), 1),
                        },
                    }
                )
                if rec:
                    _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    # Timeout inactive customers when content clock advances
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
                            "camera": cust["last_camera"],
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
