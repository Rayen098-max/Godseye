"""
Aragorn - The Interaction Bot.
Owns joining visitors (Frodo) and CRE staff (Sam): pair, approach_latency, served_by,
handoff, and walk_to_door records with confidence. Never scores SOPs.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional

from godseye.core.geometry_utils import rect_distance

NAME = "aragorn"
OWNS = "Owns customer-to-CRE pairing, approach latency, served_by, handoff, and walk_to_door links."

DEFAULT_CONFIG: Dict[str, Any] = {
    "proximity_norm_threshold": 0.14,
    "frame_width_ref": 640.0,
    "handoff_window_sec": 20.0,
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet run",
    "last_frodo_seq": 0,
    "last_sam_seq": 0,
    "last_track_seq": 0,
    "customer_entries": {},      # customer_id -> {"ts": str, "camera": str, "hash": str}
    "paired": set(),             # (customer_id, staff_id)
    "served_by": {},             # customer_id -> staff_id (latest)
    "latest_cust_boxes": {},     # (camera, identity_id) -> {"bbox": ..., "ts": ...}
    "latest_staff_boxes": {},    # (camera, staff_id) -> {"bbox": ..., "ts": ..., "crop_path": ...}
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
            "pairs_total": len(_RUNTIME["paired"]),
            "customers_served": len(_RUNTIME["served_by"]),
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    missing_deps: List[str] = []
    for dep in ("frodo", "sam"):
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

    # Load identity mappings & frodo/sam events
    id_map: Dict[tuple, str] = {}
    for ir in ctx.bus.read(bot="gollum", record_types=["identity_merge", "identity_split"], since_seq=0, limit=500):
        tid = ir["payload"].get("track_id")
        iid = ir["payload"].get("identity_id")
        if tid is not None and iid:
            id_map[(ir["camera"], int(tid))] = iid

    cust_by_id: Dict[str, str] = {}
    for fr in ctx.bus.read(bot="frodo", since_seq=_RUNTIME["last_frodo_seq"], limit=300):
        _RUNTIME["last_frodo_seq"] = max(_RUNTIME["last_frodo_seq"], fr["seq"])
        cid = fr["payload"].get("customer_id")
        iid = fr["payload"].get("identity_id")
        if cid and iid:
            cust_by_id[iid] = cid
        if fr["record_type"] == "entry" and cid:
            _RUNTIME["customer_entries"][cid] = {"ts": fr["ts_content"], "camera": fr["camera"], "hash": fr["frame_hash"], "identity_id": iid}
        elif fr["record_type"] == "exit" and cid and cid in _RUNTIME["served_by"]:
            staff_id = _RUNTIME["served_by"][cid]
            # Check if staff was nearby at exit for walk_to_door
            s_box_info = _RUNTIME["latest_staff_boxes"].get((fr["camera"], staff_id))
            if s_box_info:
                rec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "walk_to_door",
                        "camera": fr["camera"],
                        "ts_content": fr["ts_content"],
                        "frame_hash": fr["frame_hash"],
                        "crop_path": s_box_info.get("crop_path"),
                        "payload": {"customer_id": cid, "staff_id": staff_id, "confidence": 0.8},
                    }
                )
                if rec:
                    _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    for sr in ctx.bus.read(bot="sam", since_seq=_RUNTIME["last_sam_seq"], limit=300):
        _RUNTIME["last_sam_seq"] = max(_RUNTIME["last_sam_seq"], sr["seq"])
        sid = sr["payload"].get("identity_id")
        if not sid:
            continue
        if sr["record_type"] == "staff_present":
            _RUNTIME["latest_staff_boxes"][(sr["camera"], sid)] = {
                "bbox": sr["payload"].get("bbox"),
                "ts": sr["ts_content"],
                "hash": sr["frame_hash"],
                "crop_path": sr.get("crop_path"),
            }
        elif sr["record_type"] == "staff_conduct" and sr["payload"].get("conduct") == "walk_to_door":
            for cid, ent in _RUNTIME["customer_entries"].items():
                if ent["camera"] == sr["camera"]:
                    rec = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "walk_to_door",
                            "camera": sr["camera"],
                            "ts_content": sr["ts_content"],
                            "frame_hash": sr["frame_hash"],
                            "crop_path": sr.get("crop_path"),
                            "payload": {"customer_id": cid, "staff_id": sid, "confidence": 0.85},
                        }
                    )
                    if rec:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    # Track customer bboxes from Legolas to measure spatial pairing
    for tr in ctx.bus.read(bot="legolas", record_type="track", since_seq=_RUNTIME["last_track_seq"], limit=300):
        _RUNTIME["last_track_seq"] = max(_RUNTIME["last_track_seq"], tr["seq"])
        tid = tr["payload"].get("track_id")
        if tid is None:
            continue
        iid = id_map.get((tr["camera"], int(tid)), f"{tr['camera']}:{tid}")
        bbox = tr["payload"].get("bbox")
        if bbox and len(bbox) == 4:
            _RUNTIME["latest_cust_boxes"][(tr["camera"], iid)] = {
                "bbox": bbox,
                "ts": tr["ts_content"],
                "hash": tr["frame_hash"],
                "speed_commanded": tr.get("speed_commanded"),
                "speed_observed": tr.get("speed_observed"),
            }

    dist_thr = float(cfg.get("proximity_norm_threshold", 0.14)) * float(cfg.get("frame_width_ref", 640.0))

    # Pair customers and staff on same camera
    for cid, ent in _RUNTIME["customer_entries"].items():
        iid = ent.get("identity_id")
        for (scam, sid), sinfo in _RUNTIME["latest_staff_boxes"].items():
            cinfo = _RUNTIME["latest_cust_boxes"].get((scam, iid)) if iid else None
            if not cinfo or not sinfo.get("bbox"):
                continue
            d = rect_distance(tuple(cinfo["bbox"]), tuple(sinfo["bbox"]))
            if d > dist_thr:
                continue

            conf = round(max(0.5, min(0.99, 1.0 - (d / max(1.0, dist_thr)) * 0.45)), 3)
            if (cid, sid) not in _RUNTIME["paired"]:
                _RUNTIME["paired"].add((cid, sid))
                ent_t = _parse_iso(ent["ts"])
                st_t = _parse_iso(sinfo["ts"])
                latency = round(max(0.0, st_t - ent_t), 1) if (ent_t and st_t) else None

                prec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "pair",
                        "camera": scam,
                        "ts_content": sinfo["ts"],
                        "frame_hash": sinfo["hash"],
                        "crop_path": sinfo.get("crop_path"),
                        "speed_commanded": cinfo.get("speed_commanded"),
                        "speed_observed": cinfo.get("speed_observed"),
                        "payload": {"customer_id": cid, "staff_id": sid, "distance_px": round(d, 1), "confidence": conf},
                    }
                )
                if prec:
                    _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [prec])[-40:]

                if latency is not None:
                    lrec = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "approach_latency",
                            "camera": scam,
                            "ts_content": sinfo["ts"],
                            "frame_hash": sinfo["hash"],
                            "payload": {"customer_id": cid, "staff_id": sid, "latency_sec": latency, "confidence": conf},
                        }
                    )
                    if lrec:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [lrec])[-40:]

                prev_sid = _RUNTIME["served_by"].get(cid)
                if prev_sid and prev_sid != sid:
                    hrec = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "handoff",
                            "camera": scam,
                            "ts_content": sinfo["ts"],
                            "frame_hash": sinfo["hash"],
                            "payload": {"customer_id": cid, "from_staff": prev_sid, "to_staff": sid, "confidence": conf},
                        }
                    )
                    if hrec:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [hrec])[-40:]

                _RUNTIME["served_by"][cid] = sid
                srec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "served_by",
                        "camera": scam,
                        "ts_content": sinfo["ts"],
                        "frame_hash": sinfo["hash"],
                        "payload": {"customer_id": cid, "staff_id": sid, "confidence": conf},
                    }
                )
                if srec:
                    _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [srec])[-40:]

    _RUNTIME["state"] = "ok"
    _RUNTIME["detail"] = f"pairs={len(_RUNTIME['paired'])} served={len(_RUNTIME['served_by'])}"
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
