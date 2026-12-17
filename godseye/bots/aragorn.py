"""
Aragorn - The Interaction Bot (v4).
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
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet run",
    "last_frodo_seq": 0,
    "last_sam_seq": 0,
    "last_track_seq": 0,
    "customer_entries": {},
    "paired": set(),
    "served_by": {},
    "latest_cust_boxes": {},
    "latest_staff_boxes": {},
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
        "metrics": {"pairs_total": len(_RUNTIME["paired"]), "customers_served": len(_RUNTIME["served_by"])},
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

    id_map: Dict[tuple, str] = {}
    for ir in ctx.bus.read(bot="gollum", record_types=["identity_merge", "identity_split"], since_seq=0, limit=500):
        tid = ir["payload"].get("track_id")
        iid = ir["payload"].get("identity_id")
        if tid is not None and iid:
            id_map[(ir["store_key"], ir["camera_key"], int(tid))] = iid

    for fr in ctx.bus.read(bot="frodo", since_seq=_RUNTIME["last_frodo_seq"], limit=300):
        _RUNTIME["last_frodo_seq"] = max(_RUNTIME["last_frodo_seq"], fr["seq"])
        cid = fr["payload"].get("customer_id")
        iid = fr["payload"].get("identity_id")
        if fr["record_type"] == "entry" and cid:
            _RUNTIME["customer_entries"][cid] = {"ts": fr["ts_content"], "store_key": fr["store_key"], "camera_key": fr["camera_key"], "layout": fr.get("layout"), "hash": fr["frame_hash"], "identity_id": iid}
        elif fr["record_type"] == "exit" and cid and cid in _RUNTIME["served_by"]:
            staff_id = _RUNTIME["served_by"][cid]
            s_box_info = _RUNTIME["latest_staff_boxes"].get((fr["store_key"], fr["camera_key"], staff_id))
            if s_box_info:
                rec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "walk_to_door",
                        "store_key": fr["store_key"],
                        "camera_key": fr["camera_key"],
                        "layout": fr.get("layout"),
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
            _RUNTIME["latest_staff_boxes"][(sr["store_key"], sr["camera_key"], sid)] = {
                "bbox": sr["payload"].get("bbox"),
                "ts": sr["ts_content"],
                "hash": sr["frame_hash"],
                "layout": sr.get("layout"),
                "crop_path": sr.get("crop_path"),
            }
        elif sr["record_type"] == "staff_conduct" and sr["payload"].get("conduct") == "walk_to_door":
            for cid, ent in _RUNTIME["customer_entries"].items():
                if ent["store_key"] == sr["store_key"] and ent["camera_key"] == sr["camera_key"]:
                    rec = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "walk_to_door",
                            "store_key": sr["store_key"],
                            "camera_key": sr["camera_key"],
                            "layout": sr.get("layout"),
                            "ts_content": sr["ts_content"],
                            "frame_hash": sr["frame_hash"],
                            "crop_path": sr.get("crop_path"),
                            "payload": {"customer_id": cid, "staff_id": sid, "confidence": 0.85},
                        }
                    )
                    if rec:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    for tr in ctx.bus.read(bot="legolas", record_type="track", since_seq=_RUNTIME["last_track_seq"], limit=300):
        _RUNTIME["last_track_seq"] = max(_RUNTIME["last_track_seq"], tr["seq"])
        tid = tr["payload"].get("track_id")
        if tid is None:
            continue
        iid = id_map.get((tr["store_key"], tr["camera_key"], int(tid)), f"{tr['store_key']}:{tr['camera_key']}:{tid}")
        bbox = tr["payload"].get("bbox")
        if bbox and len(bbox) == 4:
            _RUNTIME["latest_cust_boxes"][(tr["store_key"], tr["camera_key"], iid)] = {
                "bbox": bbox,
                "ts": tr["ts_content"],
                "hash": tr["frame_hash"],
                "layout": tr.get("layout"),
                "speed_commanded": tr.get("speed_commanded"),
                "speed_observed": tr.get("speed_observed"),
            }

    dist_thr = float(cfg.get("proximity_norm_threshold", 0.14)) * float(cfg.get("frame_width_ref", 640.0))
    for cid, ent in _RUNTIME["customer_entries"].items():
        iid = ent.get("identity_id")
        for (sskey, scam, sid), sinfo in _RUNTIME["latest_staff_boxes"].items():
            if sskey != ent["store_key"]:
                continue
            cinfo = _RUNTIME["latest_cust_boxes"].get((sskey, scam, iid)) if iid else None
            if not cinfo or not sinfo.get("bbox"):
                continue
            d = rect_distance(tuple(cinfo["bbox"]), tuple(sinfo["bbox"]))
            if d > dist_thr:
                continue

            conf = round(max(0.5, min(0.99, 1.0 - (d / max(1.0, dist_thr)) * 0.45)), 3)
            if (cid, sid) not in _RUNTIME["paired"]:
                _RUNTIME["paired"].add((cid, sid))
                ent_t, st_t = _parse_iso(ent["ts"]), _parse_iso(sinfo["ts"])
                latency = round(max(0.0, st_t - ent_t), 1) if (ent_t and st_t) else None

                prec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "pair",
                        "store_key": sskey,
                        "camera_key": scam,
                        "layout": sinfo.get("layout") or cinfo.get("layout"),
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
                    ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "approach_latency",
                            "store_key": sskey,
                            "camera_key": scam,
                            "layout": sinfo.get("layout"),
                            "ts_content": sinfo["ts"],
                            "frame_hash": sinfo["hash"],
                            "payload": {"customer_id": cid, "staff_id": sid, "latency_sec": latency, "confidence": conf},
                        }
                    )

                prev_sid = _RUNTIME["served_by"].get(cid)
                if prev_sid and prev_sid != sid:
                    ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "handoff",
                            "store_key": sskey,
                            "camera_key": scam,
                            "layout": sinfo.get("layout"),
                            "ts_content": sinfo["ts"],
                            "frame_hash": sinfo["hash"],
                            "payload": {"customer_id": cid, "from_staff": prev_sid, "to_staff": sid, "confidence": conf},
                        }
                    )

                _RUNTIME["served_by"][cid] = sid
                ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "served_by",
                        "store_key": sskey,
                        "camera_key": scam,
                        "layout": sinfo.get("layout"),
                        "ts_content": sinfo["ts"],
                        "frame_hash": sinfo["hash"],
                        "payload": {"customer_id": cid, "staff_id": sid, "confidence": conf},
                    }
                )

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
