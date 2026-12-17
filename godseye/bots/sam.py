"""
Sam - The CRE (Staff Presence & Conduct) Bot (v4).
Owns staff presence and conduct backed by JPEG crops and a daily vision-model crop budget.
Uses Elrond's camera-keyed rescaled zones and never emits zone claims on unmarked/unmapped cameras.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional
import cv2
import numpy as np

from godseye.core.capture import save_evidence_crop
from godseye.core.geometry_utils import crop_box_padded, extract_torso_hist, hist_similarity, point_in_poly
from hybrid_auditor import HybridAuditor

NAME = "sam"
OWNS = "Owns CRE staff presence, visitor approach, and zone conduct claims backed by JPEG evidence crops."

DEFAULT_CONFIG: Dict[str, Any] = {
    "daily_crop_budget": 200,
    "crops_root": "data/crops",
    "cre_hist_corr_threshold": 0.70,
    "blue_uniform_pixel_ratio": 0.28,
    "conduct_vocabulary": ["demonstration", "water", "brochure", "tablet", "walk_to_door", "observation"],
    "critical_8pt_zones": ["Sleep Lab", "Mattress Zone", "Mattress Recommender T", "Foot Massager"],
    "use_ollama_vision": True,
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet run",
    "last_seq": 0,
    "identity_map": {},
    "staff_identities": {},
    "crops_used_today": 0,
    "zone_crop_done": set(),
    "auditor": None,
    "recent_records": [],
    "errors": [],
}


def _match_cre_uniform(frame_bgr: np.ndarray, bbox: List[float], cre_suits: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Optional[str]:
    hist = extract_torso_hist(frame_bgr, bbox)
    thr = float(cfg.get("cre_hist_corr_threshold", 0.70))
    for suit in cre_suits:
        if hist_similarity(hist, suit["hist"]) >= thr:
            return str(suit["name"])

    h_img, w_img = frame_bgr.shape[:2]
    x1, y1 = max(0, min(w_img, int(bbox[0]))), max(0, min(h_img, int(bbox[1])))
    x2, y2 = max(0, min(w_img, int(bbox[2]))), max(0, min(h_img, int(bbox[3])))
    h_box = y2 - y1
    if h_box <= 2 or x2 <= x1:
        return None
    torso = frame_bgr[y1 + int(h_box * 0.20) : y1 + int(h_box * 0.58), x1:x2]
    if torso.size == 0:
        return None
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ratio_req = float(cfg.get("blue_uniform_pixel_ratio", 0.28))

    blue_coat = (h_ch >= 92) & (h_ch <= 135) & (s_ch >= 35) & (s_ch <= 195) & (v_ch >= 60) & (v_ch <= 215)
    dark_blue_tee = (h_ch >= 92) & (h_ch <= 138) & (s_ch >= 35) & (v_ch >= 18) & (v_ch <= 115)
    if float(np.mean(blue_coat)) >= ratio_req:
        return "CRE_Blue_Coat"
    if float(np.mean(dark_blue_tee)) >= ratio_req:
        return "CRE_Dark_Blue_Tee"
    return None


def _classify_conduct(observation: str, vocab: List[str]) -> str:
    low = observation.lower()
    if "water" in low or "bottle" in low or "coffee" in low or "tea" in low:
        return "water" if "water" in vocab else vocab[0]
    if "brochure" in low or "card" in low or "miniature" in low:
        return "brochure" if "brochure" in vocab else vocab[0]
    if "tab" in low or "tablet" in low or "website" in low:
        return "tablet" if "tablet" in vocab else vocab[0]
    if "door" in low or "walk" in low:
        return "walk_to_door" if "walk_to_door" in vocab else vocab[0]
    if any(k in low for k in ("demo", "flip", "lying", "lie", "sit", "massag", "reclin", "show")):
        return "demonstration" if "demonstration" in vocab else vocab[0]
    return "observation" if "observation" in vocab else vocab[0]


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "staff_identities": len(_RUNTIME["staff_identities"]),
            "crops_used_today": _RUNTIME["crops_used_today"],
        },
    }


def _find_camera_context(frame, skey: str, ckey: str, resolved_tiles: Dict[str, Any]):
    for tkey, info in resolved_tiles.items():
        if info.get("store_key") == skey and info.get("camera_key") == ckey:
            tile = frame.tiles.get(tkey) if frame else None
            if tile is not None:
                vx, vy, vw, vh = info.get("video_rect", (0, 0, tile.shape[1], tile.shape[0]))
                crop = tile[vy : vy + vh, vx : vx + vw] if (vw > 0 and vh > 0) else tile
                return crop, info.get("zones", []), info.get("status", "mapped")
            return None, info.get("zones", []), info.get("status", "mapped")
    return None, [], "camera_unmapped"


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    for dep in ("legolas", "gollum", "elrond"):
        dh = ctx.bus.get_bot_health(dep)
        if dh and dh.get("state") in ("failed", "stopped"):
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
                    "payload": {"waiting_on": [dep]},
                }
            )
            _RUNTIME["state"] = "degraded"
            _RUNTIME["detail"] = f"waiting_on {dep}"
            ctx.bus.update_health("degraded", _RUNTIME["detail"])
            return

    for ir in ctx.bus.read(bot="gollum", record_types=["identity_merge", "identity_split"], since_seq=0, limit=500):
        tid = ir["payload"].get("track_id")
        iid = ir["payload"].get("identity_id")
        if tid is not None and iid:
            _RUNTIME["identity_map"][(ir["store_key"], ir["camera_key"], int(tid))] = iid

    tracks = ctx.bus.read(bot="legolas", record_type="track", since_seq=_RUNTIME["last_seq"], limit=300)
    if not tracks:
        _RUNTIME["state"] = "ok"
        _RUNTIME["detail"] = f"staff={len(_RUNTIME['staff_identities'])} crops={_RUNTIME['crops_used_today']}"
        ctx.bus.update_health("ok", _RUNTIME["detail"], metrics=health()["metrics"])
        return

    resolved_tiles = ctx.shared_runtime.get("resolved_tiles", {})
    frame = ctx.current_frame
    budget = int(cfg.get("daily_crop_budget", 200))
    vocab = list(cfg.get("conduct_vocabulary", DEFAULT_CONFIG["conduct_vocabulary"]))
    critical_zones = set(cfg.get("critical_8pt_zones", DEFAULT_CONFIG["critical_8pt_zones"]))
    vision_fn = ctx.shared_runtime.get("sam_vision_fn")

    for tr in tracks:
        _RUNTIME["last_seq"] = max(_RUNTIME["last_seq"], tr["seq"])
        skey = tr["store_key"]
        ckey = tr["camera_key"]
        tid = tr["payload"].get("track_id")
        if tid is None:
            continue
        iid = _RUNTIME["identity_map"].get((skey, ckey, int(tid)), f"{skey}:{ckey}:{tid}")
        bbox = tr["payload"].get("bbox") or []
        ts_c = tr["ts_content"]
        fhash = tr["frame_hash"]

        video_crop, cam_zones, m_status = _find_camera_context(frame, skey, ckey, resolved_tiles)
        uniform_name = tr["payload"].get("forced_cre_suit") or _RUNTIME["staff_identities"].get(iid)
        if not uniform_name and video_crop is not None and len(bbox) == 4:
            uniform_name = _match_cre_uniform(video_crop, bbox, [], cfg)

        if not uniform_name:
            continue

        _RUNTIME["staff_identities"][iid] = uniform_name
        rec = ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "staff_present",
                "store_key": skey,
                "camera_key": ckey,
                "layout": tr.get("layout"),
                "ts_content": ts_c,
                "frame_hash": fhash,
                "geometry_version": tr.get("geometry_version"),
                "speed_commanded": tr.get("speed_commanded"),
                "speed_observed": tr.get("speed_observed"),
                "trust": tr.get("trust", "high"),
                "payload": {"identity_id": iid, "track_id": int(tid), "uniform": uniform_name, "bbox": bbox},
            }
        )
        if rec:
            _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

        # Never make zone claims on unmapped or stale cameras
        if m_status != "mapped" or video_crop is None or len(bbox) != 4:
            continue

        vh, vw = video_crop.shape[:2]
        cx, cy = (bbox[0] + bbox[2]) / 2.0, bbox[3]
        for z in cam_zones:
            zname = z["name"]
            if z.get("type") == "ignore":
                continue
            if not point_in_poly((cx, cy), z["polygon_norm"], vw, vh):
                continue
            if (iid, zname) in _RUNTIME["zone_crop_done"]:
                continue
            _RUNTIME["zone_crop_done"].add((iid, zname))

            crop_bgr = crop_box_padded(video_crop, bbox, pad=50)
            crop_path, crop_hash = save_evidence_crop(crop_bgr, cfg.get("crops_root", "data/crops"), ctx.date_str, NAME, f"{skey}_{ckey}", ts_c)

            if _RUNTIME["crops_used_today"] >= budget:
                nr = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "needs_review",
                        "store_key": skey,
                        "camera_key": ckey,
                        "layout": tr.get("layout"),
                        "ts_content": ts_c,
                        "frame_hash": crop_hash,
                        "crop_path": crop_path,
                        "geometry_version": tr.get("geometry_version"),
                        "speed_commanded": tr.get("speed_commanded"),
                        "speed_observed": tr.get("speed_observed"),
                        "trust": "low",
                        "payload": {"identity_id": iid, "zone": zname, "reason": "daily_crop_budget_exhausted", "budget": budget},
                    }
                )
                if nr:
                    _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [nr])[-40:]
                continue

            _RUNTIME["crops_used_today"] += 1
            is_crit = any(cz.lower() in zname.lower() for cz in critical_zones)
            if vision_fn is not None:
                ai_res = vision_fn(crop_bgr, zname, iid, is_crit)
            elif cfg.get("use_ollama_vision", True):
                lock = ctx.shared_runtime.get("vision_lock")
                if _RUNTIME["auditor"] is None:
                    _RUNTIME["auditor"] = HybridAuditor()
                if lock is not None:
                    with lock:
                        ai_res = _RUNTIME["auditor"].analyze_zone_crop(crop_bgr, zname, iid, is_critical_8pt=is_crit)
                else:
                    ai_res = _RUNTIME["auditor"].analyze_zone_crop(crop_bgr, zname, iid, is_critical_8pt=is_crit)
            else:
                ai_res = {"observation": f"CRE in {zname}", "customer_performing_action": False, "staff_present": True, "confidence": "LOW"}

            obs = str(ai_res.get("observation", ""))
            conduct = _classify_conduct(obs, vocab)
            crec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "staff_conduct",
                    "store_key": skey,
                    "camera_key": ckey,
                    "layout": tr.get("layout"),
                    "ts_content": ts_c,
                    "frame_hash": crop_hash,
                    "crop_path": crop_path,
                    "geometry_version": tr.get("geometry_version"),
                    "speed_commanded": tr.get("speed_commanded"),
                    "speed_observed": tr.get("speed_observed"),
                    "trust": "high" if str(ai_res.get("confidence", "LOW")).upper() == "HIGH" else "low",
                    "payload": {
                        "identity_id": iid,
                        "zone": zname,
                        "conduct": conduct,
                        "observation": obs,
                        "customer_performing_action": bool(ai_res.get("customer_performing_action", False)),
                        "staff_present": bool(ai_res.get("staff_present", True)),
                        "confidence": ai_res.get("confidence", "LOW"),
                        "needs_review": bool(ai_res.get("needs_review", False)),
                        "mapping_status": m_status,
                    },
                }
            )
            if crec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [crec])[-40:]

    _RUNTIME["state"] = "ok"
    _RUNTIME["detail"] = f"staff={len(_RUNTIME['staff_identities'])} crops={_RUNTIME['crops_used_today']}/{budget}"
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
