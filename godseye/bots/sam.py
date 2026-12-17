"""
Sam - The CRE (Staff Presence & Conduct) Bot.
Owns staff presence and conduct: floor presence, visitor approach, and zone actions
backed by saved JPEG crops and a daily vision-model crop budget.
"""
import os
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
    "critical_8pt_zones": ["Sleep_Lab", "Mattress_Zone", "Mattress_Recommender_T", "Foot_Massager"],
    "use_ollama_vision": True,
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet run",
    "last_seq": 0,
    "identity_map": {},          # (camera, track_id) -> identity_id
    "staff_identities": {},      # identity_id -> uniform_name
    "crops_used_today": 0,
    "zone_crop_done": set(),     # (identity_id, zone_name)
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
    x1 = max(0, min(w_img, int(bbox[0])))
    y1 = max(0, min(h_img, int(bbox[1])))
    x2 = max(0, min(w_img, int(bbox[2])))
    y2 = max(0, min(h_img, int(bbox[3])))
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


def _classify_conduct(observation: str, zone_name: str, vocab: List[str]) -> str:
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
                    "camera": "GRID",
                    "ts_content": ts_c,
                    "frame_hash": fhash,
                    "payload": {"waiting_on": [dep]},
                }
            )
            _RUNTIME["state"] = "degraded"
            _RUNTIME["detail"] = f"waiting_on {dep}"
            ctx.bus.update_health("degraded", _RUNTIME["detail"])
            return

    # Refresh identity links from Gollum
    id_recs = ctx.bus.read(bot="gollum", record_types=["identity_merge", "identity_split"], since_seq=0, limit=500)
    for ir in id_recs:
        tid = ir["payload"].get("track_id")
        iid = ir["payload"].get("identity_id")
        if tid is not None and iid:
            _RUNTIME["identity_map"][(ir["camera"], int(tid))] = iid

    tracks = ctx.bus.read(bot="legolas", record_type="track", since_seq=_RUNTIME["last_seq"], limit=300)
    if not tracks:
        _RUNTIME["state"] = "ok"
        _RUNTIME["detail"] = f"staff={len(_RUNTIME['staff_identities'])} crops={_RUNTIME['crops_used_today']}"
        ctx.bus.update_health("ok", _RUNTIME["detail"], metrics=health()["metrics"])
        return

    geo_map = ctx.shared_runtime.get("geometry_map") or {"zones": {}, "doors": {}, "cre_suits": []}
    cre_suits = geo_map.get("cre_suits", [])
    zones_by_cam = geo_map.get("zones", {})
    frame = ctx.current_frame
    budget = int(cfg.get("daily_crop_budget", 200))
    vocab = list(cfg.get("conduct_vocabulary", DEFAULT_CONFIG["conduct_vocabulary"]))
    critical_zones = set(cfg.get("critical_8pt_zones", DEFAULT_CONFIG["critical_8pt_zones"]))
    vision_fn = ctx.shared_runtime.get("sam_vision_fn")

    for tr in tracks:
        _RUNTIME["last_seq"] = max(_RUNTIME["last_seq"], tr["seq"])
        cam = tr["camera"]
        tid = tr["payload"].get("track_id")
        if tid is None:
            continue
        iid = _RUNTIME["identity_map"].get((cam, int(tid)), f"{cam}:{tid}")
        bbox = tr["payload"].get("bbox") or []
        ts_c = tr["ts_content"]
        fhash = tr["frame_hash"]

        uniform_name = tr["payload"].get("forced_cre_suit") or _RUNTIME["staff_identities"].get(iid)
        if not uniform_name and frame is not None and cam in getattr(frame, "quads", {}) and len(bbox) == 4:
            uniform_name = _match_cre_uniform(frame.quads[cam], bbox, cre_suits, cfg)

        if not uniform_name:
            continue

        _RUNTIME["staff_identities"][iid] = uniform_name
        rec = ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "staff_present",
                "camera": cam,
                "ts_content": ts_c,
                "frame_hash": fhash,
                "geometry_version": tr.get("geometry_version"),
                "speed_commanded": tr.get("speed_commanded"),
                "speed_observed": tr.get("speed_observed"),
                "trust": tr.get("trust", "high"),
                "payload": {
                    "identity_id": iid,
                    "track_id": int(tid),
                    "uniform": uniform_name,
                    "bbox": bbox,
                },
            }
        )
        if rec:
            _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

        # Check zone conduct & vision crop read
        if frame is not None and cam in getattr(frame, "quads", {}) and len(bbox) == 4:
            quad = frame.quads[cam]
            qh, qw = quad.shape[:2]
            cx, cy = (bbox[0] + bbox[2]) / 2.0, bbox[3]
            for zname, poly in zones_by_cam.get(cam, {}).items():
                if not point_in_poly((cx, cy), poly, qw, qh):
                    continue
                if (iid, zname) in _RUNTIME["zone_crop_done"]:
                    continue
                _RUNTIME["zone_crop_done"].add((iid, zname))

                crop_bgr = crop_box_padded(quad, bbox, pad=50)
                crop_path, crop_hash = save_evidence_crop(
                    crop_bgr,
                    cfg.get("crops_root", "data/crops"),
                    ctx.date_str,
                    NAME,
                    cam,
                    ts_c,
                )

                if _RUNTIME["crops_used_today"] >= budget:
                    nr = ctx.bus.write(
                        {
                            "bot": NAME,
                            "record_type": "needs_review",
                            "camera": cam,
                            "ts_content": ts_c,
                            "frame_hash": crop_hash,
                            "crop_path": crop_path,
                            "geometry_version": tr.get("geometry_version"),
                            "speed_commanded": tr.get("speed_commanded"),
                            "speed_observed": tr.get("speed_observed"),
                            "trust": "low",
                            "payload": {
                                "identity_id": iid,
                                "zone": zname,
                                "reason": "daily_crop_budget_exhausted",
                                "budget": budget,
                            },
                        }
                    )
                    if nr:
                        _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [nr])[-40:]
                    continue

                _RUNTIME["crops_used_today"] += 1
                is_crit = any(zname.startswith(cz) or cz in zname for cz in critical_zones)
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
                conduct = _classify_conduct(obs, zname, vocab)
                crec = ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "staff_conduct",
                        "camera": cam,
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
