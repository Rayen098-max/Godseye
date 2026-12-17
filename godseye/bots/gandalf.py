"""
Gandalf - The Auditor Bot (v4).
Owns whether a claim is true:
- Evidence gate (store_key, camera_key, ts_content, frame_hash/crop_path)
- Time gate
- Speed gate (<= 2x)
- Resolution gate (rejects grid-mode / 12up claims with `resolution_too_low`)
- Mapping gate (rejects unmarked, stale, or unmapped camera zone claims with `camera_unmapped`)
- Ledger re-derivation & two-source 8-pt SOP checks
- Arithmetic closure & per-bot rejection trust score
"""
import json
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

NAME = "gandalf"
OWNS = "Owns claim verification and SOP dispositioning: evidence, time, speed, resolution, mapping, and two-source gates."

EIGHT_PT_PARAMS = {"P06", "P08", "P09", "P18"}
REASON_CODES = {
    "no_evidence",
    "time_mismatch",
    "count_mismatch",
    "model_disagrees",
    "low_confidence",
    "occluded",
    "speed_too_high",
    "resolution_too_low",
    "camera_unmapped",
    "upstream_failed",
    "arithmetic_unclosed",
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "sops_path": "audit_sops.json",
    "time_tolerance_sec": 60.0,
    "max_valid_speed": 2.0,
    "min_mattress_dwell_sec": 3.0,
    "required_mattress_count": 3,
    "closure_tolerance": 1,
    "low_margin_threshold": 0.65,
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet run",
    "last_seq": 0,
    "verdicts_total": 0,
    "bot_stats": {},
    "scored_customers": set(),
    "session_degraded": False,
    "recent_records": [],
    "errors": [],
}


def _parse_iso(ts: Optional[str]) -> Optional[float]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts)).timestamp()
    except Exception:
        return None


def verify_claim_against_evidence(
    claim: Dict[str, Any],
    evidence_rec: Optional[Dict[str, Any]],
    frodo_dwells: List[Dict[str, Any]],
    vision_reads: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    upstream_unhealthy: bool = False,
) -> Tuple[str, Optional[str], Dict[str, Any]]:
    if upstream_unhealthy:
        return "unverifiable", "upstream_failed", {"reason": "Upstream dependency stopped or failed"}

    ev = evidence_rec or claim
    cam_key = ev.get("camera_key") or ev.get("camera")
    store_key = ev.get("store_key")
    if not store_key or not cam_key or not ev.get("ts_content") or (not ev.get("frame_hash") and not ev.get("crop_path")):
        return "reject", "no_evidence", {}

    pl = claim.get("payload", {})
    ev_pl = ev.get("payload", {})

    # Resolution gate (v4): a claim from 12up / grid mode cannot pass as an SOP finding
    layout = claim.get("layout") or ev.get("layout") or pl.get("layout") or ev_pl.get("layout")
    mode = pl.get("mode") or ev_pl.get("mode")
    if layout == "12up" or mode == "grid":
        return "reject", "resolution_too_low", {"layout": layout, "mode": mode}

    # Mapping gate (v4): no zone claim from unmarked, stale, or unmapped camera
    m_status = pl.get("mapping_status") or ev_pl.get("mapping_status")
    if cam_key in ("unmapped", "GRID") or store_key == "unmapped" or m_status in ("camera_unmapped", "stale_calibration", "unmarked"):
        return "reject", "camera_unmapped", {"camera_key": cam_key, "mapping_status": m_status}

    # Speed gate
    spd_obs = claim.get("speed_observed") if claim.get("speed_observed") is not None else ev.get("speed_observed")
    spd_cmd = claim.get("speed_commanded") if claim.get("speed_commanded") is not None else ev.get("speed_commanded")
    eff_spd = spd_obs if spd_obs is not None else spd_cmd
    if eff_spd is not None and float(eff_spd) > float(cfg.get("max_valid_speed", 2.0)):
        return "reject", "speed_too_high", {"effective_speed": float(eff_spd)}

    # Time gate
    claim_ts_str = pl.get("claim_ts") or claim.get("ts_content")
    ev_ts_str = ev.get("ts_content")
    ct, et = _parse_iso(claim_ts_str), _parse_iso(ev_ts_str)
    tol = float(cfg.get("time_tolerance_sec", 60.0))
    if ct is not None and et is not None and abs(ct - et) > tol:
        return "reject", "time_mismatch", {"claim_ts": claim_ts_str, "evidence_ts": ev_ts_str, "delta_sec": round(abs(ct - et), 1)}

    # Occlusion / low trust
    if pl.get("occluded") or ev_pl.get("occluded"):
        return "reject", "occluded", {}
    if ev.get("trust") == "low":
        return "downgrade", "low_confidence", {}

    # Ledger re-derivation for mattress count
    param_id = str(pl.get("parameter_id") or "")
    claim_kind = str(pl.get("claim_kind") or "")
    if param_id == "P09" or claim_kind == "lay_on_three_mattresses":
        min_dwell = float(cfg.get("min_mattress_dwell_sec", 3.0))
        req_count = int(cfg.get("required_mattress_count", 3))
        distinct_mattresses = {
            d["payload"].get("zone")
            for d in frodo_dwells
            if d.get("record_type") == "dwell"
            and any(k in str(d["payload"].get("zone", "")).lower() for k in ("mattress", "bedding"))
            and float(d["payload"].get("dwell_sec", 0.0)) >= min_dwell
        }
        if len(distinct_mattresses) < req_count:
            return "reject", "count_mismatch", {"required": req_count, "observed_distinct_dwells": len(distinct_mattresses)}

    # Two-source verification for 8-point parameters
    if param_id in EIGHT_PT_PARAMS:
        has_tracker = len(frodo_dwells) > 0
        agree_vision = [
            v for v in vision_reads
            if bool(v.get("payload", {}).get("customer_performing_action"))
            and str(v.get("payload", {}).get("confidence", "")).upper() == "HIGH"
        ]
        disagree_vision = [v for v in vision_reads if v.get("payload", {}).get("customer_performing_action") is False]
        if has_tracker and agree_vision:
            return "pass", None, {"sources": 2}
        if disagree_vision:
            return "needs_review", "model_disagrees", {"tracker": has_tracker, "vision_reads": len(vision_reads)}
        return "needs_review", "low_confidence", {"tracker": has_tracker, "vision_reads": len(vision_reads), "reason": "single_source_only"}

    return "pass", None, {}


def _record_bot_stat(source_bot: str, disposition: str) -> None:
    st = _RUNTIME["bot_stats"].setdefault(source_bot, {"total": 0, "rejected": 0})
    st["total"] += 1
    if disposition == "reject":
        st["rejected"] += 1


def _rejection_rates() -> Dict[str, float]:
    return {b: round(v["rejected"] / max(1, v["total"]), 4) for b, v in _RUNTIME["bot_stats"].items()}


def _evaluate_customer_scorecard(
    cid: str,
    cust_events: List[Dict[str, Any]],
    sam_events: List[Dict[str, Any]],
    aragorn_events: List[Dict[str, Any]],
    sops: Dict[str, Any],
    cfg: Dict[str, Any],
    upstream_unhealthy: bool,
) -> Dict[str, Any]:
    dwells = [e for e in cust_events if e["record_type"] == "dwell"]
    zones_visited = {str(d["payload"].get("zone", "")) for d in dwells}
    entries = [e for e in cust_events if e["record_type"] == "entry"]
    exits = [e for e in cust_events if e["record_type"] == "exit"]

    duration_min = 0.0
    if entries and exits:
        t0, t1 = _parse_iso(entries[0]["ts_content"]), _parse_iso(exits[-1]["ts_content"])
        if t0 is not None and t1 is not None:
            duration_min = max(0.0, (t1 - t0) / 60.0)

    is_3min = duration_min <= float(sops.get("store_rules", {}).get("non_mall_exception_minutes", 3.0))
    group_id = entries[0]["payload"].get("group_id", "GRP-001") if entries else "GRP-001"
    store_key = entries[0]["store_key"] if entries else "unknown"
    day_type = "Weekday"
    if entries:
        dt0 = _parse_iso(entries[0]["ts_content"])
        if dt0 is not None and datetime.fromtimestamp(dt0).weekday() >= 5:
            day_type = "Weekend"

    zone_map = {
        "P06": ("Sleep Lab", "Sleep_Lab"),
        "P07": ("Chair and Desk", "Chair_Desk", "Adjustable_Desk"),
        "P08": ("Foot Massager", "Foot_Massager"),
        "P09": ("Mattress Zone", "Mattress", "Bedding"),
        "P10": ("Recliner Bed", "Recliner_Bed"),
        "P11": ("Recliner Sofa", "Massage_Recliner", "Recliner_Sofa"),
        "P12": ("Chair and Desk", "Chair"),
        "P13": ("Accessories",),
        "P18": ("Mattress Recommender T", "Mattress_Recommender_T"),
        "P19": ("Touchscreen TV", "Touchscreen_TV"),
    }

    param_results: Dict[str, Dict[str, Any]] = {}
    needs_review_8pt: List[str] = []

    for p in sops.get("parameters", []):
        pid = p["id"]
        if upstream_unhealthy:
            param_results[pid] = {"status": "UNVERIFIABLE", "evidence": "Upstream bot stopped/failed"}
            continue
        if pid == "P02":
            paired = any(a["record_type"] == "pair" and a["payload"].get("customer_id") == cid for a in aragorn_events)
            param_results[pid] = {"status": "PASS" if paired else "FAIL", "evidence": "Aragorn pairing" if paired else "No door pairing"}
        elif pid == "P04":
            water = any(s["record_type"] == "staff_conduct" and s["payload"].get("conduct") == "water" for s in sam_events)
            param_results[pid] = {"status": "PASS" if water else "FAIL", "evidence": "Sam water crop" if water else "Not observed"}
        elif pid == "P05":
            param_results[pid] = {"status": "PASS" if duration_min > 10.0 else "FAIL", "evidence": f"{duration_min:.1f} mins"}
        elif pid == "P14":
            tab = any(s["record_type"] == "staff_conduct" and s["payload"].get("conduct") == "tablet" for s in sam_events)
            param_results[pid] = {"status": "PASS" if tab else "FAIL", "evidence": "Sam tablet crop" if tab else "Not observed"}
        elif pid == "P15":
            bro = any(s["record_type"] == "staff_conduct" and s["payload"].get("conduct") == "brochure" for s in sam_events)
            param_results[pid] = {"status": "PASS" if bro else "FAIL", "evidence": "Sam brochure crop" if bro else "Not observed"}
        elif pid == "P16":
            wtd = any(a["record_type"] == "walk_to_door" and a["payload"].get("customer_id") == cid for a in aragorn_events)
            param_results[pid] = {"status": "PASS" if wtd else "FAIL", "evidence": "Aragorn walk_to_door" if wtd else "Not observed"}
        elif pid in zone_map:
            prefixes = zone_map[pid]
            matched_dwells = [d for d in dwells if any(px.lower() in str(d["payload"].get("zone", "")).lower() for px in prefixes)]
            if not matched_dwells:
                param_results[pid] = {"status": "FAIL", "evidence": f"No dwell in {prefixes[0]}"}
                continue
            if pid == "P09":
                distinct_z = {d["payload"].get("zone") for d in matched_dwells}
                if len(distinct_z) < int(cfg.get("required_mattress_count", 3)):
                    param_results[pid] = {"status": "FAIL", "evidence": f"Only {len(distinct_z)} mattress zone(s)"}
                    continue
            if pid in EIGHT_PT_PARAMS:
                vis_hits = [s for s in sam_events if s["record_type"] == "staff_conduct" and any(px.lower() in str(s["payload"].get("zone", "")).lower() for px in prefixes)]
                claim_stub = {**matched_dwells[0], "payload": {**matched_dwells[0].get("payload", {}), "parameter_id": pid}}
                disp, rcode, _ = verify_claim_against_evidence(claim_stub, matched_dwells[0], matched_dwells, vis_hits, cfg, upstream_unhealthy=False)
                if disp == "pass":
                    param_results[pid] = {"status": "PASS", "evidence": f"Ledger + Sam crop verified ({len(matched_dwells)} dwells)"}
                elif disp == "needs_review":
                    param_results[pid] = {"status": "NEEDS_REVIEW", "evidence": f"Two-source check: {rcode}"}
                    needs_review_8pt.append(pid)
                else:
                    param_results[pid] = {"status": "FAIL", "evidence": f"Rejected: {rcode}"}
            else:
                param_results[pid] = {"status": "PASS", "evidence": f"Frodo dwell in {matched_dwells[0]['payload'].get('zone')}"}
        else:
            param_results[pid] = {"status": "FAIL", "evidence": "Not observed in ledger"}

    scenarios = []
    if any("mattress" in z.lower() or "bedding" in z.lower() for z in zones_visited):
        scenarios.append("S1_Mattress_Customer")
    if any("sofa" in z.lower() or "recliner" in z.lower() for z in zones_visited):
        scenarios.append("S3_Direct_Sofa")
    if any("chair" in z.lower() or "desk" in z.lower() for z in zones_visited):
        scenarios.append("S4_Chair_Desk_Mandate")

    return {
        "store_key": store_key,
        "customer_id": cid,
        "group_id": group_id,
        "day_type": day_type,
        "duration_minutes": round(duration_min, 2),
        "is_3min_exception": is_3min,
        "scenarios_triggered": scenarios,
        "scenario_notes": f"Zones visited: {', '.join(sorted(zones_visited)) or 'None'}",
        "parameter_results": param_results,
        "needs_review_8pt": needs_review_8pt,
    }


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "verdicts_total": _RUNTIME["verdicts_total"],
            "scored_customers": len(_RUNTIME["scored_customers"]),
            "session_degraded": _RUNTIME["session_degraded"],
            "rejection_rate_by_bot": _rejection_rates(),
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    with open(cfg.get("sops_path", "audit_sops.json"), "r", encoding="utf-8") as f:
        sops = json.load(f)

    upstream_unhealthy = False
    for dep in ("bilbo", "legolas", "elrond", "gollum", "frodo", "sam", "aragorn"):
        dh = ctx.bus.get_bot_health(dep)
        if dh and dh.get("state") in ("failed", "stopped"):
            upstream_unhealthy = True
    if ctx.bus.read(record_type="waiting_on", since_seq=_RUNTIME["last_seq"], limit=50):
        upstream_unhealthy = True

    new_events = ctx.bus.read(since_seq=_RUNTIME["last_seq"], limit=400)
    frodo_all = ctx.bus.read(bot="frodo", since_seq=0, limit=1000)
    sam_all = ctx.bus.read(bot="sam", since_seq=0, limit=1000)
    aragorn_all = ctx.bus.read(bot="aragorn", since_seq=0, limit=1000)

    total_entries = sum(1 for e in frodo_all if e["record_type"] == "entry")
    total_exits = sum(1 for e in frodo_all if e["record_type"] == "exit")
    tol = int(cfg.get("closure_tolerance", 1))
    close_session = bool(ctx.shared_runtime.get("close_session", False))
    closure_ok = (abs(total_entries - total_exits) <= tol) if close_session else True
    _RUNTIME["session_degraded"] = not closure_ok

    for ev in new_events:
        _RUNTIME["last_seq"] = max(_RUNTIME["last_seq"], ev["seq"])
        if ev["bot"] in (NAME, "treebeard", "theoden", "gimli", "saruman"):
            continue
        if ev["record_type"] in ("claim", "staff_conduct", "dwell", "pair", "walk_to_door"):
            cid = ev["payload"].get("customer_id")
            cust_dwells = [d for d in frodo_all if d["record_type"] == "dwell" and (not cid or d["payload"].get("customer_id") == cid)]
            disp, rcode, details = verify_claim_against_evidence(ev, ev, cust_dwells, sam_all, cfg, upstream_unhealthy=upstream_unhealthy)
            _RUNTIME["verdicts_total"] += 1
            _record_bot_stat(ev["bot"], disp)
            vrec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "verdict",
                    "store_key": ev["store_key"],
                    "camera_key": ev["camera_key"],
                    "layout": ev.get("layout"),
                    "ts_content": ev["ts_content"],
                    "frame_hash": ev.get("frame_hash"),
                    "crop_path": ev.get("crop_path"),
                    "geometry_version": ev.get("geometry_version"),
                    "speed_commanded": ev.get("speed_commanded"),
                    "speed_observed": ev.get("speed_observed"),
                    "trust": ev.get("trust", "high"),
                    "payload": {
                        "target_event_id": ev["event_id"],
                        "target_bot": ev["bot"],
                        "target_type": ev["record_type"],
                        "disposition": disp,
                        "reason_code": rcode,
                        "margin": 0.6 if disp == "pass" and ev["record_type"] == "staff_conduct" else 0.9,
                        "details": details,
                    },
                }
            )
            if vrec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [vrec])[-40:]

            if disp == "needs_review" and str(ev["payload"].get("parameter_id") or "") in EIGHT_PT_PARAMS:
                ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "alert_request",
                        "store_key": ev["store_key"],
                        "camera_key": ev["camera_key"],
                        "layout": ev.get("layout"),
                        "ts_content": ev["ts_content"],
                        "frame_hash": ev.get("frame_hash"),
                        "crop_path": ev.get("crop_path"),
                        "payload": {"kind": "8pt_needs_review", "severity": "high", "message": f"8-pt SOP claim reached needs_review ({rcode})", "target_event_id": ev["event_id"]},
                    }
                )

    if closure_ok:
        exited_cids = {e["payload"]["customer_id"] for e in frodo_all if e["record_type"] == "exit" and "customer_id" in e["payload"]}
        for cid in sorted(exited_cids):
            if cid in _RUNTIME["scored_customers"]:
                continue
            _RUNTIME["scored_customers"].add(cid)
            cevs = [e for e in frodo_all if e["payload"].get("customer_id") == cid]
            scorecard = _evaluate_customer_scorecard(cid, cevs, sam_all, aragorn_all, sops, cfg, upstream_unhealthy)
            last_ev = cevs[-1]
            srec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "sop_scorecard",
                    "store_key": last_ev["store_key"],
                    "camera_key": last_ev["camera_key"],
                    "layout": last_ev.get("layout"),
                    "ts_content": last_ev["ts_content"],
                    "frame_hash": last_ev.get("frame_hash"),
                    "crop_path": last_ev.get("crop_path"),
                    "payload": {**scorecard, "unverifiable": upstream_unhealthy},
                }
            )
            if srec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [srec])[-40:]
            for pid in scorecard.get("needs_review_8pt", []):
                ctx.bus.write(
                    {
                        "bot": NAME,
                        "record_type": "alert_request",
                        "store_key": last_ev["store_key"],
                        "camera_key": last_ev["camera_key"],
                        "layout": last_ev.get("layout"),
                        "ts_content": last_ev["ts_content"],
                        "frame_hash": last_ev.get("frame_hash"),
                        "payload": {"kind": "8pt_needs_review", "severity": "high", "message": f"{cid} {pid} reached needs_review", "customer_id": cid, "parameter_id": pid},
                    }
                )

    _RUNTIME["state"] = "degraded" if (not closure_ok or upstream_unhealthy) else "ok"
    _RUNTIME["detail"] = (
        f"degraded(entries={total_entries},exits={total_exits})"
        if not closure_ok
        else f"verdicts={_RUNTIME['verdicts_total']} scorecards={len(_RUNTIME['scored_customers'])}"
    )
    ctx.bus.update_health(_RUNTIME["state"], _RUNTIME["detail"], metrics=health()["metrics"])


def lane() -> Dict[str, Any]:
    return {
        "name": NAME,
        "owns": OWNS,
        "health": health(),
        "recent_records": list(_RUNTIME["recent_records"]),
        "errors": list(_RUNTIME["errors"][-10:]),
        "evidence": [r.get("crop_path") or r.get("frame_hash") for r in _RUNTIME["recent_records"][-10:]],
    }
