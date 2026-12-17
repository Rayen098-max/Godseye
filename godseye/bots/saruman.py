"""
Saruman - The Adversary Bot (Phase 5, optional).
Runs only on low-margin claims that Gandalf passed, capped at ~20 claims/day.
Tries to break the pass; if it succeeds, moves the claim to needs_review.
Never overturns a claim on its own.
"""
from typing import Any, Dict

from hybrid_auditor import HybridAuditor

NAME = "saruman"
OWNS = "Owns adversarial re-checking of low-margin Gandalf passes (capped/day); escalates breaks to needs_review."

DEFAULT_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "max_claims_per_day": 20,
    "low_margin_threshold": 0.65,
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Idle",
    "last_seq": 0,
    "reviewed_today": 0,
    "broken_to_review": 0,
    "auditor": None,
    "recent_records": [],
    "errors": [],
}


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "reviewed_today": _RUNTIME["reviewed_today"],
            "broken_to_review": _RUNTIME["broken_to_review"],
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    if not cfg.get("enabled", True):
        _RUNTIME["state"] = "ok"
        _RUNTIME["detail"] = "Disabled by config"
        ctx.bus.update_health("ok", _RUNTIME["detail"], metrics=health()["metrics"])
        return

    cap = int(cfg.get("max_claims_per_day", 20))
    if _RUNTIME["reviewed_today"] >= cap:
        _RUNTIME["state"] = "ok"
        _RUNTIME["detail"] = f"Daily cap reached ({cap})"
        ctx.bus.update_health("ok", _RUNTIME["detail"], metrics=health()["metrics"])
        return

    margin_thr = float(cfg.get("low_margin_threshold", 0.65))
    verdicts = ctx.bus.read(bot="gandalf", record_type="verdict", since_seq=_RUNTIME["last_seq"], limit=100)
    adv_fn = ctx.shared_runtime.get("saruman_adversary_fn")

    for vr in verdicts:
        _RUNTIME["last_seq"] = max(_RUNTIME["last_seq"], vr["seq"])
        if _RUNTIME["reviewed_today"] >= cap:
            break
        pl = vr["payload"]
        if pl.get("disposition") != "pass":
            continue
        if float(pl.get("margin", 1.0)) > margin_thr:
            continue

        _RUNTIME["reviewed_today"] += 1
        broken = False
        reason = "upheld"

        if adv_fn is not None:
            broken, reason = adv_fn(vr)
        elif vr.get("crop_path"):
            import cv2
            crop = cv2.imread(vr["crop_path"])
            if crop is not None:
                if _RUNTIME["auditor"] is None:
                    _RUNTIME["auditor"] = HybridAuditor()
                prompt = (
                    "Challenge this pass claim strictly. Look for reasons the customer did NOT physically "
                    "perform the action (e.g. only hand pointing or staff acting alone). "
                    'Return JSON: {"broken": true/false, "reason": "<short factual reason>"}'
                )
                try:
                    lock = ctx.shared_runtime.get("vision_lock")
                    if lock is not None:
                        with lock:
                            raw = _RUNTIME["auditor"]._call_ollama(prompt, image_bgr=crop)
                    else:
                        raw = _RUNTIME["auditor"]._call_ollama(prompt, image_bgr=crop)
                    parsed = _RUNTIME["auditor"]._extract_json(raw)
                    broken = bool(parsed.get("broken", False))
                    reason = str(parsed.get("reason", "adversarial challenge"))
                except Exception as e:
                    reason = f"adversary_error:{e}"

        if broken:
            _RUNTIME["broken_to_review"] += 1
        rec = ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "adversarial_challenge",
                "store_key": vr["store_key"],
                "camera_key": vr["camera_key"],
                "layout": vr.get("layout"),
                "ts_content": vr["ts_content"],
                "frame_hash": vr.get("frame_hash"),
                "crop_path": vr.get("crop_path"),
                "payload": {
                    "target_event_id": pl.get("target_event_id"),
                    "broken": broken,
                    "new_disposition": "needs_review" if broken else "pass",
                    "reason": reason,
                },
            }
        )
        if rec:
            _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    _RUNTIME["state"] = "ok"
    _RUNTIME["detail"] = f"reviewed={_RUNTIME['reviewed_today']}/{cap} broken={_RUNTIME['broken_to_review']}"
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
