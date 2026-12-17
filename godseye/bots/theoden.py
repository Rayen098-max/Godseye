"""
Theoden - Alerts Bot.
Owns what reaches a human and who.
Default posture: everything stays in the log EXCEPT:
  1. dead_feed
  2. failed_recovery
  3. coverage_gap_gt_10pct
  4. 8pt_needs_review
"""
import json
import os
import subprocess
from typing import Any, Dict, List

NAME = "theoden"
OWNS = "Owns alert triage and human escalation; surfaces only cable loss, unmapped tiles, throttling, failed recovery, coverage gaps, and 8-pt needs_review."

DEFAULT_CONFIG: Dict[str, Any] = {
    "escalate_kinds": [
        "dead_feed",
        "cable_loss",
        "unmapped_tiles",
        "throttling",
        "failed_recovery",
        "coverage_gap_gt_10pct",
        "8pt_needs_review",
    ],
    "alerts_jsonl_path": "data/alerts.jsonl",
    "enable_windows_toast": False,
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Idle",
    "last_seq": 0,
    "escalated_total": 0,
    "suppressed_total": 0,
    "active_alerts": [],
    "recent_records": [],
    "errors": [],
}


def _send_windows_toast(title: str, body: str) -> None:
    safe_t = title.replace("'", "''")
    safe_b = body.replace("'", "''")
    ps = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
        "$xml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
        "$texts = $xml.GetElementsByTagName('text');"
        f"$texts.Item(0).AppendChild($xml.CreateTextNode('{safe_t}')) > $null;"
        f"$texts.Item(1).AppendChild($xml.CreateTextNode('{safe_b}')) > $null;"
        "$toast = [Windows.UI.Notifications.ToastNotification]::new($xml);"
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('Godseye').Show($toast);"
    )
    try:
        subprocess.Popen(["powershell", "-NoProfile", "-Command", ps], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "escalated_total": _RUNTIME["escalated_total"],
            "suppressed_total": _RUNTIME["suppressed_total"],
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    escalate_kinds = set(cfg.get("escalate_kinds", DEFAULT_CONFIG["escalate_kinds"]))
    alerts_path = cfg.get("alerts_jsonl_path", "data/alerts.jsonl")

    reqs = ctx.bus.read(record_type="alert_request", since_seq=_RUNTIME["last_seq"], limit=200)
    for req in reqs:
        _RUNTIME["last_seq"] = max(_RUNTIME["last_seq"], req["seq"])
        pl = req["payload"]
        kind = str(pl.get("kind") or "unknown")
        msg = str(pl.get("message") or kind)

        if kind in escalate_kinds:
            _RUNTIME["escalated_total"] += 1
            alert_entry = {
                "ts_content": req["ts_content"],
                "store_key": req["store_key"],
                "camera_key": req["camera_key"],
                "source_bot": req["bot"],
                "kind": kind,
                "severity": pl.get("severity", "high"),
                "message": msg,
            }
            _RUNTIME["active_alerts"] = (_RUNTIME["active_alerts"] + [alert_entry])[-50:]

            os.makedirs(os.path.dirname(os.path.abspath(alerts_path)), exist_ok=True)
            with open(alerts_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(alert_entry, ensure_ascii=False) + "\n")

            if cfg.get("enable_windows_toast", False):
                _send_windows_toast(f"Godseye Alert: {kind}", msg)

            rec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "human_alert",
                    "store_key": req["store_key"],
                    "camera_key": req["camera_key"],
                    "layout": req.get("layout"),
                    "ts_content": req["ts_content"],
                    "frame_hash": req.get("frame_hash"),
                    "crop_path": req.get("crop_path"),
                    "payload": alert_entry,
                }
            )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]
        else:
            _RUNTIME["suppressed_total"] += 1
            rec = ctx.bus.write(
                {
                    "bot": NAME,
                    "record_type": "alert_suppressed",
                    "store_key": req["store_key"],
                    "camera_key": req["camera_key"],
                    "layout": req.get("layout"),
                    "ts_content": req["ts_content"],
                    "frame_hash": req.get("frame_hash"),
                    "crop_path": req.get("crop_path"),
                    "payload": {"source_bot": req["bot"], "kind": kind, "message": msg},
                }
            )
            if rec:
                _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    _RUNTIME["state"] = "degraded" if _RUNTIME["escalated_total"] > 0 else "ok"
    _RUNTIME["detail"] = f"escalated={_RUNTIME['escalated_total']} suppressed={_RUNTIME['suppressed_total']}"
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
