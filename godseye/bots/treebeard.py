"""
Treebeard - Trends and Workbook Bot.
Owns slow aggregation over settled, Gandalf-verified data:
daily/weekly rollups, weekday-vs-weekend comparisons, and the 3-tab Excel workbook.
"""
from datetime import datetime
from typing import Any, Dict

from audit_workbook import AuditWorkbook

NAME = "treebeard"
OWNS = "Owns daily/weekly rollups, weekday-vs-weekend comparisons, and writing the 3-tab Excel audit workbook."

DEFAULT_CONFIG: Dict[str, Any] = {
    "workbook_path": "godseye_audit_report.xlsx",
    "sops_path": "audit_sops.json",
}

_RUNTIME: Dict[str, Any] = {
    "state": "ok",
    "detail": "Not yet run",
    "last_seq": 0,
    "rollups_written": 0,
    "workbook_rows": 0,
    "recent_records": [],
    "errors": [],
}


def health() -> Dict[str, Any]:
    return {
        "state": _RUNTIME["state"],
        "detail": _RUNTIME["detail"],
        "metrics": {
            "rollups_written": _RUNTIME["rollups_written"],
            "workbook_rows": _RUNTIME["workbook_rows"],
        },
    }


def run(ctx) -> None:
    cfg = ctx.config.get_all()
    gh = ctx.bus.get_bot_health("gandalf")
    if gh and gh.get("state") in ("failed", "stopped"):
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
                "payload": {"waiting_on": ["gandalf"]},
            }
        )
        _RUNTIME["state"] = "degraded"
        _RUNTIME["detail"] = "waiting_on gandalf"
        ctx.bus.update_health("degraded", _RUNTIME["detail"])
        return

    scorecards = ctx.bus.read(bot="gandalf", record_type="sop_scorecard", since_seq=_RUNTIME["last_seq"], limit=200)
    if not scorecards:
        _RUNTIME["state"] = "ok"
        _RUNTIME["detail"] = f"rollups={_RUNTIME['rollups_written']} wb_rows={_RUNTIME['workbook_rows']}"
        ctx.bus.update_health("ok", _RUNTIME["detail"], metrics=health()["metrics"])
        return

    wb_path = cfg.get("workbook_path", "godseye_audit_report.xlsx")
    sops_path = cfg.get("sops_path", "audit_sops.json")
    wb = AuditWorkbook(xlsx_path=wb_path, sops_path=sops_path)

    for sc in scorecards:
        _RUNTIME["last_seq"] = max(_RUNTIME["last_seq"], sc["seq"])
        pl = sc["payload"]
        if pl.get("unverifiable"):
            continue
        cid = pl["customer_id"]
        gid = pl.get("group_id", "GRP-001")
        day_type = pl.get("day_type", "Weekday")
        dur_min = float(pl.get("duration_minutes", 0.0))

        # Write Tab 1 rough summary row + Tab 2 parameter scorecard row
        wb.log_rough_observation(
            f"{sc['store_key']}/{sc['camera_key']}",
            gid,
            cid,
            "Verified_Summary",
            pl.get("scenario_notes", "Gandalf-verified journey"),
            source_tier="Gandalf-Verified",
            timestamp=sc["ts_content"].replace("T", " "),
            day_type=day_type,
        )
        wb.log_parameter_scorecard(cid, gid, day_type, dur_min, pl)
        _RUNTIME["workbook_rows"] += 1
        _RUNTIME["rollups_written"] += 1

        rec = ctx.bus.write(
            {
                "bot": NAME,
                "record_type": "rollup",
                "store_key": sc["store_key"],
                "camera_key": sc["camera_key"],
                "layout": sc.get("layout"),
                "ts_content": sc["ts_content"],
                "frame_hash": sc.get("frame_hash"),
                "crop_path": sc.get("crop_path"),
                "payload": {
                    "store_key": sc["store_key"],
                    "customer_id": cid,
                    "day_type": day_type,
                    "duration_minutes": dur_min,
                    "workbook_path": wb_path,
                },
            }
        )
        if rec:
            _RUNTIME["recent_records"] = (_RUNTIME["recent_records"] + [rec])[-40:]

    _RUNTIME["state"] = "ok"
    _RUNTIME["detail"] = f"rollups={_RUNTIME['rollups_written']} wb_rows={_RUNTIME['workbook_rows']}"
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
