"""
Godseye 13-Bot + 2-Hardware Rail & Separate Day View (v4, FastAPI + Vanilla HTML/JS).
- 13 bot tiles + Tablet & USB tiles (15 tiles total)
- Visible camera-tile mapping bar (mapped / camera_unmapped / stale_calibration)
- Pressing a bot tile opens ONLY that bot's lane (config, records, crops, errors, replay, single-bot restart)
"""
import argparse
import glob
import importlib
import os
from typing import Any, Callable, Dict, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from godseye.core.bus import EventBus
from godseye.core.config import load_bot_config_raw, save_bot_config_raw

BOT_ROSTER = [
    "bilbo", "legolas", "elrond", "frodo", "sam", "aragorn",
    "gollum", "sauron", "treebeard", "gandalf", "saruman", "gimli", "theoden",
]


class ConfigUpdate(BaseModel):
    config: Dict[str, Any]


def load_roster_modules() -> Dict[str, Any]:
    return {name: importlib.import_module(f"godseye.bots.{name}") for name in BOT_ROSTER}


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Godseye v4 — 15-Tile Rail & Day View</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --txt:#e2e8f0; --muted:#94a3b8; --ok:#22c55e; --deg:#f59e0b; --fail:#ef4444; --acc:#38bdf8; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--txt); }
  header { display:flex; align-items:center; justify-content:space-between; padding:12px 20px; border-bottom:1px solid var(--border); background:#0b1220; }
  .tabs button { background:var(--card); color:var(--txt); border:1px solid var(--border); padding:8px 14px; border-radius:6px; cursor:pointer; margin-left:8px; }
  .tabs button.active { background:var(--acc); color:#0f172a; font-weight:600; }
  main { padding:16px 20px; }
  .rail { display:grid; grid-template-columns:repeat(auto-fill,minmax(168px,1fr)); gap:10px; margin-bottom:14px; }
  .tile { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px 12px; cursor:pointer; }
  .tile.hw { border-style:dashed; cursor:default; }
  .tile:hover:not(.hw), .tile.selected { border-color:var(--acc); }
  .tile-top { display:flex; align-items:center; justify-content:space-between; font-weight:700; text-transform:capitalize; }
  .dot { width:10px; height:10px; border-radius:50%; display:inline-block; }
  .dot.ok { background:var(--ok); } .dot.degraded { background:var(--deg); } .dot.failed { background:var(--fail); }
  .meta { font-size:11px; color:var(--muted); margin-top:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .cam-bar { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }
  .cam-pill { font-size:11px; padding:5px 10px; border-radius:6px; background:var(--card); border:1px solid var(--border); }
  .cam-pill.camera_unmapped { border-color:var(--fail); background:#450a0a; }
  .cam-pill.stale_calibration { border-color:var(--deg); background:#451a03; }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:16px; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  textarea { width:100%; min-height:200px; background:#0b1220; color:#e2e8f0; border:1px solid var(--border); border-radius:6px; padding:8px; font-family:monospace; font-size:12px; }
  .btn { background:var(--acc); color:#0f172a; border:none; padding:7px 14px; border-radius:6px; font-weight:600; cursor:pointer; }
  .btn.warn { background:var(--deg); color:#0f172a; }
  .crops { display:flex; flex-wrap:wrap; gap:8px; max-height:240px; overflow:auto; }
  .crops img { height:100px; border-radius:4px; border:1px solid var(--border); cursor:pointer; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--border); }
  .alert-banner { background:#7f1d1d; border:1px solid var(--fail); padding:10px 14px; border-radius:6px; margin-bottom:12px; }
  .hidden { display:none; }
  .scrubber { background:#0b1220; padding:10px; border-radius:6px; border:1px solid var(--border); margin-top:8px; }
</style>
</head>
<body>
<header>
  <div><strong>GODSEYE v4</strong> <span style="color:var(--muted);font-size:13px;">Tablet 12-Up Camera-Keyed Brain</span></div>
  <div class="tabs">
    <button id="tab-rail" class="active" onclick="showTab('rail')">Bot & Link Rail (Fix)</button>
    <button id="tab-day" onclick="showTab('day')">Day View (Read)</button>
  </div>
</header>
<main>
  <div id="alerts-box"></div>
  <section id="view-rail">
    <div id="rail" class="rail"></div>
    <div id="cam-bar" class="cam-bar"></div>
    <div id="lane" class="panel"><em>Click any bot tile above to inspect its lane.</em></div>
  </section>
  <section id="view-day" class="hidden"></section>
</main>
<script>
let selectedBot = 'bilbo';
let replayItems = [];

function showTab(t) {
  document.getElementById('view-rail').classList.toggle('hidden', t !== 'rail');
  document.getElementById('view-day').classList.toggle('hidden', t !== 'day');
  document.getElementById('tab-rail').classList.toggle('active', t === 'rail');
  document.getElementById('tab-day').classList.toggle('active', t === 'day');
  if (t === 'day') loadDay();
}

async function refreshRail() {
  const res = await fetch('/api/rail');
  const data = await res.json();
  const rail = document.getElementById('rail');
  const hwHtml = (data.hardware_tiles || []).map(h => `
    <div class="tile hw">
      <div class="tile-top"><span>${h.name}</span><span class="dot ${h.state}"></span></div>
      <div class="meta">${h.summary || ''}</div>
      <div class="meta" title="${h.detail}">${h.detail || ''}</div>
    </div>
  `).join('');
  const botHtml = data.tiles.map(t => `
    <div class="tile ${t.name===selectedBot?'selected':''}" onclick="selectBot('${t.name}')">
      <div class="tile-top"><span>${t.name}</span><span class="dot ${t.state}"></span></div>
      <div class="meta">q:${t.queue_depth} | ${t.last_run ? t.last_run.slice(11,19) : 'never'}</div>
      <div class="meta" title="${t.last_error || t.detail}">${t.last_error || t.detail}</div>
    </div>
  `).join('');
  rail.innerHTML = hwHtml + botHtml;

  const cb = document.getElementById('cam-bar');
  cb.innerHTML = (data.camera_tiles || []).map(c => `
    <div class="cam-pill ${c.status}">
      <strong>${c.tile_key}</strong>: ${c.store_key}/${c.camera_key} (${c.status}${c.status==='mapped'?' v'+c.version:''})
    </div>
  `).join('');

  const ab = document.getElementById('alerts-box');
  ab.innerHTML = (data.alerts && data.alerts.length) ? `<div class="alert-banner"><strong>Theoden Alerts:</strong> ${data.alerts.slice(-3).map(a=>`[${a.store_key}/${a.camera_key}] ${a.kind}: ${a.message}`).join(' | ')}</div>` : '';
}

async function selectBot(name) {
  selectedBot = name;
  await refreshRail();
  const res = await fetch(`/api/bots/${name}/lane`);
  const d = await res.json();
  replayItems = d.replay_window || [];
  document.getElementById('lane').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <div>
        <h2 style="margin:0;text-transform:capitalize;">${d.name} <span class="dot ${d.health.state}"></span></h2>
        <div style="color:var(--muted);font-size:13px;">${d.owns}</div>
      </div>
      <button class="btn warn" onclick="restartBot('${d.name}')">Restart ${d.name} Only</button>
    </div>
    <div class="grid2">
      <div>
        <h4>Config (godseye/configs/${d.name}.json)</h4>
        <textarea id="cfg-box">${JSON.stringify(d.config, null, 2)}</textarea>
        <div style="margin-top:8px;"><button class="btn" onclick="saveCfg('${d.name}')">Save Config (Hot Reload)</button></div>
        <h4 style="margin-top:14px;">Errors</h4>
        <pre style="font-size:12px;color:#fca5a5;">${(d.errors||[]).join('\\n') || 'None'}</pre>
      </div>
      <div>
        <h4>Evidence Crops & Window Replay (${replayItems.length})</h4>
        <div class="crops">
          ${(d.evidence_crops||[]).map(c => `<img src="/api/crop?path=${encodeURIComponent(c)}" title="${c}" onclick="window.open(this.src)"/>`).join('') || '<span style="color:var(--muted)">No crops yet</span>'}
        </div>
        <div class="scrubber">
          <input type="range" min="0" max="${Math.max(0, replayItems.length-1)}" value="0" style="width:100%;" oninput="showReplay(this.value)"/>
          <div id="replay-view" style="font-size:12px;margin-top:6px;"></div>
        </div>
        <h4 style="margin-top:14px;">Recent Records</h4>
        <table><thead><tr><th>Seq</th><th>TS</th><th>Store/Cam</th><th>Layout</th><th>Type</th></tr></thead>
        <tbody>${(d.recent_records||[]).slice(-10).reverse().map(r=>`<tr><td>${r.seq||''}</td><td>${r.ts_content}</td><td>${r.store_key}/${r.camera_key}</td><td>${r.layout||''}</td><td>${r.record_type}</td></tr>`).join('')}</tbody></table>
      </div>
    </div>
  `;
  if (replayItems.length) showReplay(0);
}

function showReplay(idx) {
  const it = replayItems[idx];
  if (!it) return;
  const img = it.crop_path ? `<img src="/api/crop?path=${encodeURIComponent(it.crop_path)}" style="max-height:130px;display:block;margin-bottom:6px;"/>` : '';
  document.getElementById('replay-view').innerHTML = `${img}<code>${it.ts_content} | ${it.store_key}/${it.camera_key} | ${it.record_type} | ${JSON.stringify(it.payload)}</code>`;
}

async function saveCfg(name) {
  const parsed = JSON.parse(document.getElementById('cfg-box').value);
  await fetch(`/api/bots/${name}/config`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({config:parsed})});
  selectBot(name);
}

async function restartBot(name) {
  await fetch(`/api/bots/${name}/restart`, {method:'POST'});
  selectBot(name);
}

async function loadDay() {
  const res = await fetch('/api/day');
  const d = await res.json();
  document.getElementById('view-day').innerHTML = `
    <div class="panel">
      <h3>Day Summary — Coverage: ${d.coverage_pct ?? 'N/A'}% | Layouts: ${(d.layouts_used||[]).join(', ') || 'N/A'}</h3>
      <h4>Gaps (${(d.gaps||[]).length})</h4>
      <table><thead><tr><th>Start</th><th>End</th><th>Cameras</th><th>Cause</th></tr></thead>
      <tbody>${(d.gaps||[]).map(g=>`<tr><td>${g.start_ts}</td><td>${g.end_ts||''}</td><td>${(g.cameras||[]).join(', ')}</td><td>${g.cause}</td></tr>`).join('') || '<tr><td colspan="4">No gaps</td></tr>'}</tbody></table>
      <h4 style="margin-top:16px;">Verified Visits (${(d.visits||[]).length})</h4>
      <table><thead><tr><th>Store</th><th>Customer</th><th>Group</th><th>Day</th><th>Mins</th><th>Scenarios</th><th>Unverifiable</th></tr></thead>
      <tbody>${(d.visits||[]).map(v=>`<tr><td>${v.store_key||''}</td><td>${v.customer_id}</td><td>${v.group_id}</td><td>${v.day_type}</td><td>${v.duration_minutes}</td><td>${(v.scenarios_triggered||[]).join(', ')}</td><td>${v.unverifiable}</td></tr>`).join('') || '<tr><td colspan="7">No completed visits yet</td></tr>'}</tbody></table>
      <h4 style="margin-top:16px;">Gandalf Weekly Per-Bot Rejection Rate (Trust Score)</h4>
      <pre>${JSON.stringify(d.rejection_rates || {}, null, 2)}</pre>
    </div>
  `;
}

refreshRail();
selectBot(selectedBot);
setInterval(refreshRail, 3000);
</script>
</body>
</html>"""


def create_app(
    bus: EventBus,
    bot_modules: Optional[Dict[str, Any]] = None,
    restart_cb: Optional[Callable[[str], Dict[str, Any]]] = None,
    crops_root: str = "data/crops",
) -> FastAPI:
    app = FastAPI(title="Godseye v4 Rail")
    mods = bot_modules or load_roster_modules()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return _HTML_PAGE

    @app.get("/api/rail")
    def api_rail():
        health_rows = {h["bot_name"]: h for h in bus.get_health()}
        tiles = []
        for name in BOT_ROSTER:
            mod = mods.get(name)
            mod_h = mod.health() if mod else {"state": "failed", "detail": "Not loaded", "metrics": {}}
            row = health_rows.get(name, {})
            tiles.append(
                {
                    "name": name,
                    "state": row.get("state") or mod_h.get("state", "ok"),
                    "detail": row.get("detail") or mod_h.get("detail", ""),
                    "last_run": row.get("last_run_wall"),
                    "queue_depth": row.get("queue_depth", 0),
                    "last_error": row.get("last_error", ""),
                    "restart_count": row.get("restart_count", 0),
                }
            )

        # Build Tablet & USB hardware tiles from Gimli's telemetry
        gimli_mod = mods.get("gimli")
        gimli_m = (health_rows.get("gimli", {}).get("metrics") or (gimli_mod.health().get("metrics") if gimli_mod else {})) or {}
        t_tel = gimli_m.get("tablet", {})
        usb_ok = bool(t_tel.get("usb_connected", False))
        adb_st = t_tel.get("adb_state", "offline")
        hardware_tiles = [
            {
                "name": "tablet",
                "state": "ok" if usb_ok else "degraded",
                "summary": f"fps:{t_tel.get('mirror_fps', 0)} bat:{t_tel.get('battery_pct', '?')}%",
                "detail": f"temp:{t_tel.get('temp_c', '?')}C pkg:{t_tel.get('foreground_package', '') or 'none'}",
            },
            {
                "name": "usb",
                "state": "ok" if usb_ok else "failed",
                "summary": f"adb:{adb_st}",
                "detail": t_tel.get("last_error") or ("USB mirror ready" if usb_ok else "Cable/ADB disconnected"),
            },
        ]

        elrond_mod = mods.get("elrond")
        cam_tiles = (health_rows.get("elrond", {}).get("metrics") or (elrond_mod.health().get("metrics") if elrond_mod else {})).get("tiles", [])
        alerts = [r["payload"] for r in bus.query(bot="theoden", record_type="human_alert", limit=20, desc=True)]
        return {"tiles": tiles, "hardware_tiles": hardware_tiles, "camera_tiles": cam_tiles, "alerts": list(reversed(alerts))}

    @app.get("/api/bots/{bot_name}/lane")
    def api_bot_lane(bot_name: str):
        if bot_name not in BOT_ROSTER:
            raise HTTPException(status_code=404, detail=f"Unknown bot '{bot_name}'")
        mod = mods.get(bot_name)
        lane_data = mod.lane() if mod else {"name": bot_name, "owns": "", "health": {}, "recent_records": [], "errors": [], "evidence": []}
        db_records = bus.query(bot=bot_name, limit=40, desc=True)
        records = list(reversed(db_records)) if db_records else lane_data.get("recent_records", [])
        crops = [r["crop_path"] for r in records if r.get("crop_path") and os.path.exists(r["crop_path"])]
        replay = [
            {
                "seq": r.get("seq"),
                "ts_content": r.get("ts_content"),
                "store_key": r.get("store_key"),
                "camera_key": r.get("camera_key"),
                "layout": r.get("layout"),
                "record_type": r.get("record_type"),
                "crop_path": r.get("crop_path"),
                "frame_hash": r.get("frame_hash"),
                "payload": r.get("payload"),
            }
            for r in records
        ]
        return {
            "name": bot_name,
            "owns": lane_data.get("owns", ""),
            "health": lane_data.get("health", {}),
            "config": load_bot_config_raw(bot_name),
            "recent_records": records,
            "evidence_crops": crops[-20:],
            "replay_window": replay[-40:],
            "errors": lane_data.get("errors", []),
        }

    @app.post("/api/bots/{bot_name}/config")
    def api_update_config(bot_name: str, body: ConfigUpdate):
        if bot_name not in BOT_ROSTER:
            raise HTTPException(status_code=404, detail=f"Unknown bot '{bot_name}'")
        save_bot_config_raw(bot_name, body.config)
        return {"status": "saved", "bot": bot_name}

    @app.post("/api/bots/{bot_name}/restart")
    def api_restart_bot(bot_name: str):
        if bot_name not in BOT_ROSTER:
            raise HTTPException(status_code=404, detail=f"Unknown bot '{bot_name}'")
        if restart_cb is not None:
            return restart_cb(bot_name)
        bus.update_health(bot_name, state="ok", detail="Restart requested via UI", increment_restart=True)
        return {"status": "restart_queued", "bot": bot_name}

    @app.get("/api/crop")
    def api_crop(path: str = Query(...)):
        abs_root = os.path.abspath(crops_root)
        abs_target = os.path.abspath(path)
        if not abs_target.startswith(abs_root) or not os.path.isfile(abs_target):
            raise HTTPException(status_code=404, detail="Crop not found")
        return FileResponse(abs_target, media_type="image/jpeg")

    @app.get("/api/day")
    def api_day():
        cov_recs = bus.query(bot="bilbo", record_type="coverage", limit=1, desc=True)
        cov = cov_recs[0]["payload"] if cov_recs else {}
        gap_recs = bus.query(bot="bilbo", record_type="gap", limit=200)
        gaps = cov.get("gaps") or [g["payload"] for g in gap_recs if g["payload"].get("phase") == "end"]
        visits = [r["payload"] for r in bus.query(bot="gandalf", record_type="sop_scorecard", limit=500)]
        gandalf_mod = mods.get("gandalf")
        rej_rates = gandalf_mod.health().get("metrics", {}).get("rejection_rate_by_bot", {}) if gandalf_mod else {}
        return {
            "coverage_pct": cov.get("coverage_pct"),
            "layouts_used": cov.get("layouts_used", []),
            "gaps": gaps,
            "visits": visits,
            "rejection_rates": rej_rates,
        }

    return app


def _find_latest_db() -> tuple[str, str]:
    dbs = sorted(glob.glob("data/*_events.db"), key=os.path.getmtime, reverse=True)
    if dbs:
        db = dbs[0]
        return db, db[:-3] + ".jsonl"
    return "data/godseye_events.db", "data/godseye_events.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Godseye v4 15-Tile UI Rail Server")
    parser.add_argument("--db", default=None)
    parser.add_argument("--jsonl", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    db_path, jsonl_path = (args.db, args.jsonl) if (args.db and args.jsonl) else _find_latest_db()
    bus = EventBus(db_path=db_path, jsonl_path=jsonl_path)
    app = create_app(bus)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
