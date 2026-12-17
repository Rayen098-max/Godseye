"""
Single Append-Only Event Log (SQLite WAL + JSONL mirror) & Per-Bot Isolation Tables (v4).
Every record MUST carry `store_key`, `camera_key`, `ts_content`, and either `frame_hash` or `crop_path`.
Records missing evidence or attempting cross-bot writes are rejected at write time.
"""
import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional


class EvidenceError(ValueError):
    """Raised when a record lacks mandatory evidence fields or violates bot ownership."""


class EventBus:
    def __init__(self, db_path: str = "data/godseye_events.db", jsonl_path: str = "data/godseye_events.jsonl"):
        self.db_path = db_path
        self.jsonl_path = jsonl_path
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(self.jsonl_path)), exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS events (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_id TEXT NOT NULL UNIQUE,
                        ts_wall TEXT NOT NULL,
                        ts_content TEXT NOT NULL,
                        ts_osd_raw TEXT,
                        store_key TEXT NOT NULL,
                        camera_key TEXT NOT NULL,
                        camera TEXT NOT NULL,
                        layout TEXT,
                        bot TEXT NOT NULL,
                        record_type TEXT NOT NULL,
                        frame_hash TEXT,
                        crop_path TEXT,
                        geometry_version TEXT,
                        speed_commanded REAL,
                        speed_observed REAL,
                        trust TEXT NOT NULL DEFAULT 'high',
                        dedup_key TEXT,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                # Ensure columns exist when opening pre-v4 DBs
                existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(events)").fetchall()}
                for col, ddl in (
                    ("store_key", "TEXT NOT NULL DEFAULT ''"),
                    ("camera_key", "TEXT NOT NULL DEFAULT ''"),
                    ("layout", "TEXT"),
                ):
                    if col not in existing_cols:
                        conn.execute(f"ALTER TABLE events ADD COLUMN {col} {ddl};")

                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_bot_seq ON events(bot, seq);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_type_ts ON events(record_type, ts_content);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_store_cam ON events(store_key, camera_key, ts_content);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_dedup ON events(dedup_key);")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS bot_health (
                        bot_name TEXT PRIMARY KEY,
                        state TEXT NOT NULL,
                        detail TEXT NOT NULL,
                        metrics_json TEXT NOT NULL,
                        last_run_wall TEXT NOT NULL,
                        queue_depth INTEGER NOT NULL DEFAULT 0,
                        last_error TEXT NOT NULL DEFAULT '',
                        restart_count INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def validate_record(record: Dict[str, Any], caller_bot: Optional[str] = None) -> Dict[str, Any]:
        bot = str(record.get("bot") or "").strip()
        if not bot:
            raise EvidenceError("Record rejected: missing 'bot' field.")
        if caller_bot is not None and bot != caller_bot:
            raise EvidenceError(f"Record rejected: bot '{caller_bot}' cannot write record owned by '{bot}'.")

        record_type = str(record.get("record_type") or "").strip()
        if not record_type:
            raise EvidenceError("Record rejected: missing 'record_type' field.")

        store_key = str(record.get("store_key") or "").strip()
        if not store_key:
            raise EvidenceError(f"Record rejected ({bot}/{record_type}): missing 'store_key' evidence field.")

        camera_key = str(record.get("camera_key") or "").strip()
        if not camera_key:
            raise EvidenceError(f"Record rejected ({bot}/{record_type}): missing 'camera_key' evidence field.")

        ts_content = str(record.get("ts_content") or "").strip()
        if not ts_content:
            raise EvidenceError(f"Record rejected ({bot}/{record_type}): missing 'ts_content' evidence field.")

        frame_hash = str(record.get("frame_hash") or "").strip() or None
        crop_path = str(record.get("crop_path") or "").strip() or None
        if not frame_hash and not crop_path:
            raise EvidenceError(
                f"Record rejected ({bot}/{record_type}): must include either 'frame_hash' or 'crop_path'."
            )

        trust = str(record.get("trust") or "high").strip().lower()
        if trust not in ("high", "low"):
            trust = "high"

        payload = record.get("payload")
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise EvidenceError("Record rejected: 'payload' must be a dict.")

        return {
            "event_id": str(record.get("event_id") or uuid.uuid4().hex),
            "ts_wall": str(record.get("ts_wall") or datetime.now(timezone.utc).isoformat()),
            "ts_content": ts_content,
            "ts_osd_raw": str(record.get("ts_osd_raw") or "") or None,
            "store_key": store_key,
            "camera_key": camera_key,
            "camera": camera_key,
            "layout": str(record.get("layout") or "") or None,
            "bot": bot,
            "record_type": record_type,
            "frame_hash": frame_hash,
            "crop_path": crop_path,
            "geometry_version": str(record.get("geometry_version") or "") or None,
            "speed_commanded": float(record["speed_commanded"]) if record.get("speed_commanded") is not None else None,
            "speed_observed": float(record["speed_observed"]) if record.get("speed_observed") is not None else None,
            "trust": trust,
            "dedup_key": str(record.get("dedup_key") or "") or None,
            "payload": payload,
        }

    def append(self, record: Dict[str, Any], caller_bot: Optional[str] = None, dedup: bool = False) -> Optional[Dict[str, Any]]:
        """Validates evidence fields and appends atomically to SQLite + JSONL mirror."""
        clean = self.validate_record(record, caller_bot=caller_bot)
        payload_json = json.dumps(clean["payload"], ensure_ascii=False, sort_keys=True)

        with self._lock:
            conn = self._connect()
            try:
                if dedup and clean["dedup_key"]:
                    row = conn.execute(
                        "SELECT seq FROM events WHERE dedup_key = ? LIMIT 1",
                        (clean["dedup_key"],),
                    ).fetchone()
                    if row is not None:
                        return None

                conn.execute("BEGIN IMMEDIATE")
                cur = conn.execute(
                    """
                    INSERT INTO events (
                        event_id, ts_wall, ts_content, ts_osd_raw, store_key, camera_key, camera,
                        layout, bot, record_type, frame_hash, crop_path, geometry_version,
                        speed_commanded, speed_observed, trust, dedup_key, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean["event_id"],
                        clean["ts_wall"],
                        clean["ts_content"],
                        clean["ts_osd_raw"],
                        clean["store_key"],
                        clean["camera_key"],
                        clean["camera"],
                        clean["layout"],
                        clean["bot"],
                        clean["record_type"],
                        clean["frame_hash"],
                        clean["crop_path"],
                        clean["geometry_version"],
                        clean["speed_commanded"],
                        clean["speed_observed"],
                        clean["trust"],
                        clean["dedup_key"],
                        payload_json,
                    ),
                )
                seq = int(cur.lastrowid)
                clean["seq"] = seq
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

            with open(self.jsonl_path, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(clean, ensure_ascii=False) + "\n")
                jf.flush()

        return clean

    def query(
        self,
        bot: Optional[str] = None,
        record_type: Optional[str] = None,
        record_types: Optional[Iterable[str]] = None,
        store_key: Optional[str] = None,
        camera_key: Optional[str] = None,
        camera: Optional[str] = None,
        since_seq: int = 0,
        limit: int = 500,
        desc: bool = False,
    ) -> List[Dict[str, Any]]:
        clauses = ["seq > ?"]
        params: List[Any] = [int(since_seq)]
        if bot:
            clauses.append("bot = ?")
            params.append(bot)
        if record_type:
            clauses.append("record_type = ?")
            params.append(record_type)
        if record_types:
            types_list = list(record_types)
            if types_list:
                placeholders = ",".join("?" for _ in types_list)
                clauses.append(f"record_type IN ({placeholders})")
                params.extend(types_list)
        if store_key:
            clauses.append("store_key = ?")
            params.append(store_key)
        cam_filter = camera_key or camera
        if cam_filter:
            clauses.append("camera_key = ?")
            params.append(cam_filter)

        order = "DESC" if desc else "ASC"
        sql = f"SELECT * FROM events WHERE {' AND '.join(clauses)} ORDER BY seq {order} LIMIT ?"
        params.append(int(limit))

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()

        return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "seq": row["seq"],
            "event_id": row["event_id"],
            "ts_wall": row["ts_wall"],
            "ts_content": row["ts_content"],
            "ts_osd_raw": row["ts_osd_raw"],
            "store_key": row["store_key"],
            "camera_key": row["camera_key"],
            "camera": row["camera_key"],
            "layout": row["layout"],
            "bot": row["bot"],
            "record_type": row["record_type"],
            "frame_hash": row["frame_hash"],
            "crop_path": row["crop_path"],
            "geometry_version": row["geometry_version"],
            "speed_commanded": row["speed_commanded"],
            "speed_observed": row["speed_observed"],
            "trust": row["trust"],
            "dedup_key": row["dedup_key"],
            "payload": json.loads(row["payload_json"]),
        }

    def update_health(
        self,
        bot_name: str,
        state: str,
        detail: str,
        metrics: Optional[Dict[str, Any]] = None,
        queue_depth: int = 0,
        last_error: str = "",
        increment_restart: bool = False,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        m_json = json.dumps(metrics or {}, ensure_ascii=False)
        with self._lock:
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT restart_count FROM bot_health WHERE bot_name = ?",
                    (bot_name,),
                ).fetchone()
                restarts = (existing["restart_count"] if existing else 0) + (1 if increment_restart else 0)
                conn.execute(
                    """
                    INSERT INTO bot_health (
                        bot_name, state, detail, metrics_json, last_run_wall, queue_depth, last_error, restart_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(bot_name) DO UPDATE SET
                        state=excluded.state,
                        detail=excluded.detail,
                        metrics_json=excluded.metrics_json,
                        last_run_wall=excluded.last_run_wall,
                        queue_depth=excluded.queue_depth,
                        last_error=excluded.last_error,
                        restart_count=excluded.restart_count
                    """,
                    (bot_name, state, detail, m_json, now, int(queue_depth), last_error, restarts),
                )
                conn.commit()
            finally:
                conn.close()

    def get_health(self, bot_name: Optional[str] = None) -> Any:
        with self._lock:
            conn = self._connect()
            try:
                if bot_name:
                    row = conn.execute("SELECT * FROM bot_health WHERE bot_name = ?", (bot_name,)).fetchone()
                    if not row:
                        return None
                    return {
                        "bot_name": row["bot_name"],
                        "state": row["state"],
                        "detail": row["detail"],
                        "metrics": json.loads(row["metrics_json"]),
                        "last_run_wall": row["last_run_wall"],
                        "queue_depth": row["queue_depth"],
                        "last_error": row["last_error"],
                        "restart_count": row["restart_count"],
                    }
                rows = conn.execute("SELECT * FROM bot_health ORDER BY bot_name").fetchall()
                return [
                    {
                        "bot_name": r["bot_name"],
                        "state": r["state"],
                        "detail": r["detail"],
                        "metrics": json.loads(r["metrics_json"]),
                        "last_run_wall": r["last_run_wall"],
                        "queue_depth": r["queue_depth"],
                        "last_error": r["last_error"],
                        "restart_count": r["restart_count"],
                    }
                    for r in rows
                ]
            finally:
                conn.close()

    def _ensure_bot_state_table(self, conn: sqlite3.Connection, bot_name: str) -> str:
        safe = "".join(c for c in bot_name.lower() if c.isalnum() or c == "_")
        table = f"bot_state_{safe}"
        conn.execute(
            f"CREATE TABLE IF NOT EXISTS {table} (k TEXT PRIMARY KEY, v_json TEXT NOT NULL, updated_wall TEXT NOT NULL)"
        )
        return table

    def set_bot_state(self, bot_name: str, key: str, value: Any) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                table = self._ensure_bot_state_table(conn, bot_name)
                conn.execute(
                    f"""
                    INSERT INTO {table} (k, v_json, updated_wall) VALUES (?, ?, ?)
                    ON CONFLICT(k) DO UPDATE SET v_json=excluded.v_json, updated_wall=excluded.updated_wall
                    """,
                    (key, json.dumps(value, ensure_ascii=False), now),
                )
                conn.commit()
            finally:
                conn.close()

    def get_bot_state(self, bot_name: str, key: str, default: Any = None) -> Any:
        with self._lock:
            conn = self._connect()
            try:
                table = self._ensure_bot_state_table(conn, bot_name)
                row = conn.execute(f"SELECT v_json FROM {table} WHERE k = ?", (key,)).fetchone()
                if not row:
                    return default
                return json.loads(row["v_json"])
            finally:
                conn.close()


class BotBusView:
    """Scoped bus handle passed to a single bot: enforces bot == self.bot_name on all writes."""

    def __init__(self, bus: EventBus, bot_name: str):
        self._bus = bus
        self._bot_name = bot_name

    def write(self, record: Dict[str, Any], dedup: bool = False) -> Optional[Dict[str, Any]]:
        payload = dict(record)
        if "bot" not in payload:
            payload["bot"] = self._bot_name
        return self._bus.append(payload, caller_bot=self._bot_name, dedup=dedup)

    def read(self, **kwargs) -> List[Dict[str, Any]]:
        return self._bus.query(**kwargs)

    def update_health(
        self,
        state: str,
        detail: str,
        metrics: Optional[Dict[str, Any]] = None,
        queue_depth: int = 0,
        last_error: str = "",
    ) -> None:
        self._bus.update_health(
            self._bot_name,
            state=state,
            detail=detail,
            metrics=metrics,
            queue_depth=queue_depth,
            last_error=last_error,
        )

    def get_bot_health(self, target_bot: str) -> Optional[Dict[str, Any]]:
        return self._bus.get_health(target_bot)

    def set_state(self, key: str, value: Any) -> None:
        self._bus.set_bot_state(self._bot_name, key, value)

    def get_state(self, key: str, default: Any = None) -> Any:
        return self._bus.get_bot_state(self._bot_name, key, default=default)
