"""Thread-safe SQLite database layer for drowsiness sessions and detection events."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import DB_PATH, MAX_HISTORY_ROWS

EVENT_DROWSINESS_ALERT = "DROWSINESS_ALERT"
EVENT_EYE_REOPENED = "EYE_REOPENED"
EVENT_SESSION_STARTED = "SESSION_STARTED"
EVENT_SESSION_STOPPED = "SESSION_STOPPED"


def _utc_now_iso() -> str:
    """Return current UTC timestamp formatted in ISO-8601."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatabaseManager:
    """Manages SQLite persistence for monitoring sessions and drowsiness alerts."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a short-lived SQLite connection with row factory and foreign keys."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create database tables and indexes if they do not exist."""
        with self._lock, self._connection() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    total_alerts INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active'
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detection_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    ear_value REAL,
                    closure_duration REAL,
                    message TEXT NOT NULL,
                    FOREIGN KEY (session_id)
                        REFERENCES sessions(session_id)
                        ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_detection_events_session_time
                ON detection_events(session_id, id DESC);
                """
            )

    def start_session(self, session_id: str | None = None) -> str:
        """Create a new monitoring session row and return its session_id."""
        sid = session_id or uuid.uuid4().hex[:12]
        now = _utc_now_iso()
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    session_id, started_at, ended_at, total_alerts, status
                ) VALUES (?, ?, NULL, 0, 'active');
                """,
                (sid, now),
            )
            conn.execute(
                """
                INSERT INTO detection_events (
                    session_id, timestamp, event_type, ear_value, closure_duration, message
                ) VALUES (?, ?, ?, NULL, NULL, ?);
                """,
                (sid, now, EVENT_SESSION_STARTED, "Monitoring session started."),
            )
        return sid

    def end_session(
        self, session_id: str, status: str = "stopped"
    ) -> None:
        """Mark an existing session as stopped or reset."""
        now = _utc_now_iso()
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE sessions
                SET ended_at = COALESCE(ended_at, ?), status = ?
                WHERE session_id = ?;
                """,
                (now, status, session_id),
            )
            if cursor.rowcount > 0:
                conn.execute(
                    """
                    INSERT INTO detection_events (
                        session_id, timestamp, event_type, ear_value, closure_duration, message
                    ) VALUES (?, ?, ?, NULL, NULL, ?);
                    """,
                    (
                        session_id,
                        now,
                        EVENT_SESSION_STOPPED,
                        f"Monitoring session ended ({status}).",
                    ),
                )

    def ensure_session(self, session_id: str) -> str:
        """Ensure an active session row exists before logging events for it."""
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT session_id, status FROM sessions WHERE session_id = ?;",
                (session_id,),
            ).fetchone()
            if row is not None:
                if row["status"] != "active":
                    conn.execute(
                        """
                        UPDATE sessions
                        SET status = 'active', ended_at = NULL
                        WHERE session_id = ?;
                        """,
                        (session_id,),
                    )
                return session_id
        return self.start_session(session_id=session_id)

    def log_event(
        self,
        session_id: str,
        event_type: str,
        ear_value: float | None = None,
        closure_duration: float | None = None,
        message: str = "",
    ) -> int:
        """Persist a detection event and update session alert counter if needed."""
        self.ensure_session(session_id)
        now = _utc_now_iso()
        rounded_ear = round(float(ear_value), 4) if ear_value is not None else None
        rounded_dur = (
            round(float(closure_duration), 3) if closure_duration is not None else None
        )

        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO detection_events (
                    session_id, timestamp, event_type, ear_value, closure_duration, message
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (session_id, now, event_type, rounded_ear, rounded_dur, message),
            )
            if event_type == EVENT_DROWSINESS_ALERT:
                conn.execute(
                    """
                    UPDATE sessions
                    SET total_alerts = total_alerts + 1
                    WHERE session_id = ?;
                    """,
                    (session_id,),
                )
            return int(cursor.lastrowid)

    def get_recent_events(
        self,
        limit: int = MAX_HISTORY_ROWS,
        session_id: str | None = None,
        alerts_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch recent detection events ordered newest first."""
        conditions: list[str] = []
        params: list[Any] = []

        if session_id is not None:
            conditions.append("session_id = ?")
            params.append(session_id)
        if alerts_only:
            conditions.append("event_type = ?")
            params.append(EVENT_DROWSINESS_ALERT)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        params.append(max(1, int(limit)))

        query = f"""
            SELECT id, session_id, timestamp, event_type, ear_value, closure_duration, message
            FROM detection_events
            {where_clause}
            ORDER BY id DESC
            LIMIT ?;
        """

        with self._lock, self._connection() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def get_session_stats(self, session_id: str) -> dict[str, Any]:
        """Return summary statistics for a single monitoring session."""
        with self._lock, self._connection() as conn:
            session_row = conn.execute(
                """
                SELECT session_id, started_at, ended_at, total_alerts, status
                FROM sessions
                WHERE session_id = ?;
                """,
                (session_id,),
            ).fetchone()

            if session_row is None:
                return {
                    "session_id": session_id,
                    "started_at": None,
                    "ended_at": None,
                    "total_alerts": 0,
                    "status": "unknown",
                    "event_count": 0,
                    "avg_alert_ear": None,
                    "max_closure_duration": 0.0,
                }

            agg_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS event_count,
                    AVG(CASE WHEN event_type = ? THEN ear_value END) AS avg_alert_ear,
                    MAX(COALESCE(closure_duration, 0.0)) AS max_closure_duration
                FROM detection_events
                WHERE session_id = ?;
                """,
                (EVENT_DROWSINESS_ALERT, session_id),
            ).fetchone()

        stats = dict(session_row)
        stats["event_count"] = int(agg_row["event_count"] or 0)
        stats["avg_alert_ear"] = (
            round(float(agg_row["avg_alert_ear"]), 4)
            if agg_row["avg_alert_ear"] is not None
            else None
        )
        stats["max_closure_duration"] = round(
            float(agg_row["max_closure_duration"] or 0.0), 3
        )
        return stats

    def get_overall_stats(self) -> dict[str, Any]:
        """Return cumulative statistics across all recorded sessions."""
        with self._lock, self._connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_sessions,
                    COALESCE(SUM(total_alerts), 0) AS total_alerts
                FROM sessions;
                """
            ).fetchone()
            ev_row = conn.execute(
                "SELECT COUNT(*) AS total_events FROM detection_events;"
            ).fetchone()
        return {
            "total_sessions": int(row["total_sessions"] or 0),
            "total_alerts": int(row["total_alerts"] or 0),
            "total_events": int(ev_row["total_events"] or 0),
        }

    def clear_all_history(self) -> None:
        """Delete all stored sessions and detection events."""
        with self._lock, self._connection() as conn:
            conn.execute("DELETE FROM detection_events;")
            conn.execute("DELETE FROM sessions;")
