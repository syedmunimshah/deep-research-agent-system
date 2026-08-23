from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone

from deep_research_agent.config import settings


class LongHorizonMemory:
    """Persistent, cross-session memory of past research queries and their
    final reports, so later runs can recall and build on earlier work
    instead of starting from a blank slate every time.
    """

    def __init__(self, db_path: str = settings.memory_db_path):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    plan TEXT NOT NULL,
                    report TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def start_session(self, session_id: str, query: str, plan: list[str]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, query, plan, report, created_at, updated_at)
                VALUES (?, ?, ?, NULL, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    query=excluded.query, plan=excluded.plan, updated_at=excluded.updated_at
                """,
                (session_id, query, json.dumps(plan), now, now),
            )

    def save_report(self, session_id: str, report: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET report = ?, updated_at = ? WHERE session_id = ?",
                (report, now, session_id),
            )

    def find_related(self, query: str, limit: int = 3) -> list[dict]:
        """Naive keyword overlap search over past queries/reports.

        Good enough to surface prior research on the same topic without
        needing a second vector index just for memory.
        """
        keywords = {w.lower() for w in query.split() if len(w) > 3}
        if not keywords:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id, query, report, updated_at FROM sessions "
                "WHERE report IS NOT NULL ORDER BY updated_at DESC"
            ).fetchall()

        scored = []
        for session_id, past_query, report, updated_at in rows:
            overlap = sum(1 for kw in keywords if kw in past_query.lower())
            if overlap:
                scored.append(
                    {
                        "session_id": session_id,
                        "query": past_query,
                        "report": report,
                        "updated_at": updated_at,
                        "score": overlap,
                    }
                )
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:limit]
