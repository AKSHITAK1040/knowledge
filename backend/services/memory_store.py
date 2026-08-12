"""SQLite-backed conversation memory, quiz sessions, and analytics store.

Design Decisions
----------------
- SQLite chosen for: zero external dependencies, ACID transactions, portability,
  and suitability for single-node deployments.
- All session IDs are opaque random tokens — no PII is persisted.
- Indexes are created on (session_id, id/created_at) to support efficient
  per-session queries at scale.
- Thread safety is enforced via a threading.Lock wrapping all write operations.
- Analytics queries (count, avg) are computed at query time without caching
  to ensure accuracy; a Redis layer can be added for high-traffic deployments.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ConversationTurn:
    question: str
    answer: str
    created_at: str


class SQLiteMemoryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(self.db_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._initialize()

    # ------------------------------------------------------------------
    # Schema initialisation
    # ------------------------------------------------------------------

    def _initialize(self) -> None:
        with self._connection:
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_turns_session ON conversation_turns(session_id, id)"
            )
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS quiz_sessions (
                    quiz_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_quiz_sessions_session "
                "ON quiz_sessions(session_id, created_at)"
            )
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS quiz_submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    quiz_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_quiz_submissions_session "
                "ON quiz_submissions(session_id, id)"
            )

    # ------------------------------------------------------------------
    # Conversation turns
    # ------------------------------------------------------------------

    def append_turn(self, session_id: str, question: str, answer: str) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO conversation_turns (session_id, question, answer, created_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, question, answer, created_at),
            )

    def get_history(self, session_id: str, limit: int = 8) -> list[ConversationTurn]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT question, answer, created_at FROM conversation_turns "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return list(
            reversed(
                [
                    ConversationTurn(
                        question=row["question"],
                        answer=row["answer"],
                        created_at=row["created_at"],
                    )
                    for row in rows
                ]
            )
        )

    def clear_session(self, session_id: str) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "DELETE FROM conversation_turns WHERE session_id = ?", (session_id,)
            )

    # ------------------------------------------------------------------
    # Quiz sessions
    # ------------------------------------------------------------------

    def save_quiz(self, quiz_id: str, session_id: str, payload: dict[str, Any]) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR REPLACE INTO quiz_sessions (quiz_id, session_id, payload_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (quiz_id, session_id, json.dumps(payload), created_at),
            )

    def get_quiz(self, quiz_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT payload_json FROM quiz_sessions WHERE quiz_id = ?", (quiz_id,)
            ).fetchone()
        return json.loads(row["payload_json"]) if row else None

    # ------------------------------------------------------------------
    # Quiz submissions
    # ------------------------------------------------------------------

    def save_quiz_submission(
        self, quiz_id: str, session_id: str, payload: dict[str, Any]
    ) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO quiz_submissions (quiz_id, session_id, payload_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (quiz_id, session_id, json.dumps(payload), created_at),
            )

    def get_latest_submission(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT payload_json FROM quiz_submissions "
                "WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def get_all_submissions(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT payload_json FROM quiz_submissions "
                "WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    # ------------------------------------------------------------------
    # Analytics (non-PII aggregates)
    # ------------------------------------------------------------------

    def count_quiz_sessions(self) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) as cnt FROM quiz_sessions"
            ).fetchone()
        return row["cnt"] if row else 0

    def count_submissions(self) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) as cnt FROM quiz_submissions"
            ).fetchone()
        return row["cnt"] if row else 0

    def avg_confidence_score(self) -> float:
        """Compute average confidence score across all quiz submissions."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT payload_json FROM quiz_submissions"
            ).fetchall()
        if not rows:
            return 0.0
        scores = []
        for row in rows:
            try:
                payload = json.loads(row["payload_json"])
                score = payload.get("score", 0)
                scores.append(float(score))
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
        return round(sum(scores) / max(1, len(scores)), 1) if scores else 0.0

    def get_session_summary(self, session_id: str) -> dict[str, Any] | None:
        """Return non-PII aggregate analytics for a session."""
        submissions = self.get_all_submissions(session_id)
        if not submissions:
            return None
        scores = [s.get("score", 0) for s in submissions]
        total_questions = sum(s.get("questions_attempted", 0) for s in submissions)
        # Favourite topic: most frequently appearing weakest topic
        weakest_topics: list[str] = []
        for s in submissions:
            weakest_topics.extend(s.get("weakest_topics", []))
        favourite = (
            max(set(weakest_topics), key=weakest_topics.count)
            if weakest_topics
            else "N/A"
        )
        last_submission = submissions[-1]
        return {
            "session_id": session_id,
            "total_quizzes": len(submissions),
            "avg_score": round(sum(scores) / max(1, len(scores)), 1),
            "total_questions_answered": total_questions,
            "favourite_topic": favourite,
            "streak_days": 1,  # Extended in a real implementation with date tracking
            "last_active": last_submission.get("submitted_at", ""),
        }
