"""
Persistent session store using SQLite via aiosqlite.

Replaces the in-memory _SESSIONS dict in features.py.
Sessions survive server restarts and support multi-statement history.

Schema:
  sessions(session_id TEXT PK, created_at TEXT, updated_at TEXT)
  transactions(id INTEGER PK, session_id TEXT FK, txn_json TEXT)

API:
  await init_db()                          — call once at startup
  await save_transactions(sid, txns)       — upsert list of dicts
  await load_transactions(sid)             — returns list of dicts
  await clear_session(sid)                 — delete all rows for session
  await list_sessions()                    — returns session metadata
"""

from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from pathlib import Path


_DB_PATH = Path(os.environ.get("SESSION_DB_PATH", Path(__file__).parent.parent / "sessions.db"))


async def _get_db():
    try:
        import aiosqlite
        return await aiosqlite.connect(_DB_PATH)
    except ImportError:
        raise RuntimeError("aiosqlite not installed. Run: pip install aiosqlite")


async def init_db() -> None:
    """Create tables if they don't exist. Call once at application startup."""
    async with await _get_db() as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id  TEXT PRIMARY KEY,
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                txn_json    TEXT NOT NULL
            )
        """)
        await db.execute("CREATE INDEX IF NOT EXISTS idx_txn_session ON transactions(session_id)")
        await db.commit()


async def save_transactions(session_id: str, txns: list[dict]) -> None:
    """Replace all transactions for a session with the new list."""
    now = datetime.now(timezone.utc).isoformat()
    async with await _get_db() as db:
        await db.execute(
            "INSERT OR IGNORE INTO sessions (session_id, created_at, updated_at) VALUES (?, ?, ?)",
            (session_id, now, now),
        )
        await db.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
            (now, session_id),
        )
        await db.execute("DELETE FROM transactions WHERE session_id = ?", (session_id,))
        await db.executemany(
            "INSERT INTO transactions (session_id, txn_json) VALUES (?, ?)",
            [(session_id, json.dumps(t)) for t in txns],
        )
        await db.commit()


async def load_transactions(session_id: str) -> list[dict]:
    """Return all transactions for a session, or empty list if not found."""
    async with await _get_db() as db:
        async with db.execute(
            "SELECT txn_json FROM transactions WHERE session_id = ? ORDER BY id",
            (session_id,),
        ) as cursor:
            rows = await cursor.fetchall()
    return [json.loads(r[0]) for r in rows]


async def append_transactions(session_id: str, txns: list[dict]) -> int:
    """Append transactions to an existing session. Returns new total count."""
    now = datetime.now(timezone.utc).isoformat()
    async with await _get_db() as db:
        await db.execute(
            "INSERT OR IGNORE INTO sessions (session_id, created_at, updated_at) VALUES (?, ?, ?)",
            (session_id, now, now),
        )
        await db.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
            (now, session_id),
        )
        await db.executemany(
            "INSERT INTO transactions (session_id, txn_json) VALUES (?, ?)",
            [(session_id, json.dumps(t)) for t in txns],
        )
        await db.commit()
        async with db.execute(
            "SELECT COUNT(*) FROM transactions WHERE session_id = ?", (session_id,)
        ) as cur:
            row = await cur.fetchone()
    return row[0] if row else 0


async def clear_session(session_id: str) -> None:
    async with await _get_db() as db:
        await db.execute("DELETE FROM transactions WHERE session_id = ?", (session_id,))
        await db.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        await db.commit()


async def list_sessions() -> list[dict]:
    async with await _get_db() as db:
        async with db.execute("""
            SELECT s.session_id, s.created_at, s.updated_at, COUNT(t.id) as txn_count
            FROM sessions s
            LEFT JOIN transactions t ON t.session_id = s.session_id
            GROUP BY s.session_id
            ORDER BY s.updated_at DESC
        """) as cur:
            rows = await cur.fetchall()
    return [
        {"session_id": r[0], "created_at": r[1], "updated_at": r[2], "txn_count": r[3]}
        for r in rows
    ]
