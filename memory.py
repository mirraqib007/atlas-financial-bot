"""
Persistent memory for the assistant.

Everything the bot "remembers" lives here: who the user is, what they care
about, and what's been said so far. This is what makes the assistant feel
like it knows you instead of starting fresh every message.

SQLite is fine for a hackathon MVP — one file, zero setup, good enough for
a handful of test users. Swap for Postgres later if this becomes a real product.
"""

import sqlite3
import json
from datetime import datetime
from contextlib import contextmanager

DB_PATH = "finance_assistant.db"


@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Create tables if they don't exist. Call once at startup."""
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                telegram_id INTEGER PRIMARY KEY,
                name TEXT,
                role TEXT,                  -- investor, analyst, founder, student, etc.
                onboarded INTEGER DEFAULT 0,
                briefing_hour INTEGER,       -- 0-23, local hour they want their briefing
                created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                telegram_id INTEGER,
                role TEXT,                   -- 'user' or 'assistant'
                content TEXT,
                created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS watchlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                telegram_id INTEGER,
                symbol TEXT,
                note TEXT,                   -- why they're tracking it, if stated
                created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                telegram_id INTEGER,
                fact TEXT,                   -- freeform learned preference/interest
                created_at TEXT
            )
        """)


def get_or_create_user(telegram_id: int, name: str = None) -> sqlite3.Row:
    with get_db() as conn:
        user = conn.execute(
            "SELECT * FROM users WHERE telegram_id = ?", (telegram_id,)
        ).fetchone()
        if user:
            return user
        conn.execute(
            "INSERT INTO users (telegram_id, name, onboarded, created_at) VALUES (?, ?, 0, ?)",
            (telegram_id, name, datetime.utcnow().isoformat()),
        )
        return conn.execute(
            "SELECT * FROM users WHERE telegram_id = ?", (telegram_id,)
        ).fetchone()


def update_user(telegram_id: int, **fields):
    """update_user(123, role='analyst', onboarded=1)"""
    if not fields:
        return
    set_clause = ", ".join(f"{k} = ?" for k in fields)
    with get_db() as conn:
        conn.execute(
            f"UPDATE users SET {set_clause} WHERE telegram_id = ?",
            (*fields.values(), telegram_id),
        )


def save_message(telegram_id: int, role: str, content: str):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO messages (telegram_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (telegram_id, role, content, datetime.utcnow().isoformat()),
        )


def get_recent_history(telegram_id: int, limit: int = 20) -> list[dict]:
    """Returns the last `limit` messages in {role, content} form, oldest first —
    ready to drop straight into a Groq/OpenAI-style messages list."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE telegram_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (telegram_id, limit),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def add_to_watchlist(telegram_id: int, symbol: str, note: str = ""):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO watchlist (telegram_id, symbol, note, created_at) VALUES (?, ?, ?, ?)",
            (telegram_id, symbol.upper(), note, datetime.utcnow().isoformat()),
        )


def get_watchlist(telegram_id: int) -> list[str]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT symbol FROM watchlist WHERE telegram_id = ?", (telegram_id,)
        ).fetchall()
    return [r["symbol"] for r in rows]


def save_fact(telegram_id: int, fact: str):
    """Store a learned preference/interest, e.g. 'follows semiconductor sector'."""
    with get_db() as conn:
        conn.execute(
            "INSERT INTO facts (telegram_id, fact, created_at) VALUES (?, ?, ?)",
            (telegram_id, fact, datetime.utcnow().isoformat()),
        )


def get_facts(telegram_id: int) -> list[str]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT fact FROM facts WHERE telegram_id = ?", (telegram_id,)
        ).fetchall()
    return [r["fact"] for r in rows]


def get_all_onboarded_users() -> list[int]:
    """Used by the scheduler to know who to send briefings to."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT telegram_id FROM users WHERE onboarded = 1"
        ).fetchall()
    return [r["telegram_id"] for r in rows]
