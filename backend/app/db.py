"""SQLite storage. Audit tables are APPEND-ONLY: triggers block UPDATE and DELETE,
so decisions and resolutions are stored as new events and history survives edits."""
import json
import sqlite3
import threading
from datetime import datetime, timezone

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
  ticket_id TEXT PRIMARY KEY, subject TEXT, body TEXT, answer TEXT,
  category TEXT, subcategory TEXT, priority TEXT, type TEXT,
  application TEXT, environment TEXT, assignment_group TEXT, status TEXT,
  restricted INTEGER DEFAULT 0, created_at TEXT, resolved_at_manual TEXT,
  split TEXT, is_fix INTEGER DEFAULT 0, source TEXT
);
CREATE TABLE IF NOT EXISTS kb_articles (kb_id TEXT PRIMARY KEY, title TEXT, body TEXT, category TEXT);
CREATE TABLE IF NOT EXISTS users (user_id TEXT PRIMARY KEY, role TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS analyses (
  analysis_id TEXT PRIMARY KEY, ticket_id TEXT, analyst_id TEXT, role TEXT,
  created_at TEXT, recommendation_at TEXT,
  input_json TEXT, classification_json TEXT, similar_json TEXT, evidence_json TEXT,
  recommendation_json TEXT, confidence_json TEXT, model_versions_json TEXT,
  prompt_hash TEXT, llm_provider TEXT
);
CREATE TABLE IF NOT EXISTS audit_events (
  event_id INTEGER PRIMARY KEY AUTOINCREMENT, analysis_id TEXT, ticket_id TEXT,
  event_type TEXT, actor TEXT, at TEXT, payload_json TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT, analysis_id TEXT, item_type TEXT, item_id TEXT,
  verdict TEXT, comment TEXT, reviewer TEXT, created_at TEXT
);
CREATE TRIGGER IF NOT EXISTS analyses_no_update BEFORE UPDATE ON analyses BEGIN SELECT RAISE(ABORT, 'analyses is append-only'); END;
CREATE TRIGGER IF NOT EXISTS analyses_no_delete BEFORE DELETE ON analyses BEGIN SELECT RAISE(ABORT, 'analyses is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON audit_events BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON audit_events BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS feedback_no_update BEFORE UPDATE ON feedback BEGIN SELECT RAISE(ABORT, 'feedback is append-only'); END;
CREATE TRIGGER IF NOT EXISTS feedback_no_delete BEFORE DELETE ON feedback BEGIN SELECT RAISE(ABORT, 'feedback is append-only'); END;
"""

DEMO_USERS = [("analyst01", "L1"), ("analyst02", "L2"), ("admin01", "Admin")]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path=None) -> sqlite3.Connection:
    p = path or config.DB_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p, check_same_thread=False, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    return con


_local = threading.local()


def thread_con() -> sqlite3.Connection:
    """One connection per worker thread (SQLite connections must not be shared across threads at the same time)."""
    con, path = getattr(_local, "con", None), getattr(_local, "path", None)
    if con is None or path != config.DB_PATH:
        con = connect()
        _local.con, _local.path = con, config.DB_PATH
    return con


def init(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)
    con.executemany("INSERT OR IGNORE INTO users(user_id, role) VALUES (?, ?)", DEMO_USERS)
    con.commit()


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def loads(s):
    return json.loads(s) if s else None
