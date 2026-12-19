"""SQLite storage for cache entries and the event log.

Vectors are stored as float32 blobs. Lookups load the live vectors for one
(tenant, model) pair into a numpy matrix, so a tenant can never see another
tenant's entries: isolation is part of the query, not a filter applied later.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY,
    tenant TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt TEXT NOT NULL,
    prompt_key TEXT NOT NULL,
    response TEXT NOT NULL,
    vector BLOB NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    last_hit_at REAL NOT NULL,
    hits INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_entries_scope ON entries(tenant, model, expires_at);
CREATE UNIQUE INDEX IF NOT EXISTS ux_entries_key ON entries(tenant, model, prompt_key);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    tenant TEXT NOT NULL,
    model TEXT NOT NULL,
    outcome TEXT NOT NULL,
    similarity REAL,
    reason TEXT,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0
);
"""


@dataclass
class Entry:
    id: int
    prompt: str
    response: str
    tokens_in: int
    tokens_out: int


class SQLiteStore:
    def __init__(self, path: str = ":memory:") -> None:
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def candidates(self, tenant: str, model: str, now: float) -> tuple[list[Entry], np.ndarray]:
        rows = self.db.execute(
            "SELECT id, prompt, response, tokens_in, tokens_out, vector FROM entries "
            "WHERE tenant=? AND model=? AND expires_at>? ORDER BY id",
            (tenant, model, now),
        ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        entries = [Entry(r[0], r[1], r[2], r[3], r[4]) for r in rows]
        matrix = np.vstack([np.frombuffer(r[5], dtype=np.float32) for r in rows])
        return entries, matrix

    def exact(self, tenant: str, model: str, key: str, now: float) -> Entry | None:
        r = self.db.execute(
            "SELECT id, prompt, response, tokens_in, tokens_out FROM entries "
            "WHERE tenant=? AND model=? AND prompt_key=? AND expires_at>?",
            (tenant, model, key, now),
        ).fetchone()
        return Entry(*r) if r else None

    def put(self, tenant, model, prompt, key, response, vector, now, ttl, tokens_in, tokens_out) -> None:
        self.db.execute(
            "INSERT INTO entries(tenant, model, prompt, prompt_key, response, vector, created_at, "
            "expires_at, last_hit_at, tokens_in, tokens_out) VALUES (?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(tenant, model, prompt_key) DO UPDATE SET response=excluded.response, "
            "vector=excluded.vector, created_at=excluded.created_at, expires_at=excluded.expires_at, "
            "tokens_in=excluded.tokens_in, tokens_out=excluded.tokens_out",
            (tenant, model, prompt, key, response, np.asarray(vector, dtype=np.float32).tobytes(),
             now, now + ttl, now, tokens_in, tokens_out),
        )
        self.db.commit()

    def touch(self, entry_id: int, now: float) -> None:
        self.db.execute("UPDATE entries SET hits=hits+1, last_hit_at=? WHERE id=?", (now, entry_id))
        self.db.commit()

    def count(self, tenant: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM entries WHERE tenant=?", (tenant,)).fetchone()[0]

    def evict(self, tenant: str, keep: int, now: float) -> int:
        """Drop expired rows, then least-recently-used rows above the per-tenant limit."""
        cur = self.db.execute("DELETE FROM entries WHERE tenant=? AND expires_at<=?", (tenant, now))
        removed = cur.rowcount
        extra = self.count(tenant) - keep
        if extra > 0:
            cur = self.db.execute(
                "DELETE FROM entries WHERE id IN (SELECT id FROM entries WHERE tenant=? "
                "ORDER BY last_hit_at ASC, id ASC LIMIT ?)", (tenant, extra))
            removed += cur.rowcount
        self.db.commit()
        return removed

    def log(self, ts, tenant, model, outcome, similarity=None, reason=None, tokens_in=0, tokens_out=0) -> None:
        self.db.execute(
            "INSERT INTO events(ts, tenant, model, outcome, similarity, reason, tokens_in, tokens_out) "
            "VALUES (?,?,?,?,?,?,?,?)", (ts, tenant, model, outcome, similarity, reason, tokens_in, tokens_out))
        self.db.commit()

    def events(self) -> list[tuple]:
        return self.db.execute(
            "SELECT tenant, model, outcome, similarity, reason, tokens_in, tokens_out FROM events ORDER BY id"
        ).fetchall()
