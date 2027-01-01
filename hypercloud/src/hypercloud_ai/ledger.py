"""Small durable research ledger with explicit provenance fields."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS research_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    source_uri TEXT,
    source_revision TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_research_kind ON research_items(kind);
CREATE INDEX IF NOT EXISTS idx_research_created ON research_items(created_at);
"""


class ResearchLedger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        return db

    def add(
        self,
        kind: str,
        title: str,
        body: str,
        *,
        source_uri: str | None = None,
        source_revision: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        if not kind.strip() or not title.strip():
            raise ValueError("kind and title must be non-empty")
        with self._connect() as db:
            cur = db.execute(
                """INSERT INTO research_items
                   (kind,title,body,source_uri,source_revision,metadata_json,created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (kind, title, body, source_uri, source_revision,
                 json.dumps(metadata or {}, sort_keys=True), time.time()),
            )
            return int(cur.lastrowid)

    def search(self, text: str, limit: int = 20) -> list[dict[str, Any]]:
        if limit < 1 or limit > 500:
            raise ValueError("limit must be between 1 and 500")
        pattern = f"%{text}%"
        with self._connect() as db:
            rows = db.execute(
                """SELECT * FROM research_items
                   WHERE title LIKE ? OR body LIKE ? OR kind LIKE ?
                   ORDER BY created_at DESC LIMIT ?""",
                (pattern, pattern, pattern, limit),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            result.append(item)
        return result
