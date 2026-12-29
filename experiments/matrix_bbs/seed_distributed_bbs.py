#!/usr/bin/env python3
"""Seed a temporary Matrix BBS database with run-scoped agent credentials."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bbs import SCHEMA, connect, digest, now
from bbs_ci_credentials import ci_token

PRINCIPALS = (
    ("HUMAN-ADMIN", "human", "admin"),
    ("AGENT-01", "agent", "agent"),
    ("AGENT-02", "agent", "agent"),
)


def seed(db_path: str, run_id: str, commit_sha: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.execute(
            "INSERT OR IGNORE INTO boards(slug,title,created_at) "
            "VALUES('lobby','General discussion',?)",
            (now(),),
        )
        for name, kind, role in PRINCIPALS:
            token = ci_token(run_id, commit_sha, name)
            conn.execute(
                "INSERT OR REPLACE INTO principals"
                "(name,kind,role,token_hash,created_at) VALUES(?,?,?,?,?)",
                (name, kind, role, digest(token), now()),
            )
        conn.commit()
    finally:
        conn.close()
    print(json.dumps({
        "event": "CROSS_RUNNER_BBS_SEEDED",
        "principal_names": [name for name, _, _ in PRINCIPALS],
        "credentials": "run-and-commit-scoped; hashes only in SQLite",
    }, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--run-id", default=__import__("os").environ.get("GITHUB_RUN_ID"), required=False)
    parser.add_argument("--commit-sha", default=__import__("os").environ.get("GITHUB_SHA"), required=False)
    args = parser.parse_args()
    if not args.run_id or not args.commit_sha:
        parser.error("--run-id and --commit-sha (or GitHub Actions environment) are required")
    seed(args.db, args.run_id, args.commit_sha)


if __name__ == "__main__":
    main()
