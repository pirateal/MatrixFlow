#!/usr/bin/env python3
"""Create a consistent, integrity-checked SQLite backup of Matrix BBS state."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def backup(source: str, destination: str) -> dict:
    src = Path(source).expanduser().resolve()
    dst = Path(destination).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"source database does not exist: {src}")
    if src == dst:
        raise ValueError("backup destination must differ from source")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(f"refusing to overwrite existing backup: {dst}")

    source_db = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30)
    target_db = sqlite3.connect(str(dst), timeout=30)
    try:
        source_db.backup(target_db)
        check = target_db.execute("PRAGMA integrity_check").fetchone()[0]
        if check != "ok":
            raise RuntimeError(f"backup integrity check failed: {check}")
        tables = target_db.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
        ).fetchone()[0]
        target_db.commit()
    except Exception:
        target_db.close()
        dst.unlink(missing_ok=True)
        raise
    finally:
        source_db.close()
    target_db.close()
    return {"source": str(src), "backup": str(dst), "integrity": "ok",
            "table_count": tables, "bytes": dst.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    print(json.dumps(backup(args.source, args.destination), sort_keys=True))


if __name__ == "__main__":
    main()
