#!/usr/bin/env python3
"""Create one short-lived PostgreSQL login per independent controller runner."""
import argparse
import json
import os
import re
import secrets
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


def create_credential(engine, slot: str, host: str, port: int, database: str, ca_file: str, run_id: str) -> dict:
    if slot not in ("controller-a", "controller-b"):
        raise ValueError("unsupported controller slot")
    if not re.fullmatch(r"[A-Za-z0-9.-]+", host) or not 1 <= int(port) <= 65535:
        raise ValueError("invalid published PostgreSQL endpoint")
    if not re.fullmatch(r"[A-Za-z0-9_]+", database):
        raise ValueError("invalid database name")

    suffix = secrets.token_hex(6)
    username = "mfprobe_" + slot.replace("-", "_") + "_" + suffix
    password = secrets.token_urlsafe(36)
    # Both identifiers are generated/validated above; password alphabet is URL-safe.
    quoted_user = '"' + username + '"'
    password_sql = "'" + password.replace("'", "''") + "'"
    database_sql = '"' + database + '"'
    with engine.begin() as connection:
        connection.exec_driver_sql(
            f"CREATE ROLE {quoted_user} WITH LOGIN PASSWORD {password_sql}"
        )
        connection.exec_driver_sql(f"GRANT CONNECT ON DATABASE {database_sql} TO {quoted_user}")
        connection.exec_driver_sql(f"GRANT USAGE ON SCHEMA public TO {quoted_user}")
        connection.exec_driver_sql(
            f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {quoted_user}"
        )
        connection.exec_driver_sql(
            f"GRANT USAGE, SELECT, UPDATE ON ALL SEQUENCES IN SCHEMA public TO {quoted_user}"
        )

    url = URL.create(
        "postgresql+psycopg",
        username=username,
        password=password,
        host=host,
        port=int(port),
        database=database,
        query={
            "sslmode": "verify-ca",
            "sslrootcert": ca_file,
            "connect_timeout": "10",
            "application_name": "matrixflow-two-runner-failover-" + slot,
        },
    ).render_as_string(hide_password=False)
    return {"version": 1, "run_id": run_id, "slot": slot, "database_url": url}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admin-database-url", required=True)
    parser.add_argument("--public-host", required=True)
    parser.add_argument("--public-port", required=True, type=int)
    parser.add_argument("--database", default="matrixflow_failover_probe")
    parser.add_argument("--ca-file", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    engine = create_engine(args.admin_database_url, pool_pre_ping=True)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for slot in ("controller-a", "controller-b"):
            credential = create_credential(
                engine, slot, args.public_host, args.public_port,
                args.database, args.ca_file, args.run_id,
            )
            target = output_dir / (slot + ".json")
            target.write_text(json.dumps(credential), encoding="utf-8")
            os.chmod(target, 0o600)
            print("MATRIXFLOW_PG_PROBE_CREDENTIAL_READY", slot)
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
