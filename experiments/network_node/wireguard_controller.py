#!/usr/bin/env python3
"""MatrixFlow durable control-plane registry and WireGuard peer config compiler.

This module deliberately does not implement cryptography or expose a network
listener. WireGuard owns the encrypted packet data plane; MatrixFlow owns node
identity metadata, overlay allocation, roles, and route policy.
"""
from __future__ import annotations

import argparse
import base64
import ipaddress
import json
import sqlite3
import time
from pathlib import Path
from typing import Iterable

NETWORK = ipaddress.ip_network("10.240.0.0/24")
ROUTER_IP = ipaddress.ip_address("10.240.0.1")


class RegistryError(ValueError):
    pass


def validate_public_key(value: str) -> str:
    try:
        raw = base64.b64decode(value, validate=True)
    except Exception as exc:
        raise RegistryError("WireGuard public key must be valid base64") from exc
    if len(raw) != 32:
        raise RegistryError("WireGuard public key must decode to exactly 32 bytes")
    return value


class FabricRegistry:
    """SQLite-backed, transaction-safe registry with generation fencing."""

    def __init__(self, database: str | Path):
        self.database = str(database)
        with self._connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS fabric_meta (
                    key TEXT PRIMARY KEY,
                    value INTEGER NOT NULL
                );
                INSERT OR IGNORE INTO fabric_meta(key, value) VALUES ('generation', 0);
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL CHECK(role IN ('primary','standby')),
                    public_key TEXT NOT NULL UNIQUE,
                    overlay_ip TEXT NOT NULL UNIQUE,
                    active INTEGER NOT NULL DEFAULT 1,
                    generation INTEGER NOT NULL,
                    last_seen REAL NOT NULL
                );
            """)

    def _connect(self):
        db = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=30000")
        return db

    @staticmethod
    def _validate_node_id(node_id: str) -> None:
        if not node_id or len(node_id) > 64 or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in node_id):
            raise RegistryError("node_id must be 1-64 characters: letters, digits, '-' or '_'")

    def register(self, node_id: str, role: str, public_key: str) -> dict:
        self._validate_node_id(node_id)
        if role not in ("primary", "standby"):
            raise RegistryError("role must be 'primary' or 'standby'; router is not a worker")
        validate_public_key(public_key)
        now = time.time()
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
            collision = db.execute("SELECT node_id FROM nodes WHERE public_key=? AND node_id<>?", (public_key, node_id)).fetchone()
            if collision:
                raise RegistryError("public key is already registered to another node")
            if existing:
                overlay_ip = existing["overlay_ip"]
                changed = existing["public_key"] != public_key or existing["role"] != role or not existing["active"]
            else:
                used = {row[0] for row in db.execute("SELECT overlay_ip FROM nodes")}
                overlay_ip = next((str(ip) for ip in NETWORK.hosts() if ip != ROUTER_IP and str(ip) not in used), None)
                if overlay_ip is None:
                    raise RegistryError("overlay address pool exhausted")
                changed = True
            generation = db.execute("SELECT value FROM fabric_meta WHERE key='generation'").fetchone()[0]
            if changed:
                generation += 1
                db.execute("UPDATE fabric_meta SET value=? WHERE key='generation'", (generation,))
            db.execute("""
                INSERT INTO nodes(node_id,role,public_key,overlay_ip,active,generation,last_seen)
                VALUES(?,?,?,?,1,?,?)
                ON CONFLICT(node_id) DO UPDATE SET role=excluded.role,
                    public_key=excluded.public_key,active=1,
                    generation=excluded.generation,last_seen=excluded.last_seen
            """, (node_id, role, public_key, overlay_ip, generation, now))
            db.commit()
            return {"node_id": node_id, "role": role, "overlay_ip": overlay_ip,
                    "generation": generation, "active": True}
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def heartbeat(self, node_id: str, generation: int) -> bool:
        with self._connect() as db:
            cur = db.execute(
                "UPDATE nodes SET last_seen=? WHERE node_id=? AND generation=? AND active=1",
                (time.time(), node_id, generation))
            return cur.rowcount == 1

    def deactivate(self, node_id: str, generation: int) -> bool:
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            cur = db.execute(
                "UPDATE nodes SET active=0 WHERE node_id=? AND generation=? AND active=1",
                (node_id, generation))
            if cur.rowcount:
                db.execute("UPDATE fabric_meta SET value=value+1 WHERE key='generation'")
            db.commit()
            return cur.rowcount == 1
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def snapshot(self) -> dict:
        with self._connect() as db:
            generation = db.execute("SELECT value FROM fabric_meta WHERE key='generation'").fetchone()[0]
            rows = db.execute("SELECT node_id,role,public_key,overlay_ip,active,generation,last_seen FROM nodes ORDER BY node_id").fetchall()
        return {"generation": generation, "router_ip": str(ROUTER_IP),
                "network": str(NETWORK), "nodes": [dict(row) for row in rows]}

    def render_router_peers(self, include_standby: bool = True) -> str:
        snap = self.snapshot()
        peers = []
        for node in snap["nodes"]:
            if not node["active"] or (not include_standby and node["role"] == "standby"):
                continue
            peers.extend(("[Peer]", f"# node={node['node_id']} role={node['role']} generation={node['generation']}",
                          f"PublicKey = {node['public_key']}", f"AllowedIPs = {node['overlay_ip']}/32", ""))
        return "\n".join(peers).rstrip() + ("\n" if peers else "")

    def render_worker_config(self, node_id: str, generation: int,
                             router_public_key: str, endpoint: str) -> str:
        validate_public_key(router_public_key)
        if not endpoint or any(c.isspace() for c in endpoint):
            raise RegistryError("endpoint must be host:port without whitespace")
        with self._connect() as db:
            node = db.execute("SELECT * FROM nodes WHERE node_id=? AND generation=? AND active=1",
                              (node_id, generation)).fetchone()
        if not node:
            raise RegistryError("stale generation or inactive/unregistered node")
        return "\n".join(("[Interface]", f"Address = {node['overlay_ip']}/32", "",
                          "[Peer]", f"PublicKey = {router_public_key}", f"Endpoint = {endpoint}",
                          f"AllowedIPs = {NETWORK}", "PersistentKeepalive = 25", ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="matrixflow-fabric.sqlite3")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("snapshot")
    reg = sub.add_parser("register")
    reg.add_argument("--node-id", required=True)
    reg.add_argument("--role", choices=("primary", "standby"), required=True)
    reg.add_argument("--public-key", required=True)
    peers = sub.add_parser("render-router-peers")
    peers.add_argument("--primary-only", action="store_true")
    worker = sub.add_parser("render-worker")
    worker.add_argument("--node-id", required=True)
    worker.add_argument("--generation", type=int, required=True)
    worker.add_argument("--router-public-key", required=True)
    worker.add_argument("--endpoint", required=True)
    args = parser.parse_args()
    registry = FabricRegistry(args.db)
    if args.command == "snapshot":
        print(json.dumps(registry.snapshot(), indent=2))
    elif args.command == "register":
        print(json.dumps(registry.register(args.node_id, args.role, args.public_key), indent=2))
    elif args.command == "render-router-peers":
        print(registry.render_router_peers(not args.primary_only), end="")
    elif args.command == "render-worker":
        print(registry.render_worker_config(args.node_id, args.generation,
                                            args.router_public_key, args.endpoint), end="")


if __name__ == "__main__":
    main()
