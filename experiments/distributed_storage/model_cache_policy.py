#!/usr/bin/env python3
"""Controller-side policy index for the MatrixFlow distributed model cache.

This catalog stores small scheduling metadata only. Model bytes remain in the
existing worker BlobStores and optional durable object archive.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class CachePolicyError(RuntimeError):
    pass


class ModelCacheIndex:
    """Track cache residency, pins, LRU access, quotas and replica health."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=FULL;
                CREATE TABLE IF NOT EXISTS cache_entries (
                    blob_id TEXT NOT NULL,
                    node TEXT NOT NULL,
                    repository TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL CHECK(size_bytes > 0),
                    sha256 TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    healthy INTEGER NOT NULL DEFAULT 1,
                    last_access REAL NOT NULL,
                    last_verified REAL,
                    PRIMARY KEY(blob_id, node)
                );
                CREATE INDEX IF NOT EXISTS cache_entries_lru
                    ON cache_entries(node, pinned, last_access);
                CREATE TABLE IF NOT EXISTS node_policy (
                    node TEXT PRIMARY KEY,
                    quota_bytes INTEGER,
                    measured_used_bytes INTEGER,
                    latency_ms REAL,
                    healthy INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                );
            """)

    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=30000")
        return db

    @staticmethod
    def _positive_int(value, name):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    def register(self, receipt, nodes=None, now=None):
        """Record a verified cache receipt on its primary and replica nodes."""
        required = ("blob_id", "repository", "revision", "filename",
                    "size_bytes", "sha256")
        if any(key not in receipt for key in required):
            raise ValueError("receipt is missing model identity or verification fields")
        self._positive_int(receipt["size_bytes"], "size_bytes")
        if len(receipt["sha256"]) != 64 or any(
            ch not in "0123456789abcdef" for ch in receipt["sha256"]
        ):
            raise ValueError("receipt sha256 must be lowercase hexadecimal")
        placements = list(nodes) if nodes is not None else [
            receipt.get("primary_node"), *receipt.get("replica_nodes", [])
        ]
        placements = [node for node in placements if node]
        if not placements or len(set(placements)) != len(placements):
            raise ValueError("receipt must identify unique cache nodes")
        stamp = time.time() if now is None else float(now)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            for node in placements:
                db.execute("""
                    INSERT INTO cache_entries
                    (blob_id,node,repository,revision,filename,size_bytes,sha256,
                     pinned,healthy,last_access,last_verified)
                    VALUES(?,?,?,?,?,?,?,0,1,?,?)
                    ON CONFLICT(blob_id,node) DO UPDATE SET
                      repository=excluded.repository, revision=excluded.revision,
                      filename=excluded.filename, size_bytes=excluded.size_bytes,
                      sha256=excluded.sha256, healthy=1,
                      last_access=excluded.last_access,
                      last_verified=excluded.last_verified
                """, (receipt["blob_id"], node, receipt["repository"],
                      receipt["revision"], receipt["filename"], receipt["size_bytes"],
                      receipt["sha256"], stamp, stamp))
            db.commit()
        return self.get(receipt["blob_id"])

    def get(self, blob_id):
        with self._db() as db:
            rows = db.execute(
                "SELECT * FROM cache_entries WHERE blob_id=? ORDER BY node",
                (blob_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def touch(self, blob_id, node, now=None):
        stamp = time.time() if now is None else float(now)
        with self._db() as db:
            cur = db.execute(
                "UPDATE cache_entries SET last_access=? WHERE blob_id=? AND node=? AND healthy=1",
                (stamp, blob_id, node),
            )
        return cur.rowcount == 1

    def pin(self, blob_id, node, pinned=True):
        if type(pinned) is not bool:
            raise ValueError("pinned must be boolean")
        with self._db() as db:
            cur = db.execute(
                "UPDATE cache_entries SET pinned=? WHERE blob_id=? AND node=?",
                (int(pinned), blob_id, node),
            )
        if cur.rowcount != 1:
            raise KeyError((blob_id, node))
        return {"blob_id": blob_id, "node": node, "pinned": pinned}

    def set_node_policy(self, node, quota_bytes=None, measured_used_bytes=None,
                        latency_ms=None, healthy=True, now=None):
        if quota_bytes is not None and (type(quota_bytes) is not int or quota_bytes < 0):
            raise ValueError("quota_bytes must be a non-negative integer")
        if measured_used_bytes is not None and (
            type(measured_used_bytes) is not int or measured_used_bytes < 0
        ):
            raise ValueError("measured_used_bytes must be a non-negative integer")
        if latency_ms is not None and (
            isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float))
            or latency_ms < 0
        ):
            raise ValueError("latency_ms must be non-negative")
        if type(healthy) is not bool:
            raise ValueError("healthy must be boolean")
        stamp = time.time() if now is None else float(now)
        with self._db() as db:
            db.execute("""
                INSERT INTO node_policy
                (node,quota_bytes,measured_used_bytes,latency_ms,healthy,updated_at)
                VALUES(?,?,?,?,?,?)
                ON CONFLICT(node) DO UPDATE SET
                  quota_bytes=excluded.quota_bytes,
                  measured_used_bytes=excluded.measured_used_bytes,
                  latency_ms=excluded.latency_ms,
                  healthy=excluded.healthy, updated_at=excluded.updated_at
            """, (node, quota_bytes, measured_used_bytes, latency_ms,
                  int(healthy), stamp))

    def mark_replica_health(self, blob_id, node, healthy, now=None):
        if type(healthy) is not bool:
            raise ValueError("healthy must be boolean")
        stamp = time.time() if now is None else float(now)
        with self._db() as db:
            cur = db.execute("""
                UPDATE cache_entries SET healthy=?, last_verified=?
                WHERE blob_id=? AND node=?
            """, (int(healthy), stamp, blob_id, node))
        if cur.rowcount != 1:
            raise KeyError((blob_id, node))
        return self.get(blob_id)

    def healthy_nodes(self, blob_id):
        with self._db() as db:
            rows = db.execute("""
                SELECT e.node FROM cache_entries e
                LEFT JOIN node_policy p ON p.node=e.node
                WHERE e.blob_id=? AND e.healthy=1
                  AND COALESCE(p.healthy,1)=1
                ORDER BY e.node
            """, (blob_id,)).fetchall()
        return [row["node"] for row in rows]

    def eviction_plan(self, node, incoming_bytes=0):
        """Return an LRU deletion plan; pinned entries are never candidates.

        measured_used_bytes and quota_bytes must be configured for the node.
        This method plans only; callers must delete through the storage service
        and then reconcile the catalog after successful remote deletion.
        """
        if type(incoming_bytes) is not int or incoming_bytes < 0:
            raise ValueError("incoming_bytes must be a non-negative integer")
        with self._db() as db:
            policy = db.execute(
                "SELECT * FROM node_policy WHERE node=?", (node,)
            ).fetchone()
            entries = db.execute("""
                SELECT * FROM cache_entries
                WHERE node=? AND pinned=0 AND healthy=1
                ORDER BY last_access ASC, blob_id ASC
            """, (node,)).fetchall()
        if policy is None or policy["quota_bytes"] is None or policy["measured_used_bytes"] is None:
            raise CachePolicyError(f"node {node} has no measured quota/usage policy")
        needed = max(0, policy["measured_used_bytes"] + incoming_bytes - policy["quota_bytes"])
        # Never plan to remove the last known healthy copy of a model.
        selected = []
        freed = 0
        for row in entries:
            if freed >= needed:
                break
            if len(self.healthy_nodes(row["blob_id"])) <= 1:
                continue
            selected.append(dict(row))
            freed += row["size_bytes"]
        return {
            "node": node, "quota_bytes": policy["quota_bytes"],
            "measured_used_bytes": policy["measured_used_bytes"],
            "incoming_bytes": incoming_bytes, "required_reclaim_bytes": needed,
            "planned_reclaim_bytes": freed, "fits": freed >= needed,
            "evictions": selected,
        }

    def rank_nodes(self, required_bytes=0, exclude=()):
        """Rank healthy workers by latency, then remaining configured capacity."""
        if type(required_bytes) is not int or required_bytes < 0:
            raise ValueError("required_bytes must be a non-negative integer")
        excluded = set(exclude)
        with self._db() as db:
            rows = db.execute("""
                SELECT * FROM node_policy WHERE healthy=1
                  AND quota_bytes IS NOT NULL AND measured_used_bytes IS NOT NULL
            """).fetchall()
        candidates = []
        for row in rows:
            if row["node"] in excluded:
                continue
            remaining = row["quota_bytes"] - row["measured_used_bytes"]
            if remaining < required_bytes:
                continue
            latency = row["latency_ms"]
            candidates.append({
                "node": row["node"], "remaining_bytes": remaining,
                "latency_ms": latency,
            })
        candidates.sort(key=lambda item: (
            float("inf") if item["latency_ms"] is None else item["latency_ms"],
            -item["remaining_bytes"], item["node"],
        ))
        return candidates

    def refresh_node_capacity(self, client, quota_bytes=None, latency_ms=None):
        """Refresh measured filesystem usage through an authenticated StorageClient."""
        if not callable(getattr(client, "disk_usage", None)):
            raise TypeError("client must provide authenticated disk_usage()")
        usage = client.disk_usage()
        quota = usage["total_bytes"] if quota_bytes is None else quota_bytes
        self.set_node_policy(
            client.node_id, quota_bytes=quota,
            measured_used_bytes=usage["used_bytes"],
            latency_ms=latency_ms, healthy=True,
        )
        return {"node": client.node_id, **usage, "quota_bytes": quota,
                "latency_ms": latency_ms}

    def evict_replica(self, client, blob_id):
        """Delete a worker-local copy only when pinned/replica safety checks pass.

        Remote deletion is confirmed before the controller catalog is changed.
        The worker reclaims only chunks no longer referenced by any other blob.
        """
        node = getattr(client, "node_id", None)
        if not isinstance(node, str) or not node:
            raise TypeError("client must identify its storage node")
        with self._db() as db:
            row = db.execute(
                "SELECT pinned,healthy FROM cache_entries WHERE blob_id=? AND node=?",
                (blob_id, node),
            ).fetchone()
        if row is None:
            raise KeyError((blob_id, node))
        if row["pinned"]:
            raise CachePolicyError("pinned model replicas cannot be evicted")
        if not row["healthy"]:
            raise CachePolicyError("unhealthy replica requires recovery, not ordinary eviction")
        healthy = self.healthy_nodes(blob_id)
        if node not in healthy or len(healthy) <= 1:
            raise CachePolicyError("refusing to evict the last healthy model replica")
        receipt = client.delete_blob(blob_id)
        if not self.forget_replica(blob_id, node):
            raise CachePolicyError("remote blob deleted but catalog residency reconciliation failed")
        return {"blob_id": blob_id, "node": node, "remote_deletion": receipt,
                "remaining_healthy_nodes": self.healthy_nodes(blob_id)}

    def audit_replicas(self, clients, blob_ids=None, now=None):
        """Probe worker liveness and verify every indexed replica against its digest.

        A failed worker ping marks the node unavailable. A failed blob verify
        marks only that replica unhealthy. This method never deletes data.
        """
        if not isinstance(clients, dict):
            raise TypeError("clients must map node IDs to StorageClients")
        stamp = time.time() if now is None else float(now)
        with self._db() as db:
            if blob_ids is None:
                rows = db.execute(
                    "SELECT * FROM cache_entries ORDER BY blob_id,node"
                ).fetchall()
            else:
                ids = list(dict.fromkeys(blob_ids))
                if not ids:
                    rows = []
                else:
                    marks = ",".join("?" for _ in ids)
                    rows = db.execute(
                        f"SELECT * FROM cache_entries WHERE blob_id IN ({marks}) ORDER BY blob_id,node",
                        ids,
                    ).fetchall()
        node_health = {}
        for row in rows:
            node = row["node"]
            if node not in node_health:
                client = clients.get(node)
                try:
                    if client is None or client.node_id != node:
                        raise CachePolicyError("storage client missing or identity mismatch")
                    client.ping()
                    node_health[node] = True
                except Exception:
                    node_health[node] = False
                    with self._db() as db:
                        db.execute(
                            "UPDATE node_policy SET healthy=0,updated_at=? WHERE node=?",
                            (stamp, node),
                        )
            healthy = False
            if node_health[node]:
                try:
                    receipt = clients[node].verify(row["blob_id"])
                    healthy = bool(
                        receipt.get("verified")
                        and receipt.get("sha256") == row["sha256"]
                        and receipt.get("size_bytes") == row["size_bytes"]
                    )
                except Exception:
                    healthy = False
            self.mark_replica_health(row["blob_id"], node, healthy, now=stamp)
        return {
            "checked_replicas": len(rows),
            "healthy_replicas": sum(
                1 for row in rows
                if row["node"] in node_health and node_health[row["node"]]
                and row["healthy"] == 1
            ),
            "unhealthy_nodes": sorted(node for node, ok in node_health.items() if not ok),
            "results": [
                {"blob_id": row["blob_id"], "node": row["node"],
                 "healthy": bool(node_health.get(row["node"], False)
                                 and self._replica_is_healthy(row["blob_id"], row["node"]))}
                for row in rows
            ],
        }

    def _replica_is_healthy(self, blob_id, node):
        with self._db() as db:
            row = db.execute(
                "SELECT healthy FROM cache_entries WHERE blob_id=? AND node=?",
                (blob_id, node),
            ).fetchone()
        return bool(row and row["healthy"])

    def recovery_plan(self, clients, max_repairs=16):
        """Plan missing replicas onto healthy measured-capacity workers.

        Targets must not already contain an indexed copy; corrupted local copies
        are left untouched for manual reconciliation rather than overwritten.
        """
        if type(max_repairs) is not int or max_repairs < 1:
            raise ValueError("max_repairs must be a positive integer")
        with self._db() as db:
            blobs = db.execute(
                "SELECT blob_id,MAX(size_bytes) AS size_bytes FROM cache_entries GROUP BY blob_id ORDER BY blob_id"
            ).fetchall()
        plan = []
        for blob in blobs:
            entries = self.get(blob["blob_id"])
            existing = {entry["node"] for entry in entries}
            sources = [node for node in self.healthy_nodes(blob["blob_id"])
                       if node in clients]
            if not sources:
                continue
            candidates = [
                item for item in self.rank_nodes(required_bytes=blob["size_bytes"],
                                                 exclude=existing)
                if item["node"] in clients
            ]
            if not candidates:
                continue
            plan.append({
                "blob_id": blob["blob_id"], "size_bytes": blob["size_bytes"],
                "source_node": sources[0], "target_node": candidates[0]["node"],
                "source_latency_ms": next(
                    (item["latency_ms"] for item in self.rank_nodes()
                     if item["node"] == sources[0]), None
                ),
                "target_latency_ms": candidates[0]["latency_ms"],
            })
            if len(plan) >= max_repairs:
                break
        return plan

    def run_recovery_cycle(self, clients, max_repairs=16):
        """Execute a bounded batch of planned repairs; each target is verified."""
        outcomes = []
        for item in self.recovery_plan(clients, max_repairs=max_repairs):
            try:
                result = self.recover_replica(
                    clients[item["source_node"]], clients[item["target_node"]],
                    item["blob_id"],
                )
                outcomes.append({"status": "recovered", **result})
            except Exception as exc:
                outcomes.append({
                    "status": "failed", **item,
                    "error": f"{type(exc).__name__}: {str(exc)[:240]}",
                })
        return {"planned": len(outcomes),
                "recovered": sum(x["status"] == "recovered" for x in outcomes),
                "failed": sum(x["status"] == "failed" for x in outcomes),
                "outcomes": outcomes}

    def recover_replica(self, source_client, target_client, blob_id):
        """Rebuild a missing worker copy from a verified healthy replica.

        The existing storage replication path streams bounded chunks directly
        between authenticated workers. Catalog residency is updated only after
        the target independently verifies the complete blob.
        """
        source_node = getattr(source_client, "node_id", None)
        target_node = getattr(target_client, "node_id", None)
        if not source_node or not target_node or source_node == target_node:
            raise ValueError("recovery requires two distinct identified storage clients")
        if source_node not in self.healthy_nodes(blob_id):
            raise CachePolicyError("recovery source is not a known healthy replica")
        with self._db() as db:
            source = db.execute(
                "SELECT * FROM cache_entries WHERE blob_id=? AND node=?",
                (blob_id, source_node),
            ).fetchone()
        if source is None:
            raise KeyError((blob_id, source_node))
        try:
            source_verified = source_client.verify(blob_id)
        except (OSError, RuntimeError, KeyError) as exc:
            self.mark_replica_health(blob_id, source_node, False)
            raise CachePolicyError("recovery source failed verification") from exc
        if (not source_verified.get("verified")
                or source_verified.get("sha256") != source["sha256"]
                or source_verified.get("size_bytes") != source["size_bytes"]):
            self.mark_replica_health(blob_id, source_node, False)
            raise CachePolicyError("recovery source failed digest/size verification")
        from storage_service import replicate_blob
        replicated = replicate_blob(source_client, target_client, blob_id)
        target_verified = target_client.verify(blob_id)
        if (not replicated.get("verified") or not target_verified.get("verified")
                or target_verified.get("sha256") != source["sha256"]
                or target_verified.get("size_bytes") != source["size_bytes"]):
            raise CachePolicyError("replacement replica failed independent verification")
        stamp = time.time()
        with self._db() as db:
            db.execute("""
                INSERT INTO cache_entries
                (blob_id,node,repository,revision,filename,size_bytes,sha256,
                 pinned,healthy,last_access,last_verified)
                VALUES(?,?,?,?,?,?,?,0,1,?,?)
                ON CONFLICT(blob_id,node) DO UPDATE SET
                  repository=excluded.repository, revision=excluded.revision,
                  filename=excluded.filename, size_bytes=excluded.size_bytes,
                  sha256=excluded.sha256, healthy=1,
                  last_access=excluded.last_access, last_verified=excluded.last_verified
            """, (blob_id, target_node, source["repository"], source["revision"],
                  source["filename"], source["size_bytes"], source["sha256"],
                  stamp, stamp))
        return {"blob_id": blob_id, "source_node": source_node,
                "target_node": target_node, "verified": True,
                "sha256": target_verified["sha256"],
                "size_bytes": target_verified["size_bytes"],
                "replication": replicated}

    def forget_replica(self, blob_id, node):
        """Remove catalog residency only after the caller confirms remote deletion."""
        with self._db() as db:
            cur = db.execute(
                "DELETE FROM cache_entries WHERE blob_id=? AND node=?",
                (blob_id, node),
            )
        return cur.rowcount == 1
