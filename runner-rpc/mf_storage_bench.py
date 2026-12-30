#!/usr/bin/env python3
"""Benchmark MatrixFlow distributed span, two-way mirror, and node failover.

The four storage endpoints are reached through authenticated Chisel reverse
forwards. A node failure is modelled as an unreachable client route to that
node; the worker process itself remains isolated on its own GitHub runner.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import statistics
import time
import urllib.error
import urllib.request
import uuid


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def request(base: str, token: str, method: str, key: str,
            payload: bytes | None = None, timeout: float = 90.0) -> bytes:
    headers = {"Authorization": "Bearer " + token}
    if payload is not None:
        headers["Content-Type"] = "application/octet-stream"
        headers["X-Content-SHA256"] = digest(payload)
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/shards/" + key,
        data=payload, headers=headers, method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = response.read()
        remote_hash = response.headers.get("X-Content-SHA256")
        if method == "GET" and remote_hash and digest(body) != remote_hash:
            raise ValueError("remote X-Content-SHA256 header mismatch")
    return body


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
    return ordered[index]


def make_input(path: pathlib.Path, total_bytes: int, chunk_size: int) -> list[dict]:
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[dict] = []
    offset = 0
    with path.open("wb") as stream:
        index = 0
        while offset < total_bytes:
            size = min(chunk_size, total_bytes - offset)
            payload = os.urandom(size)
            stream.write(payload)
            chunks.append({
                "index": index,
                "offset": offset,
                "bytes": size,
                "sha256": digest(payload),
            })
            offset += size
            index += 1
        stream.flush()
        os.fsync(stream.fileno())
    return chunks


def parallel_upload(source: pathlib.Path, chunks: list[dict], operations: list[tuple[int, int]],
                    nodes: list[str], tokens: list[str], namespace: str,
                    workers: int) -> dict:
    fd = os.open(source, os.O_RDONLY)

    def do_one(operation: tuple[int, int]):
        chunk_index, node = operation
        chunk = chunks[chunk_index]
        payload = os.pread(fd, chunk["bytes"], chunk["offset"])
        if len(payload) != chunk["bytes"] or digest(payload) != chunk["sha256"]:
            raise ValueError(f"source chunk {chunk_index} failed local checksum")
        key = f"{namespace}/chunk-{chunk_index:08d}.bin"
        started = time.perf_counter()
        request(nodes[node], tokens[node], "PUT", key, payload)
        return {"node": node, "chunk": chunk_index, "bytes": len(payload),
                "seconds": time.perf_counter() - started}

    started = time.perf_counter()
    results, errors = [], []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(do_one, op): op for op in operations}
            for future in concurrent.futures.as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as exc:
                    errors.append({"operation": futures[future], "error": repr(exc)})
    finally:
        os.close(fd)
    elapsed = max(time.perf_counter() - started, 1e-9)
    physical_bytes = sum(x["bytes"] for x in results)
    logical_bytes = source.stat().st_size
    latencies = [x["seconds"] for x in results]
    return {
        "status": "PASS" if not errors else "FAIL",
        "logical_bytes": logical_bytes,
        "physical_bytes": physical_bytes,
        "completed_operations": len(results),
        "failed_operations": len(errors),
        "elapsed_seconds": elapsed,
        "logical_write_mib_s": round(logical_bytes / elapsed / 1024**2, 3),
        "physical_write_mib_s": round(physical_bytes / elapsed / 1024**2, 3),
        "operation_latency_ms_p50": round((percentile(latencies, .50) or 0) * 1000, 3),
        "operation_latency_ms_p95": round((percentile(latencies, .95) or 0) * 1000, 3),
        "errors_sample": errors[:5],
    }


def parallel_download(destination: pathlib.Path, chunks: list[dict],
                      replicas: list[list[int]], nodes: list[str], tokens: list[str],
                      namespace: str, workers: int) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(destination, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600)
    source_size = sum(x["bytes"] for x in chunks)
    os.ftruncate(fd, source_size)

    def do_one(chunk_index: int):
        chunk = chunks[chunk_index]
        key = f"{namespace}/chunk-{chunk_index:08d}.bin"
        failures = []
        for attempt, node in enumerate(replicas[chunk_index]):
            started = time.perf_counter()
            try:
                payload = request(nodes[node], tokens[node], "GET", key)
                if len(payload) != chunk["bytes"] or digest(payload) != chunk["sha256"]:
                    raise ValueError(f"chunk {chunk_index} checksum or length mismatch")
                return {
                    "chunk": chunk_index, "payload": payload,
                    "seconds": time.perf_counter() - started,
                    "fallbacks": attempt, "node": node,
                }
            except Exception as exc:
                failures.append(f"node={node}: {exc!r}")
        raise RuntimeError("; ".join(failures))

    started = time.perf_counter()
    results, errors = [], []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(do_one, i): i for i in range(len(chunks))}
            for future in concurrent.futures.as_completed(futures):
                try:
                    item = future.result()
                    os.pwrite(fd, item.pop("payload"), chunks[item["chunk"]]["offset"])
                    results.append(item)
                except Exception as exc:
                    errors.append({"chunk": futures[future], "error": repr(exc)})
    finally:
        os.close(fd)
    elapsed = max(time.perf_counter() - started, 1e-9)
    read_bytes = sum(chunks[x["chunk"]]["bytes"] for x in results)
    latencies = [x["seconds"] for x in results]
    complete = len(results) == len(chunks) and not errors
    actual_hash = digest_file(destination) if complete else None
    return {
        "status": "PASS" if complete else "INCOMPLETE",
        "logical_bytes_read": read_bytes,
        "expected_logical_bytes": source_size,
        "completed_chunks": len(results),
        "failed_chunks": len(errors),
        "fallback_reads": sum(x["fallbacks"] for x in results),
        "elapsed_seconds": elapsed,
        "logical_read_mib_s": round(read_bytes / elapsed / 1024**2, 3),
        "operation_latency_ms_p50": round((percentile(latencies, .50) or 0) * 1000, 3),
        "operation_latency_ms_p95": round((percentile(latencies, .95) or 0) * 1000, 3),
        "sha256": actual_hash,
        "errors_sample": errors[:5],
    }


def mirror_replicas(chunks: list[dict]) -> list[list[int]]:
    return [[item["index"] % 4, (item["index"] + 1) % 4] for item in chunks]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", nargs=4, required=True,
                        help="four HTTP base URLs in worker order 0..3")
    parser.add_argument("--token-files", nargs=4, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir", default="storage-bench-work")
    parser.add_argument("--size-mib", type=int, default=256)
    parser.add_argument("--chunk-mib", type=int, default=1)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--inventory-files", nargs="*", default=[])
    args = parser.parse_args()

    if not 16 <= args.size_mib <= 1024:
        raise SystemExit("--size-mib must be in 16..1024")
    if not 1 <= args.chunk_mib <= 8 or not 1 <= args.workers <= 64:
        raise SystemExit("chunk-mib must be 1..8 and workers 1..64")
    tokens = [pathlib.Path(p).read_text().strip() for p in args.token_files]
    if any(len(t) < 32 for t in tokens):
        raise SystemExit("each storage node token must contain at least 32 characters")
    nodes = list(args.nodes)
    work = pathlib.Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    source = work / "source.bin"
    total_bytes = args.size_mib * 1024 * 1024
    chunk_size = args.chunk_mib * 1024 * 1024
    chunks = make_input(source, total_bytes, chunk_size)
    object_tag = uuid.uuid4().hex
    span_ns = f"matrixflow/bench/{object_tag}/span"
    mirror_ns = f"matrixflow/bench/{object_tag}/mirror"
    degraded_ns = f"matrixflow/bench/{object_tag}/degraded-mirror"

    print(f"MF_STORAGE_BENCH_INPUT bytes={total_bytes} chunks={len(chunks)} workers={args.workers}")
    for i, node in enumerate(nodes):
        body = urllib.request.urlopen(node.rstrip("/") + "/health", timeout=15).read()
        if b'"ok"' not in body:
            raise SystemExit(f"storage node {i} health check failed: {body!r}")
    print("MF_STORAGE_NODES_READY=4")

    span_replicas = [[item["index"] % 4] for item in chunks]
    span_ops = [(item["index"], item["index"] % 4) for item in chunks]
    span_write = parallel_upload(source, chunks, span_ops, nodes, tokens, span_ns, args.workers)
    if span_write["status"] != "PASS":
        raise SystemExit(f"span write failed: {span_write}")
    span_read = parallel_download(work / "span-restored.bin", chunks, span_replicas,
                                  nodes, tokens, span_ns, args.workers)
    if span_read["status"] != "PASS" or span_read["sha256"] != digest_file(source):
        raise SystemExit("span normal read-back checksum failed")
    print("MF_STORAGE_SPAN=PASS")

    replicas = mirror_replicas(chunks)
    mirror_ops = [(item["index"], node) for item in chunks
                  for node in replicas[item["index"]]]
    mirror_write = parallel_upload(source, chunks, mirror_ops, nodes, tokens,
                                   mirror_ns, args.workers)
    if mirror_write["status"] != "PASS":
        raise SystemExit(f"mirror write failed: {mirror_write}")
    mirror_read = parallel_download(work / "mirror-restored.bin", chunks, replicas,
                                    nodes, tokens, mirror_ns, args.workers)
    if mirror_read["status"] != "PASS" or mirror_read["sha256"] != digest_file(source):
        raise SystemExit("mirror normal read-back checksum failed")
    print("MF_STORAGE_MIRROR2=PASS")

    # Simulate loss of worker 0's route by replacing its forwarded endpoint with
    # a closed local port. The worker remains alive; this exercises client-side
    # timeout/fallback, degraded writes, and replica reconstruction.
    down_nodes = list(nodes)
    down_nodes[0] = "http://127.0.0.1:1"
    degraded_ops = []
    missing_copies: list[tuple[int, int]] = []
    for item in chunks:
        for node in replicas[item["index"]]:
            if node == 0:
                missing_copies.append((item["index"], node))
            else:
                degraded_ops.append((item["index"], node))
    degraded_write = parallel_upload(source, chunks, degraded_ops, down_nodes, tokens,
                                     degraded_ns, args.workers)
    if degraded_write["status"] != "PASS":
        raise SystemExit(f"degraded mirror write failed: {degraded_write}")
    failover_read = parallel_download(work / "failover-restored.bin", chunks, replicas,
                                       down_nodes, tokens, degraded_ns, args.workers)
    if failover_read["status"] != "PASS" or failover_read["sha256"] != digest_file(source):
        raise SystemExit("mirror failover read-back checksum failed")
    print(f"MF_STORAGE_FAILOVER=PASS failed_node=0 fallback_reads={failover_read['fallback_reads']}")

    # Reintroduce node 0 and rebuild its missing mirror copies from the surviving
    # member of each pair. This is an actual transfer, not a manifest-only claim.
    rebuild_ops = missing_copies
    rebuild_started = time.perf_counter()

    def rebuild_one(op: tuple[int, int]):
        chunk_index, target_node = op
        chunk = chunks[chunk_index]
        source_node = next(n for n in replicas[chunk_index] if n != target_node)
        key = f"{degraded_ns}/chunk-{chunk_index:08d}.bin"
        payload = request(nodes[source_node], tokens[source_node], "GET", key)
        if len(payload) != chunk["bytes"] or digest(payload) != chunk["sha256"]:
            raise ValueError(f"rebuild source checksum failed for chunk {chunk_index}")
        request(nodes[target_node], tokens[target_node], "PUT", key, payload)
        return len(payload)

    rebuilt_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(rebuild_one, op) for op in rebuild_ops]
        for future in concurrent.futures.as_completed(futures):
            rebuilt_bytes += future.result()
    rebuild_seconds = max(time.perf_counter() - rebuild_started, 1e-9)
    rebuild_verified = True
    for chunk_index, target_node in rebuild_ops:
        chunk = chunks[chunk_index]
        key = f"{degraded_ns}/chunk-{chunk_index:08d}.bin"
        payload = request(nodes[target_node], tokens[target_node], "GET", key)
        if digest(payload) != chunk["sha256"]:
            rebuild_verified = False
            break
    if not rebuild_verified:
        raise SystemExit("mirror rebuild verification failed")
    rebuilt_read = parallel_download(work / "rebuilt-restored.bin", chunks, replicas,
                                     nodes, tokens, degraded_ns, args.workers)
    if rebuilt_read["status"] != "PASS" or rebuilt_read["sha256"] != digest_file(source):
        raise SystemExit("post-rebuild full-object checksum failed")
    print(f"MF_STORAGE_REBUILD=PASS rebuilt_copies={len(rebuild_ops)} bytes={rebuilt_bytes}")

    # A stripe has only one copy: losing the node that owns a chunk must make
    # that chunk unavailable. This is an expected property, not a workflow error.
    span_down_read = parallel_download(work / "span-node-down.bin", chunks, span_replicas,
                                       down_nodes, tokens, span_ns, args.workers)
    expected_lost = sum(1 for item in chunks if item["index"] % 4 == 0)
    if span_down_read["status"] != "INCOMPLETE" or span_down_read["failed_chunks"] != expected_lost:
        raise SystemExit(f"span node-loss behavior differed from expectation: {span_down_read}")
    print(f"MF_STORAGE_SPAN_NODE_LOSS=EXPECTED failed_chunks={span_down_read['failed_chunks']}")

    inventories = []
    for path in args.inventory_files:
        try:
            inventories.append(json.loads(pathlib.Path(path).read_text()))
        except Exception as exc:
            inventories.append({"path": path, "error": repr(exc)})
    free_values = [int(x.get("root_disk_free_bytes") or 0)
                   for x in inventories if x.get("root_disk_free_bytes")]
    target_raw = 1_000_000_000_000
    min_node_free = min(free_values) if free_values else 0
    capacity = {
        "worker_count": len(inventories),
        "measured_free_bytes_by_worker": free_values,
        "measured_free_bytes_total": sum(free_values),
        "measured_free_gib_total": round(sum(free_values) / 1024**3, 3),
        "projected_nodes_for_1tb_raw_at_smallest_measured_worker":
            math.ceil(target_raw / min_node_free) if min_node_free else None,
        "warning": "GitHub-hosted runner storage is ephemeral and disappears after each job.",
    }

    result = {
        "format": "matrixflow-distributed-storage-benchmark-v1",
        "status": "PASS",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "topology": {"workers": nodes, "worker_count": 4,
                     "transport": "Pinggy TCP ingress + authenticated, fingerprint-pinned Chisel",
                     "worker_store": "HTTP shard store bound to 127.0.0.1 on each worker"},
        "workload": {"logical_bytes": total_bytes, "chunk_bytes": chunk_size,
                     "chunks": len(chunks), "concurrency": args.workers,
                     "source_sha256": digest_file(source)},
        "span": {"capacity_fraction": 1.0, "node_failure_tolerance": 0,
                 "write": span_write, "read": span_read,
                 "single_node_loss_read": span_down_read,
                 "single_node_loss_expected_failed_chunks": expected_lost},
        "mirror2": {"capacity_fraction": 0.5, "replicas_per_chunk": 2,
                    "node_failure_tolerance": 1, "write": mirror_write,
                    "read": mirror_read},
        "failover": {"simulated_unreachable_node": 0,
                     "failure_model": "client route unavailable; worker process intentionally left running",
                     "degraded_write": degraded_write, "read": failover_read,
                     "fallback_reads": failover_read["fallback_reads"],
                     "rebuild": {"status": "PASS", "restored_copies": len(rebuild_ops),
                                 "logical_bytes_rebuilt": rebuilt_bytes,
                                 "elapsed_seconds": round(rebuild_seconds, 3),
                                 "mib_s": round(rebuilt_bytes / rebuild_seconds / 1024**2, 3),
                                 "verified": rebuild_verified},
                     "post_rebuild_read": rebuilt_read},
        "capacity_snapshot": capacity,
        "hardware_inventories": inventories,
    }
    pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "status": "PASS",
        "span_write_mib_s": span_write["logical_write_mib_s"],
        "span_read_mib_s": span_read["logical_read_mib_s"],
        "mirror2_logical_write_mib_s": mirror_write["logical_write_mib_s"],
        "mirror2_physical_write_mib_s": mirror_write["physical_write_mib_s"],
        "mirror2_read_mib_s": mirror_read["logical_read_mib_s"],
        "failover_read_mib_s": failover_read["logical_read_mib_s"],
        "failover_fallback_reads": failover_read["fallback_reads"],
        "rebuild_mib_s": result["failover"]["rebuild"]["mib_s"],
        "free_gib_total": capacity["measured_free_gib_total"],
        "projected_nodes_for_1tb_raw": capacity["projected_nodes_for_1tb_raw_at_smallest_measured_worker"],
        "output": args.output,
    }, indent=2))


if __name__ == "__main__":
    main()
