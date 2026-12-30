#!/usr/bin/env python3
"""Benchmark MatrixFlow distributed storage layouts over authenticated node APIs.

Layouts: span (JBOD), stripe (RAID-0), mirror2 (two copies), parity (rotating XOR).
Failover blacklists a node at the client, simulating an unreachable node/tunnel.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, http.client, json, math, os, pathlib, socket, threading, time, urllib.error, urllib.parse, urllib.request, uuid


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def xor_parts(parts: list[bytes], size: int) -> bytes:
    out = bytearray(size)
    for part in parts:
        for i, value in enumerate(part):
            out[i] ^= value
    return bytes(out)


_NODE_LOCKS: dict[str, threading.Lock] = {}
_NODE_LOCKS_GUARD = threading.Lock()


def _node_lock(base_url: str) -> threading.Lock:
    with _NODE_LOCKS_GUARD:
        lock = _NODE_LOCKS.get(base_url)
        if lock is None:
            lock = threading.Lock()
            _NODE_LOCKS[base_url] = lock
        return lock


_NODE_CONNECTIONS: dict[str, http.client.HTTPConnection] = {}


def request(node: dict, key: str, method: str, payload: bytes | None = None) -> bytes:
    base_url = node["url"].rstrip("/")
    parsed = urllib.parse.urlsplit(base_url)
    request_path = parsed.path.rstrip("/") + "/v1/shards/" + key
    headers = {"Authorization": "Bearer " + node["token"]}
    if payload is not None:
        headers.update({"Content-Type": "application/octet-stream",
                        "X-Content-SHA256": sha256(payload)})

    # Reuse one persistent HTTP/1.1 connection per worker tunnel. A new TCP
    # connection per shard creates a new Chisel channel each time; the free
    # ingress has a low channel budget. Keep requests serialized per node,
    # but keep the tunnel channel alive for the whole benchmark.
    with _node_lock(base_url):
        last_error = None
        for attempt in range(3):
            connection = _NODE_CONNECTIONS.get(base_url)
            if connection is None:
                connection = http.client.HTTPConnection(
                    parsed.hostname, parsed.port or 80, timeout=25
                )
                _NODE_CONNECTIONS[base_url] = connection
            try:
                connection.request(method, request_path, body=payload, headers=headers)
                response = connection.getresponse()
                body = response.read()
                remote_hash = response.getheader("X-Content-SHA256")
                if response.status >= 500:
                    raise OSError(f"remote HTTP {response.status} for {key}")
                if response.status < 200 or response.status >= 300:
                    raise RuntimeError(f"remote HTTP {response.status} for {key}: {body[:256]!r}")
                if method == "GET" and remote_hash and sha256(body) != remote_hash:
                    raise ValueError(f"transport checksum mismatch for {key}")
                return body
            except RuntimeError:
                raise
            except ConnectionRefusedError as exc:
                # A refused connect is a definitive node outage, not a transient
                # stale keep-alive. Fail fast so mirror/parity can recover promptly.
                try:
                    connection.close()
                except Exception:
                    pass
                _NODE_CONNECTIONS.pop(base_url, None)
                raise OSError(f"node refused connection: {base_url}") from exc
            except (OSError, TimeoutError, http.client.HTTPException, socket.timeout) as exc:
                last_error = exc
                try:
                    connection.close()
                except Exception:
                    pass
                _NODE_CONNECTIONS.pop(base_url, None)
                if attempt < 2:
                    time.sleep(0.25 * (2 ** attempt))
        raise OSError(
            f"{method} failed after retries for node={base_url} key={key}: {last_error}"
        ) from last_error


def close_connections() -> None:
    for connection in list(_NODE_CONNECTIONS.values()):
        try:
            connection.close()
        except Exception:
            pass
    _NODE_CONNECTIONS.clear()

def parallel_map(fn, items, workers: int = 32):
    if not items:
        return []
    results = [None] * len(items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        futures = {pool.submit(fn, item): index for index, item in enumerate(items)}
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]] = future.result()
    return results


def make_input(path: pathlib.Path, size: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    remaining = size
    with path.open("wb") as stream:
        while remaining:
            block = os.urandom(min(4 * 1024 * 1024, remaining))
            stream.write(block)
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def split_file(path: pathlib.Path, chunk_size: int) -> list[bytes]:
    with path.open("rb") as stream:
        return [block for block in iter(lambda: stream.read(chunk_size), b"")]


def store_layout(layout: str, source: pathlib.Path, nodes: list[dict], chunk_size: int) -> tuple[dict, int]:
    count = len(nodes)
    if count < 2:
        raise ValueError("at least two storage nodes are required")
    chunks = split_file(source, chunk_size)
    object_id = uuid.uuid4().hex
    prefix = f"matrixflow-bench/{object_id}/{layout}"
    jobs, records = [], []

    if layout in ("span", "stripe"):
        for index, payload in enumerate(chunks):
            node_index = ((index * count) // len(chunks)) if layout == "span" else index % count
            key = f"{prefix}/chunk-{index:08d}.bin"
            records.append({"index": index, "node": node_index, "key": key,
                            "length": len(payload), "sha256": sha256(payload)})
            jobs.append((node_index, key, payload))

    elif layout == "mirror2":
        if count % 2:
            raise ValueError("mirror2 requires an even number of nodes")
        for index, payload in enumerate(chunks):
            primary = index % count
            secondary = (primary + count // 2) % count
            key = f"{prefix}/chunk-{index:08d}.bin"
            records.append({"index": index, "replicas": [primary, secondary],
                            "key": key, "length": len(payload), "sha256": sha256(payload)})
            jobs.extend([(primary, key, payload), (secondary, key, payload)])

    elif layout == "parity":
        data_per_stripe = count - 1
        for stripe, start in enumerate(range(0, len(chunks), data_per_stripe)):
            parity_node = stripe % count
            data_nodes = [i for i in range(count) if i != parity_node]
            stripe_chunks = chunks[start:start + data_per_stripe]
            padded = [part.ljust(chunk_size, b"\0") for part in stripe_chunks]
            padded.extend([bytes(chunk_size)] * (data_per_stripe - len(padded)))
            parity = xor_parts(padded, chunk_size)
            key = f"{prefix}/stripe-{stripe:08d}"
            indices = list(range(start, start + len(stripe_chunks))) + [None] * (data_per_stripe - len(stripe_chunks))
            for slot, node_index in enumerate(data_nodes):
                jobs.append((node_index, key + f"/node-{node_index}.bin", padded[slot]))
            jobs.append((parity_node, key + f"/node-{parity_node}.bin", parity))
            records.append({
                "stripe": stripe, "parity_node": parity_node, "data_nodes": data_nodes,
                "chunk_indices": indices,
                "lengths": [len(part) for part in stripe_chunks] + [0] * (data_per_stripe - len(stripe_chunks)),
                "sha256_by_node": {str(node_index): sha256(padded[slot]) for slot, node_index in enumerate(data_nodes)}
                    | {str(parity_node): sha256(parity)}
            })
    else:
        raise ValueError(f"unknown layout: {layout}")

    def put(job):
        node_index, key, payload = job
        request(nodes[node_index], key, "PUT", payload)
        return len(payload)

    physical_bytes = sum(parallel_map(put, jobs))
    manifest = {
        "format": "matrixflow-distributed-storage-benchmark-v1",
        "layout": layout, "object_id": object_id, "source_name": source.name,
        "source_size": source.stat().st_size,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "chunk_size": chunk_size, "node_count": count, "records": records,
        "physical_write_bytes": physical_bytes
    }
    return manifest, physical_bytes


def read_layout(manifest: dict, nodes: list[dict], unavailable: set[int] | None = None) -> bytes:
    unavailable = set(unavailable or ())
    layout, records = manifest["layout"], manifest["records"]
    result_chunks = {}

    if layout in ("span", "stripe"):
        jobs = []
        for record in records:
            node_index = int(record["node"])
            if node_index in unavailable:
                raise OSError(f"{layout}: required node {node_index} unavailable; data is not redundant")
            jobs.append((int(record["index"]), node_index, record["key"], record["sha256"]))
        def get_simple(job):
            index, node_index, key, expected = job
            payload = request(nodes[node_index], key, "GET")
            if sha256(payload) != expected:
                raise ValueError(f"checksum mismatch for chunk {index}")
            return index, payload
        for index, payload in parallel_map(get_simple, jobs):
            result_chunks[index] = payload

    elif layout == "mirror2":
        jobs = []
        for record in records:
            candidates = [int(n) for n in record["replicas"] if int(n) not in unavailable]
            if not candidates:
                raise OSError(f"mirror2: both copies unavailable for chunk {record['index']}")
            jobs.append((int(record["index"]), candidates, record["key"], record["sha256"]))
        def get_mirror(job):
            index, candidates, key, expected = job
            last_error = None
            for node_index in candidates:
                try:
                    payload = request(nodes[node_index], key, "GET")
                except (OSError, TimeoutError) as exc:
                    last_error = exc
                    continue
                if sha256(payload) != expected:
                    raise ValueError(f"mirror checksum mismatch for chunk {index}")
                return index, payload
            raise OSError(f"both mirror copies unreachable for chunk {index}: {last_error}")
        for index, payload in parallel_map(get_mirror, jobs):
            result_chunks[index] = payload

    elif layout == "parity":
        jobs = []
        for record in records:
            stripe = int(record["stripe"])
            expected_nodes = list(record["data_nodes"]) + [int(record["parity_node"])]
            if len([n for n in expected_nodes if n in unavailable]) > 1:
                raise OSError(f"parity stripe {stripe}: more than one shard unavailable")
            for node_index in expected_nodes:
                if node_index not in unavailable:
                    key = f"matrixflow-bench/{manifest['object_id']}/parity/stripe-{stripe:08d}/node-{node_index}.bin"
                    jobs.append((stripe, node_index, key, record["sha256_by_node"][str(node_index)]))
        def get_parity(job):
            stripe, node_index, key, expected = job
            try:
                payload = request(nodes[node_index], key, "GET")
            except (OSError, TimeoutError):
                return stripe, node_index, None
            if sha256(payload) != expected:
                raise ValueError(f"parity checksum mismatch stripe={stripe} node={node_index}")
            return stripe, node_index, payload
        fetched = {}
        for stripe, node_index, payload in parallel_map(get_parity, jobs):
            fetched[(stripe, node_index)] = payload
        for record in records:
            stripe = int(record["stripe"])
            parity_node = int(record["parity_node"])
            data_nodes = [int(n) for n in record["data_nodes"]]
            expected_nodes = data_nodes + [parity_node]
            missing = [n for n in expected_nodes
                       if n in unavailable or fetched.get((stripe, n)) is None]
            if len(missing) > 1:
                raise OSError(f"parity stripe {stripe}: more than one shard unavailable")
            shards = {n: fetched[(stripe, n)] for n in expected_nodes if n not in missing}
            if missing:
                lost = missing[0]
                recovered = xor_parts(list(shards.values()), int(manifest["chunk_size"]))
                if sha256(recovered) != record["sha256_by_node"][str(lost)]:
                    raise ValueError(f"reconstruction checksum mismatch stripe={stripe} node={lost}")
                shards[lost] = recovered
            for slot, chunk_index in enumerate(record["chunk_indices"]):
                if chunk_index is not None:
                    result_chunks[int(chunk_index)] = shards[data_nodes[slot]][:int(record["lengths"][slot])]
    else:
        raise ValueError(f"unknown layout: {layout}")

    return b"".join(result_chunks[i] for i in range(len(result_chunks)))[:int(manifest["source_size"])]


def pool_projection(nodes: list[dict], nominal_node_gb: float, target_tb: float) -> dict:
    count = len(nodes)
    free = [int(x.get("root_free_bytes") or 0) for x in nodes]
    total = [int(x.get("root_total_bytes") or 0) for x in nodes]
    balanced = min(free) if free else 0
    nominal = int(nominal_node_gb * 1_000_000_000)
    target = int(target_tb * 1_000_000_000_000)
    def capacities(per_node: int, node_count: int):
        raw = per_node * node_count
        return {"nodes": node_count, "raw_bytes": raw, "span_usable_bytes": raw,
                "stripe_usable_bytes": raw, "mirror2_usable_bytes": raw // 2,
                "single_parity_usable_bytes": per_node * max(0, node_count - 1)}
    needed = {
        "span_or_stripe_nodes_for_target": math.ceil(target / nominal),
        "mirror2_nodes_for_target": 2 * math.ceil(target / nominal),
        "single_parity_nodes_for_target": math.ceil(target / nominal) + 1
    }
    return {
        "measured_runner_nodes": count, "measured_root_free_bytes_by_node": free,
        "measured_root_total_bytes_by_node": total, "balanced_free_bytes_per_node": balanced,
        "balanced_measured_pool": capacities(balanced, count),
        "nominal_node_capacity_gb_decimal": nominal_node_gb,
        "ten_node_100GB_projection": capacities(nominal, 10),
        "target_usable_bytes_decimal": target, "nominal_nodes_needed_for_target": needed,
        "capacity_note": "GitHub-hosted runner disks are ephemeral. Projections assume equal-sized persistent nodes and do not make runner storage durable."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes-json", required=True)
    parser.add_argument("--output", default="storage-benchmark-results.json")
    parser.add_argument("--work-dir", default="storage-benchmark-work")
    parser.add_argument("--test-mib", type=int, default=128)
    parser.add_argument("--failover-mib", type=int, default=16)
    parser.add_argument("--chunk-mib", type=int, default=4)
    parser.add_argument("--nominal-node-gb", type=float, default=100.0)
    parser.add_argument("--target-tb", type=float, default=1.0)
    args = parser.parse_args()
    nodes = json.loads(pathlib.Path(args.nodes_json).read_text())
    if not isinstance(nodes, list) or len(nodes) < 2:
        raise SystemExit("nodes-json must contain at least two {url,token} entries")
    chunk_size = args.chunk_mib * 1024 * 1024
    work = pathlib.Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    health = []
    for index, node in enumerate(nodes):
        with urllib.request.urlopen(node["url"].rstrip("/") + "/health", timeout=10) as response:
            item = json.loads(response.read())
        item["node"] = index
        health.append(item)

    source = work / "throughput-input.bin"
    source_hash = make_input(source, args.test_mib * 1024 * 1024)
    results = {"format": "matrixflow-storage-benchmark-results-v1",
               "nodes": health, "throughput": {}, "failover": {}}
    layouts = ("span", "stripe", "mirror2", "parity")
    for layout in layouts:
        print(f"MF_STORAGE_PROGRESS phase=layout_start layout={layout}", flush=True)
        write_start = time.perf_counter()
        manifest, physical_written = store_layout(layout, source, nodes, chunk_size)
        write_seconds = time.perf_counter() - write_start
        read_start = time.perf_counter()
        restored = read_layout(manifest, nodes)
        read_seconds = time.perf_counter() - read_start
        if sha256(restored) != source_hash:
            raise RuntimeError(f"{layout} normal read checksum mismatch")
        logical_mib = len(restored) / (1024 * 1024)
        results["throughput"][layout] = {
            "logical_bytes": len(restored), "physical_write_bytes": physical_written,
            "write_seconds": round(write_seconds, 4), "read_seconds": round(read_seconds, 4),
            "write_amplification": round(physical_written / len(restored), 3),
            "write_mib_per_second": round(logical_mib / write_seconds, 2) if write_seconds else None,
            "read_mib_per_second": round(logical_mib / read_seconds, 2) if read_seconds else None,
            "physical_write_mib_per_second": round(physical_written / (1024 * 1024) / write_seconds, 2) if write_seconds else None,
            "sha256": source_hash
        }
        print(
            f"MF_STORAGE_PROGRESS phase=layout_complete layout={layout} "
            f"write_mib_s={results['throughput'][layout]['write_mib_per_second']} "
            f"read_mib_s={results['throughput'][layout]['read_mib_per_second']}",
            flush=True
        )

    failover_source = work / "failover-input.bin"
    failover_hash = make_input(failover_source, args.failover_mib * 1024 * 1024)
    for layout in layouts:
        print(f"MF_STORAGE_PROGRESS phase=failover_start layout={layout}", flush=True)
        manifest, _ = store_layout(layout, failover_source, nodes, chunk_size)
        outcomes = []
        for failed_node in range(len(nodes)):
            start = time.perf_counter()
            try:
                failed_nodes = [dict(node) for node in nodes]
                # Force a real connection refusal through this node's endpoint.
                failed_nodes[failed_node]["url"] = "http://127.0.0.1:1"
                restored = read_layout(manifest, failed_nodes)
                elapsed = time.perf_counter() - start
                passed = sha256(restored) == failover_hash
                outcomes.append({"failed_node": failed_node, "recovered": passed,
                                 "read_seconds": round(elapsed, 4),
                                 "read_mib_per_second": round(len(restored) / (1024 * 1024) / elapsed, 2) if elapsed else None})
                print(f"MF_STORAGE_PROGRESS phase=failover layout={layout} failed_node={failed_node} recovered={passed}", flush=True)
            except (OSError, urllib.error.URLError, TimeoutError) as exc:
                outcomes.append({"failed_node": failed_node, "recovered": False,
                                 "error": f"{type(exc).__name__}: {exc}"})
                print(f"MF_STORAGE_PROGRESS phase=failover layout={layout} failed_node={failed_node} recovered=False", flush=True)
        expected = layout in ("mirror2", "parity")
        if any(bool(x["recovered"]) != expected for x in outcomes):
            raise RuntimeError(f"{layout} failover outcomes unexpected: {outcomes}")
        results["failover"][layout] = {
            "expected_single_node_loss_recovery": expected, "node_loss_tests": outcomes
        }

    results["capacity_projection"] = pool_projection(health, args.nominal_node_gb, args.target_tb)
    results["test_configuration"] = {
        "layout_modes": list(layouts), "throughput_test_mib": args.test_mib,
        "failover_test_mib": args.failover_mib, "chunk_mib": args.chunk_mib,
        "node_loss_method": "client-side node blacklist, so the failed node cannot serve reads; remote process remains running"
    }
    results["status"] = "PASS"
    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)
    close_connections()


if __name__ == "__main__":
    main()

# Storage benchmark harness: versioned for the four-layout cross-runner experiment.

# Keep this harness commit on a Contents API push so Actions dispatches the run.

# Short 8 MiB full-layout pass: intended to complete before scaling the stress size.
