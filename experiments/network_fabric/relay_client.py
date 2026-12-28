#!/usr/bin/env python3
"""Cross-runner payload echo and persistent-connection latency/throughput benchmark."""
import hashlib
import http.client
import json
import math
import os
import statistics
import ssl
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from lattice_batch import MAX_FRAME_BYTES, LatticeTile, decode_frame, encode_request
from lattice_coalescer import AdaptiveLatticeCoalescer

REPO = "pirateal/MatrixFlow"
ISSUE = 526
RUN_ID = os.getenv("GITHUB_RUN_ID", "test-run")
TOKEN = os.getenv("GITHUB_TOKEN", "")
OIDC_AUDIENCE = "matrixflow-mhrf-dataplane"


def get_oidc_token():
    request_url = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"]
    request_token = os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]
    separator = "&" if "?" in request_url else "?"
    url = request_url + separator + urllib.parse.urlencode(
        {"audience": OIDC_AUDIENCE}
    )
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": "Bearer " + request_token,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read())["value"]


def api(url):
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": "Bearer " + TOKEN,
            "User-Agent": "MatrixFlow-DataPlane-Probe",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read())



def valid_tunnel_endpoint(endpoint):
    """Restrict rendezvous destinations to HTTPS Cloudflare Quick Tunnels."""
    try:
        parsed = urllib.parse.urlsplit(endpoint)
        hostname = (parsed.hostname or "").lower()
        return (
            parsed.scheme == "https"
            and hostname.endswith(".trycloudflare.com")
            and parsed.username is None
            and parsed.password is None
            and parsed.port in (None, 443)
            and parsed.path in ("", "/")
            and not parsed.query
            and not parsed.fragment
        )
    except (TypeError, ValueError):
        return False


def endpoint_from_comment(comment, run_id):
    """Accept only the Actions bot's announcement for this exact workflow run."""
    if (comment.get("user") or {}).get("login") != "github-actions[bot]":
        return None

    body = comment.get("body", "")
    marker = "<!-- MHRF_TUNNEL run=" + str(run_id) + " -->"
    if marker not in body:
        return None
    try:
        state = json.loads(body.split("-->", 1)[1].strip())
    except (IndexError, json.JSONDecodeError, TypeError):
        return None

    if state.get("status") != "online" or str(state.get("run_id")) != str(run_id):
        return None
    endpoint = state.get("endpoint")
    if isinstance(endpoint, str) and valid_tunnel_endpoint(endpoint):
        return endpoint
    return None


def find_endpoint():
    url = (
        "https://api.github.com/repos/"
        + REPO
        + "/issues/"
        + str(ISSUE)
        + "/comments?per_page=100&sort=updated&direction=desc"
    )
    deadline = time.monotonic() + 210
    while time.monotonic() < deadline:
        for comment in api(url):
            endpoint = endpoint_from_comment(comment, RUN_ID)
            if endpoint:
                return endpoint
        time.sleep(5)
    raise TimeoutError("No active data-plane endpoint for run " + RUN_ID)


def make_payload(size, seed):
    chunks = []
    counter = 0
    total = 0
    while total < size:
        block = hashlib.sha256(seed + counter.to_bytes(8, "big")).digest()
        chunks.append(block)
        total += len(block)
        counter += 1
    return b"".join(chunks)[:size]


def percentile(values, p):
    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * p) - 1)
    return ordered[index]


def send_echo(connection, path, data, oidc_token):
    digest = hashlib.sha256(data).hexdigest()
    started = time.perf_counter()
    connection.request(
        "POST",
        path,
        body=data,
        headers={
            "Authorization": "Bearer " + oidc_token,
            "Content-Type": "application/octet-stream",
            "X-MatrixFlow-SHA256": digest,
            "Connection": "keep-alive",
        },
    )
    response = connection.getresponse()
    echoed = response.read()
    elapsed = time.perf_counter() - started
    status = response.status
    returned_digest = response.headers.get("X-MatrixFlow-SHA256")
    response.close()
    if status != 200:
        raise RuntimeError("Relay returned HTTP " + str(status))
    actual = hashlib.sha256(echoed).hexdigest()
    if echoed != data or actual != digest or returned_digest != digest:
        raise RuntimeError("Echo integrity failure for payload size " + str(len(data)))
    return elapsed, digest



def send_lattice_request(connection, path, frame, oidc_token):
    digest = hashlib.sha256(frame).hexdigest()
    started = time.perf_counter()
    connection.request(
        "POST",
        path,
        body=frame,
        headers={
            "Authorization": "Bearer " + oidc_token,
            "Content-Type": "application/octet-stream",
            "X-MatrixFlow-SHA256": digest,
            "Connection": "keep-alive",
        },
    )
    response = connection.getresponse()
    returned = response.read()
    elapsed = time.perf_counter() - started
    status = response.status
    returned_digest = response.getheader("X-MatrixFlow-SHA256")
    response.close()
    if status != 200:
        raise RuntimeError("Lattice endpoint returned HTTP " + str(status))
    if hashlib.sha256(returned).hexdigest() != returned_digest:
        raise RuntimeError("Lattice response frame digest mismatch")
    return elapsed, returned


def make_lattice_tiles(tile_count=32, rows=8, cols=8):
    node_count = rows * cols
    tiles = []
    for tile_id in range(tile_count):
        lhs = tuple((tile_id * 7 + index * 3) & 0x0F for index in range(node_count))
        rhs = tuple((tile_id * 11 + index * 5 + 1) & 0x0F for index in range(node_count))
        tiles.append(LatticeTile(tile_id, rows, cols, lhs, rhs))
    return tuple(tiles)


def verify_lattice_result(response_frame, tiles, batch_id, sequence):
    decoded = decode_frame(response_frame)
    if not decoded.is_result:
        raise RuntimeError("Server returned a request frame instead of a result")
    if decoded.batch_id != batch_id or decoded.sequence != sequence:
        raise RuntimeError("Lattice result batch identity mismatch")
    if len(decoded.tiles) != len(tiles):
        raise RuntimeError("Lattice result tile count mismatch")
    for expected, returned in zip(tiles, decoded.tiles):
        values = tuple((a + b) & 0x0F for a, b in zip(expected.lhs, expected.rhs))
        if (
            returned.tile_id != expected.tile_id
            or returned.rows != expected.rows
            or returned.cols != expected.cols
            or returned.values != values
        ):
            raise RuntimeError("FP4 lattice result mismatch for tile " + str(expected.tile_id))


def run_lattice_batch_benchmark(connection, path, oidc_token):
    """Sweep tile counts, comparing N authenticated requests with one batch."""
    repetitions = 3
    tile_counts = (1, 8, 32, 128)
    all_samples = []
    results_by_size = []

    for size_index, tile_count in enumerate(tile_counts):
        tiles = make_lattice_tiles(tile_count=tile_count)
        nodes_per_batch = sum(tile.rows * tile.cols for tile in tiles)
        size_samples = []

        for repeat in range(repetitions):
            batch_id = hashlib.sha256(
                (
                    RUN_ID
                    + "-lattice-sweep-"
                    + str(tile_count)
                    + "-"
                    + str(repeat)
                ).encode()
            ).digest()[:16]
            sequence = repeat

            def run_individual():
                started = time.perf_counter()
                request_bytes = 0
                response_bytes = 0
                request_latencies = []
                for index, tile in enumerate(tiles):
                    frame = encode_request((tile,), batch_id, index)
                    elapsed, returned = send_lattice_request(
                        connection, path, frame, oidc_token
                    )
                    verify_lattice_result(returned, (tile,), batch_id, index)
                    request_bytes += len(frame)
                    response_bytes += len(returned)
                    request_latencies.append(elapsed)
                return {
                    "seconds": time.perf_counter() - started,
                    "request_bytes": request_bytes,
                    "response_bytes": response_bytes,
                    "request_latencies": request_latencies,
                }

            def run_batched():
                started = time.perf_counter()
                coalescer = AdaptiveLatticeCoalescer(
                    max_tiles=tile_count,
                    max_frame_bytes=MAX_FRAME_BYTES,
                    max_queue_delay_ms=5.0,
                )
                batches = coalescer.coalesce(tiles)
                if len(batches) != 1 or batches[0].tiles != tiles:
                    raise RuntimeError(
                        "coalescer did not preserve the intended complete batch"
                    )
                frame = encode_request(batches[0].tiles, batch_id, sequence)
                elapsed, returned = send_lattice_request(
                    connection, path, frame, oidc_token
                )
                verify_lattice_result(returned, batches[0].tiles, batch_id, sequence)
                return {
                    "seconds": time.perf_counter() - started,
                    "request_bytes": len(frame),
                    "response_bytes": len(returned),
                    "request_latency": elapsed,
                    "coalescer_flush_reason": batches[0].flush_reason,
                    "coalescer_queued_for_ms": batches[0].queued_for_ms,
                }

            # Alternate order across both batch sizes and repetitions.
            if (size_index + repeat) % 2 == 0:
                individual = run_individual()
                batched = run_batched()
            else:
                batched = run_batched()
                individual = run_individual()

            individual_app_bytes = (
                individual["request_bytes"] + individual["response_bytes"]
            )
            batch_app_bytes = batched["request_bytes"] + batched["response_bytes"]
            sample = {
                "tiles_per_batch": tile_count,
                "individual_request_count": tile_count,
                "batched_request_count": 1,
                "logical_fp4_additions": nodes_per_batch,
                "individual_wall_seconds": individual["seconds"],
                "batched_wall_seconds": batched["seconds"],
                "batching_speedup": individual["seconds"]
                / max(batched["seconds"], 1e-9),
                "individual_application_frame_bytes_round_trip": individual_app_bytes,
                "batched_application_frame_bytes_round_trip": batch_app_bytes,
                "application_frame_byte_reduction_percent": 100.0
                * (1.0 - batch_app_bytes / max(individual_app_bytes, 1)),
                "individual_fp4_additions_per_second": nodes_per_batch
                / max(individual["seconds"], 1e-9),
                "batched_fp4_additions_per_second": nodes_per_batch
                / max(batched["seconds"], 1e-9),
                "individual_request_latency_median_seconds": statistics.median(
                    individual["request_latencies"]
                ),
                "batched_request_latency_seconds": batched["request_latency"],
                "integrity": "passed",
            }
            size_samples.append(sample)
            all_samples.append(sample)

        results_by_size.append(
            {
                "tiles_per_batch": tile_count,
                "fp4_node_additions_per_batch": nodes_per_batch,
                "repetitions": repetitions,
                "median_batching_speedup": statistics.median(
                    item["batching_speedup"] for item in size_samples
                ),
                "median_individual_fp4_additions_per_second": statistics.median(
                    item["individual_fp4_additions_per_second"]
                    for item in size_samples
                ),
                "median_batched_fp4_additions_per_second": statistics.median(
                    item["batched_fp4_additions_per_second"]
                    for item in size_samples
                ),
                "median_application_frame_byte_reduction_percent": statistics.median(
                    item["application_frame_byte_reduction_percent"]
                    for item in size_samples
                ),
                "samples": size_samples,
            }
        )

    return {
        "protocol": "MFLB v1",
        "operation": "elementwise FP4 addition modulo 16",
        "tile_shape": [8, 8],
        "tile_count_sweep": list(tile_counts),
        "repetitions_per_tile_count": repetitions,
        "combined_batch_requests_per_repetition": 1,
        "measurement_scope": (
            "Same established HTTPS/TLS connection. Wall time includes client "
            "frame encoding/decoding, server reference-kernel work and request/"
            "response round trips. Application-frame bytes count request plus "
            "response bodies only; HTTP headers, TLS records and tunnel overhead "
            "are excluded. Connection setup and OIDC warm-up are excluded."
        ),
        "results_by_tile_count": results_by_size,
        "samples": all_samples,
    }


def open_https_connection(host, port, max_attempts=10):
    """Wait for temporary tunnel DNS/network readiness outside transfer timings."""
    started = time.perf_counter()
    retry_count = 0
    retry_wait_seconds = 0.0
    last_error = None
    for attempt in range(max_attempts):
        connection = http.client.HTTPSConnection(
            host,
            port,
            timeout=8,
            context=ssl.create_default_context(),
        )
        try:
            connection.connect()
            return (
                connection,
                time.perf_counter() - started,
                retry_count,
                retry_wait_seconds,
            )
        except OSError as exc:
            connection.close()
            if isinstance(exc, ssl.SSLError):
                raise
            last_error = exc
            if attempt + 1 >= max_attempts:
                break
            delay = min(0.75 + attempt * 0.5, 2.5)
            retry_count += 1
            retry_wait_seconds += delay
            print(
                "tunnel connection setup retry "
                + str(retry_count)
                + "/"
                + str(max_attempts - 1)
                + ": "
                + str(exc)[:160],
                flush=True,
            )
            time.sleep(delay)
    raise ConnectionError(
        "Tunnel DNS/TCP setup failed after "
        + str(max_attempts)
        + " attempts: "
        + str(last_error)
    )


def main():
    endpoint = find_endpoint()
    parsed = urllib.parse.urlsplit(endpoint)
    oidc_token = get_oidc_token()
    request_path = (parsed.path.rstrip("/") if parsed.path else "") + "/echo"

    # Resolve transient tunnel DNS propagation before measuring payloads.
    (
        connection,
        connect_setup_seconds,
        connect_startup_retry_count,
        connect_retry_wait_seconds,
    ) = open_https_connection(parsed.hostname, parsed.port or 443)

    try:
        # Warm up the tunnel and force the server to validate the OIDC token
        # before collecting steady persistent-connection samples.
        warmup_data = make_payload(1024, (RUN_ID + "-warmup").encode())
        warmup_seconds, warmup_digest = send_echo(
            connection, request_path, warmup_data, oidc_token
        )

        results = []
        for size in (1024, 65536, 262144, 1048576):
            samples = []
            for repeat in range(3):
                data = make_payload(
                    size, (RUN_ID + str(size) + str(repeat)).encode()
                )
                elapsed, digest = send_echo(
                    connection, request_path, data, oidc_token
                )
                samples.append(
                    {
                        "request_round_trip_seconds": elapsed,
                        "payload_mib_per_second": (size / (1024 * 1024))
                        / max(elapsed, 1e-9),
                        "sha256": digest,
                    }
                )
            latencies = [x["request_round_trip_seconds"] for x in samples]
            rates = [x["payload_mib_per_second"] for x in samples]
            results.append(
                {
                    "payload_bytes": size,
                    "repetitions": len(samples),
                    "integrity": "passed",
                    "request_round_trip_seconds_median": statistics.median(latencies),
                    "request_round_trip_seconds_p95": percentile(latencies, 0.95),
                    "payload_mib_s_median": statistics.median(rates),
                    "samples": samples,
                }
            )

        lattice_batch_report = run_lattice_batch_benchmark(
            connection,
            (parsed.path.rstrip("/") if parsed.path else "") + "/lattice",
            oidc_token,
        )

        report = {
            "run_id": RUN_ID,
            "client_arch": os.getenv("RUNNER_ARCH"),
            "client_os": os.getenv("RUNNER_OS"),
            "endpoint_host": parsed.hostname,
            "transport": "HTTPS over Cloudflare Quick Tunnel; centrally relayed, not direct peer TCP",
            "connection_mode": "persistent HTTP/1.1 over one TLS connection",
            "connect_setup_seconds_dns_tcp_tls": connect_setup_seconds,
            "connect_startup_retry_count": connect_startup_retry_count,
            "connect_retry_wait_seconds": connect_retry_wait_seconds,
            "warmup_request_seconds": warmup_seconds,
            "warmup_sha256": warmup_digest,
            "measurement_method": (
                "Each sample is an authenticated request/echo round trip on the "
                "same established TLS connection. DNS/TCP/TLS setup and the first "
                "warmup request are reported separately. Throughput is useful "
                "payload bytes divided by request/echo round-trip time; it is not "
                "aggregate bidirectional wire throughput."
            ),
            "measured_utc": datetime.now(timezone.utc).isoformat(),
            "results": results,
            "lattice_batch_benchmark": lattice_batch_report,
        }
    finally:
        connection.close()

    out = Path("network-fabric-output")
    out.mkdir(exist_ok=True)
    (out / "tunnel-benchmark.json").write_text(json.dumps(report, indent=2))
    (out / "lattice-batch-benchmark.json").write_text(
        json.dumps(report["lattice_batch_benchmark"], indent=2)
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
