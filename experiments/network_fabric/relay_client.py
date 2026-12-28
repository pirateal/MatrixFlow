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


def main():
    endpoint = find_endpoint()
    parsed = urllib.parse.urlsplit(endpoint)
    oidc_token = get_oidc_token()
    request_path = (parsed.path.rstrip("/") if parsed.path else "") + "/echo"

    # Measure DNS + TCP + TLS setup separately from payload round-trip timing.
    context = ssl.create_default_context()
    connection = http.client.HTTPSConnection(
        parsed.hostname,
        parsed.port or 443,
        timeout=60,
        context=context,
    )
    connect_started = time.perf_counter()
    connection.connect()
    connect_setup_seconds = time.perf_counter() - connect_started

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

        report = {
            "run_id": RUN_ID,
            "client_arch": os.getenv("RUNNER_ARCH"),
            "client_os": os.getenv("RUNNER_OS"),
            "endpoint_host": parsed.hostname,
            "transport": "HTTPS over Cloudflare Quick Tunnel; centrally relayed, not direct peer TCP",
            "connection_mode": "persistent HTTP/1.1 over one TLS connection",
            "connect_setup_seconds_dns_tcp_tls": connect_setup_seconds,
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
        }
    finally:
        connection.close()

    out = Path("network-fabric-output")
    out.mkdir(exist_ok=True)
    (out / "tunnel-benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
