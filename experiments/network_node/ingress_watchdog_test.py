#!/usr/bin/env python3
"""Unit tests for transport endpoint parsing and ingress state publication."""
import tempfile
from pathlib import Path

from ingress_watchdog import (
    command_for,
    fallback_provider_after_limit,
    endpoint_from_line,
    probe_endpoint,
    read_ready_state,
    validate_endpoint,
    write_state,
)


assert endpoint_from_line(
    "cloudflare",
    "Your quick Tunnel has been created! Visit https://small-bird.trycloudflare.com",
) == "wss://small-bird.trycloudflare.com/mfrpc"

assert endpoint_from_line(
    "pinggy",
    "TCP: tcp://abc-12.run.pinggy-free.link:35971",
) == "ws://abc-12.run.pinggy-free.link:35971/mfrpc"

assert endpoint_from_line("pinggy", "tcp://host.example:70000") is None
assert endpoint_from_line(
    "pinggy-http",
    "You can access local server via URL https://fakqxzqrohxxx.a.pinggy.link",
) == "wss://fakqxzqrohxxx.a.pinggy.link/mfrpc"
assert endpoint_from_line(
    "pinggy-http",
    "https://hpyho-4-249-22-242.free.pinggy.net",
) == "wss://hpyho-4-249-22-242.free.pinggy.net/mfrpc"
assert endpoint_from_line(
    "pinggy-http",
    "https://qnaly-4-249-22-242.run.pinggy-free.link",
) == "wss://qnaly-4-249-22-242.run.pinggy-free.link/mfrpc"
assert endpoint_from_line("pinggy-http", "no HTTPS URL here") is None
assert endpoint_from_line("cloudflare", "no tunnel url here") is None

for invalid in (
    "https://example.com/mfrpc",
    "ws://example.com/",
    "ws://example.com/mfrpc?x=1",
    "ws:///mfrpc",
):
    try:
        validate_endpoint(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted invalid ingress endpoint: " + invalid)

cloudflare_cmd = command_for("cloudflare", 8766)
assert cloudflare_cmd[:2] == ["cloudflared", "tunnel"]
assert "--url" in cloudflare_cmd and "http://127.0.0.1:8766" in cloudflare_cmd

pinggy_cmd = command_for("pinggy", 8766)
assert fallback_provider_after_limit("cloudflare", "pinggy", False) == "pinggy"
assert fallback_provider_after_limit("pinggy", "cloudflare", False) == "cloudflare"
assert fallback_provider_after_limit("cloudflare", "pinggy", True) is None
assert fallback_provider_after_limit("cloudflare", "cloudflare", False) is None
assert pinggy_cmd[0] == "ssh"
assert "ServerAliveInterval=5" in pinggy_cmd
assert "-R0:localhost:8766" in pinggy_cmd
pinggy_http_cmd = command_for("pinggy-http", 8766)
assert pinggy_http_cmd[0] == "ssh"
assert "free.pinggy.io" in pinggy_http_cmd
assert "tcp@free.pinggy.io" not in pinggy_http_cmd
assert "-R0:127.0.0.1:8766" in pinggy_http_cmd
assert fallback_provider_after_limit("cloudflare", "pinggy-http", False) == "pinggy-http"


# A tunnel is not ready merely because it published a hostname. Require an
# actual public WebSocket upgrade to the live MatrixFlow origin.
class FakeStream:
    def __init__(self):
        self.closed = False
    def close(self):
        self.closed = True

attempts = []
def flaky_connector(url, timeout=5):
    attempts.append(url)
    if len(attempts) < 3:
        raise ConnectionError("HTTP 530 from temporary edge")
    return FakeStream()

probe = probe_endpoint(
    "wss://example.trycloudflare.com/mfrpc",
    timeout=2, interval=0.001, connector=flaky_connector,
)
assert probe == {"attempts": 3, "status": "websocket_upgrade_pass"}
assert len(attempts) == 3

try:
    probe_endpoint(
        "wss://example.trycloudflare.com/mfrpc",
        timeout=1, connector=flaky_connector, expected_fingerprint="not-a-pin",
    )
except ValueError:
    pass
else:
    raise AssertionError("probe accepted a malformed TLS certificate pin")

def dead_connector(url, timeout=5):
    raise ConnectionError("origin unavailable")
try:
    probe_endpoint(
        "wss://example.trycloudflare.com/mfrpc",
        timeout=0.01, interval=0.001, connector=dead_connector,
    )
except TimeoutError as exc:
    assert "public WebSocket ingress" in str(exc)
else:
    raise AssertionError("probe accepted an unavailable origin")

with tempfile.TemporaryDirectory() as temp:
    path = str(Path(temp) / "ingress-state.json")
    write_state(path, provider="cloudflare", generation=1,
                status="ready", url="wss://example.trycloudflare.com/mfrpc")
    state = read_ready_state(path, timeout=1)
    assert state["generation"] == 1
    assert state["status"] == "ready"
    assert state["url"] == "wss://example.trycloudflare.com/mfrpc"

    write_state(path, provider="cloudflare", generation=1, status="restarting")
    try:
        read_ready_state(path, timeout=0.01)
    except TimeoutError:
        pass
    else:
        raise AssertionError("reader accepted a tunnel while it was restarting")

    write_state(path, provider="cloudflare", generation=2,
                status="ready", url="wss://new.trycloudflare.com/mfrpc")
    state = read_ready_state(path, timeout=1, after_generation=1)
    assert state["generation"] == 2
    assert state["url"] == "wss://new.trycloudflare.com/mfrpc"

print("INGRESS_WATCHDOG_TESTS_PASS")
