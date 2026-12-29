#!/usr/bin/env python3
"""Unit tests for transport endpoint parsing and ingress state publication."""
import tempfile
from pathlib import Path

from ingress_watchdog import (
    command_for,
    endpoint_from_line,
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
assert pinggy_cmd[0] == "ssh"
assert "ServerAliveInterval=5" in pinggy_cmd
assert "-R0:localhost:8766" in pinggy_cmd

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
