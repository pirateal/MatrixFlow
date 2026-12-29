#!/usr/bin/env python3
"""Supervise an ephemeral Cloudflare or Pinggy ingress and publish atomic state.

Workers still authenticate inside MatrixFlow TLS 1.3. This process only owns
the public ingress process and makes its latest rendezvous URL available to
the controller. It never handles MatrixFlow payloads or credentials.
"""
import argparse
import json
import os
import queue
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from reverse_tcp_bridge import connect_websocket
from secure_tls_stream import TLSByteStream, certificate_sha256

_CLOUDFLARE_RE = re.compile(r"https://([A-Za-z0-9.-]+\.trycloudflare\.com)")
_PINGGY_RE = re.compile(r"tcp://([A-Za-z0-9.-]+):(\d{1,5})")
_PINGGY_HTTP_RE = re.compile(
    r"https://([A-Za-z0-9.-]+(?:\\.free\\.pinggy\\.net|\\.run\\.pinggy-free\\.link|\\.a\\.pinggy\\.link))"
)


def endpoint_from_line(provider, line):
    """Return the MatrixFlow WS rendezvous URL found in one tunnel log line."""
    if not isinstance(line, str):
        return None
    if provider == "cloudflare":
        match = _CLOUDFLARE_RE.search(line)
        if not match:
            return None
        return "wss://" + match.group(1).lower() + "/mfrpc"
    if provider == "pinggy":
        match = _PINGGY_RE.search(line)
        if not match:
            return None
        port = int(match.group(2))
        if not 1 <= port <= 65535:
            return None
        return "ws://" + match.group(1).lower() + ":" + str(port) + "/mfrpc"
    if provider == "pinggy-http":
        match = _PINGGY_HTTP_RE.search(line)
        if not match:
            return None
        return "wss://" + match.group(1).lower() + "/mfrpc"
    raise ValueError("unsupported ingress provider: " + str(provider))


def validate_endpoint(url):
    """Validate a tunnel URL before it can enter the authenticated rendezvous."""
    if not isinstance(url, str) or len(url) > 512:
        raise ValueError("invalid ingress endpoint")
    parsed = urlsplit(url)
    if parsed.scheme not in ("ws", "wss") or not parsed.hostname:
        raise ValueError("ingress endpoint must use ws:// or wss://")
    if parsed.path != "/mfrpc" or parsed.query or parsed.fragment:
        raise ValueError("ingress endpoint path must be exactly /mfrpc")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError("ingress endpoint port is invalid")
    return url



def probe_endpoint(url, timeout=45, interval=1.0, connector=None, expected_fingerprint=None):
    """Require a real WebSocket 101 from the public edge to the live origin.

    A published tunnel hostname or an open TCP port is not readiness. The
    MatrixFlow controller must already be listening and accept /mfrpc before
    this endpoint is advertised to workers. Application TLS and worker HMAC
    authentication still happen after this transport-level probe.
    """
    if timeout <= 0 or interval <= 0:
        raise ValueError("probe timeout and interval must be positive")
    validate_endpoint(url)
    if expected_fingerprint is not None and (
        not isinstance(expected_fingerprint, str) or len(expected_fingerprint) != 64
        or any(ch not in "0123456789abcdef" for ch in expected_fingerprint)
    ):
        raise ValueError("expected TLS fingerprint must be lowercase SHA-256 hex")
    connect = connector or connect_websocket
    deadline = time.monotonic() + timeout
    attempts = 0
    last_error = None
    while time.monotonic() < deadline:
        attempts += 1
        stream = None
        try:
            stream = connect(url, timeout=min(8.0, max(2.0, deadline - time.monotonic())))
            if expected_fingerprint is not None:
                tls = TLSByteStream(stream, expected_fingerprint=expected_fingerprint,
                                    handshake_timeout=min(8.0, max(2.0, deadline - time.monotonic())))
                tls.close()
                stream = None
                status = "websocket_and_pinned_tls_pass"
            else:
                stream.close()
                stream = None
                status = "websocket_upgrade_pass"
            return {"attempts": attempts, "status": status}
        except (OSError, TimeoutError, ConnectionError, ValueError) as exc:
            last_error = type(exc).__name__ + ": " + str(exc)[:180]
            time.sleep(min(interval, max(0.0, deadline - time.monotonic())))
        finally:
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
    raise TimeoutError(
        "public WebSocket ingress did not reach MatrixFlow origin after "
        + str(attempts) + " attempts: " + str(last_error)
    )


def write_state(path, *, provider, generation, status, url=None):
    """Atomically publish tunnel state so readers never observe partial JSON."""
    if status not in ("starting", "ready", "restarting", "stopped", "failed"):
        raise ValueError("invalid ingress state")
    if type(generation) is not int or generation < 0:
        raise ValueError("invalid ingress generation")
    if status == "ready":
        validate_endpoint(url)
    elif url is not None:
        raise ValueError("only a ready ingress state may contain an endpoint")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "provider": provider,
        "generation": generation,
        "status": status,
        "url": url,
        "updated_at": time.time(),
    }
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(temporary, target)


def read_ready_state(path, timeout=90, after_generation=None):
    """Wait for a ready URL, optionally requiring a later tunnel generation."""
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    deadline = time.monotonic() + timeout
    last_error = "state file not present"
    while time.monotonic() < deadline:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if payload.get("status") == "ready":
                generation = payload.get("generation")
                if type(generation) is not int or generation < 1:
                    last_error = "invalid tunnel generation"
                elif after_generation is not None and generation <= after_generation:
                    last_error = "waiting for a replacement tunnel generation"
                else:
                    validate_endpoint(payload.get("url"))
                    return payload
            else:
                last_error = "ingress state is " + str(payload.get("status"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            last_error = type(exc).__name__ + ": " + str(exc)[:160]
        time.sleep(0.25)
    raise TimeoutError("ingress URL did not become ready: " + last_error)


def command_for(provider, port):
    if provider == "cloudflare":
        return [
            "cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}",
            "--no-autoupdate", "--loglevel", "info",
        ]
    if provider == "pinggy-http":
        # Default Pinggy mode provides public HTTP/HTTPS URLs and forwards
        # HTTP requests, including WebSocket upgrades, to this local origin.
        return [
            "ssh", "-T",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=2",
            "-p", "443", "-R0:127.0.0.1:" + str(port),
            "free.pinggy.io",
        ]
    if provider == "pinggy":
        # Preserve the existing raw TCP MatrixFlow relay mode.
        return [
            "ssh", "-T",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=2",
            "-p", "443", "-R0:localhost:" + str(port),
            "tcp@free.pinggy.io",
        ]
    raise ValueError("unsupported ingress provider: " + str(provider))


def _reader(pipe, output):
    try:
        for line in iter(pipe.readline, ""):
            output.put(line.rstrip("\r\n"))
    finally:
        output.put(None)


def _terminate(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)



def fallback_provider_after_limit(current_provider, fallback_provider, fallback_used):
    """Return a one-time alternate provider after the primary exhausts retries."""
    if fallback_used or not fallback_provider or fallback_provider == current_provider:
        return None
    return fallback_provider


def supervise(args):
    stop = threading.Event()

    def request_stop(_signum, _frame):
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    generation = 0
    restart_count = 0
    first_ready_at = None
    injected_drop = False
    current_provider = args.provider
    fallback_used = False
    command = command_for(current_provider, args.local_port)
    tls_fingerprint = certificate_sha256(args.tls_cert) if args.tls_cert else None

    while not stop.is_set():
        write_state(args.state_file, provider=current_provider,
                    generation=generation, status="starting")
        print(json.dumps({"event": "INGRESS_STARTING",
                          "provider": current_provider,
                          "restart": restart_count}), flush=True)
        try:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
        except OSError as exc:
            write_state(args.state_file, provider=current_provider,
                        generation=generation, status="failed")
            print(json.dumps({"event": "INGRESS_SPAWN_FAILED",
                              "provider": current_provider,
                              "error": type(exc).__name__,
                              "detail": str(exc)[:200]}), flush=True)
            return 1

        output = queue.Queue()
        threading.Thread(target=_reader, args=(process.stdout, output),
                         daemon=True, name="ingress-output").start()
        endpoint = None
        startup_deadline = time.monotonic() + args.startup_timeout
        endpoint_announced = False
        last_health_check = time.monotonic()

        while not stop.is_set() and process.poll() is None:
            if endpoint is None and time.monotonic() >= startup_deadline:
                print("INGRESS_STARTUP_TIMEOUT", flush=True)
                break
            try:
                line = output.get(timeout=0.25)
            except queue.Empty:
                line = ""
            if line is None:
                break
            if line:
                print("[ingress] " + line[:1200], flush=True)
                if endpoint is None:
                    endpoint = endpoint_from_line(current_provider, line)
                    if endpoint:
                        try:
                            health = probe_endpoint(
                                endpoint, timeout=args.health_timeout,
                                interval=args.health_interval,
                                expected_fingerprint=tls_fingerprint,
                            )
                        except TimeoutError as exc:
                            print(json.dumps({
                                "event": "INGRESS_PUBLIC_PROBE_FAILED",
                                "provider": current_provider,
                                "detail": str(exc)[:300],
                            }), flush=True)
                            endpoint = None
                            _terminate(process)
                            break
                        generation += 1
                        write_state(args.state_file, provider=current_provider,
                                    generation=generation, status="ready",
                                    url=endpoint)
                        if first_ready_at is None:
                            first_ready_at = time.monotonic()
                        endpoint_announced = True
                        last_health_check = time.monotonic()
                        print(json.dumps({
                            "event": "INGRESS_READY",
                            "provider": current_provider,
                            "generation": generation,
                            "url": endpoint,
                            "health": health,
                        }), flush=True)

            if (endpoint_announced and args.drop_after_seconds > 0 and
                    not injected_drop and first_ready_at is not None and
                    time.monotonic() - first_ready_at >= args.drop_after_seconds):
                injected_drop = True
                print(json.dumps({
                    "event": "INGRESS_TEST_INJECT_DROP",
                    "provider": current_provider,
                    "generation": generation,
                }), flush=True)
                if args.fallback_on_injected_drop:
                    restart_count = args.max_restarts
                _terminate(process)
                break

            if (endpoint_announced and args.health_check_interval > 0 and
                    time.monotonic() - last_health_check >= args.health_check_interval):
                try:
                    health = probe_endpoint(
                        endpoint, timeout=args.health_check_timeout,
                        interval=args.health_interval,
                        expected_fingerprint=tls_fingerprint,
                    )
                    print(json.dumps({
                        "event": "INGRESS_PERIODIC_HEALTH_PASS",
                        "provider": current_provider,
                        "generation": generation,
                        "health": health,
                    }), flush=True)
                    last_health_check = time.monotonic()
                except TimeoutError as exc:
                    print(json.dumps({
                        "event": "INGRESS_PERIODIC_HEALTH_FAILED",
                        "provider": current_provider,
                        "generation": generation,
                        "detail": str(exc)[:300],
                    }), flush=True)
                    _terminate(process)
                    break

        if stop.is_set():
            _terminate(process)
            break

        exit_code = process.poll()
        if exit_code is None:
            _terminate(process)
            exit_code = process.returncode

        write_state(args.state_file, provider=current_provider,
                    generation=generation, status="restarting")
        print(json.dumps({
            "event": "INGRESS_EXIT",
            "provider": current_provider,
            "generation": generation,
            "exit_code": exit_code,
        }), flush=True)

        restart_count += 1
        if restart_count > args.max_restarts:
            next_provider = fallback_provider_after_limit(
                current_provider, args.fallback_provider, fallback_used
            )
            if next_provider:
                previous_provider = current_provider
                current_provider = next_provider
                fallback_used = True
                restart_count = 0
                command = command_for(current_provider, args.local_port)
                print(json.dumps({
                    "event": "INGRESS_PROVIDER_FAILOVER",
                    "from": previous_provider,
                    "to": current_provider,
                    "generation": generation,
                }), flush=True)
                continue
            write_state(args.state_file, provider=current_provider,
                        generation=generation, status="failed")
            print("INGRESS_RESTART_LIMIT_EXCEEDED", flush=True)
            return 1
        if not stop.wait(args.restart_delay):
            continue

    write_state(args.state_file, provider=current_provider,
                generation=generation, status="stopped")
    print(json.dumps({"event": "INGRESS_STOPPED",
                      "provider": current_provider,
                      "generation": generation}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=("cloudflare", "pinggy", "pinggy-http"))
    parser.add_argument("--local-port", type=int, default=8766)
    parser.add_argument("--state-file", required=True)
    parser.add_argument("--startup-timeout", type=float, default=90)
    parser.add_argument("--health-timeout", type=float, default=45)
    parser.add_argument("--health-interval", type=float, default=1.0)
    parser.add_argument("--health-check-interval", type=float, default=15.0)
    parser.add_argument("--health-check-timeout", type=float, default=10.0)
    parser.add_argument("--fallback-provider", choices=("cloudflare", "pinggy", "pinggy-http"), default=None)
    parser.add_argument("--fallback-on-injected-drop", action="store_true",
                        help="test-only: switch to fallback provider after the injected drop")
    parser.add_argument("--tls-cert", default=None,
                        help="controller certificate; when set, readiness also requires pinned inner TLS")
    parser.add_argument("--restart-delay", type=float, default=2)
    parser.add_argument("--max-restarts", type=int, default=20)
    parser.add_argument("--drop-after-seconds", type=float, default=0,
                        help="test-only: terminate the first tunnel after it is ready")
    args = parser.parse_args()
    if not 1 <= args.local_port <= 65535:
        parser.error("--local-port must be in 1..65535")
    if (args.startup_timeout <= 0 or args.health_timeout <= 0 or
            args.health_interval <= 0 or args.health_check_timeout <= 0 or
            args.health_check_interval < 0 or args.restart_delay < 0):
        parser.error("invalid startup/restart timing")
    if args.fallback_provider == args.provider:
        parser.error("--fallback-provider must differ from the primary provider")
    if args.fallback_on_injected_drop and not args.fallback_provider:
        parser.error("--fallback-on-injected-drop requires --fallback-provider")
    if args.max_restarts < 0 or args.drop_after_seconds < 0:
        parser.error("invalid restart/drop limit")
    raise SystemExit(supervise(args))


if __name__ == "__main__":
    main()
