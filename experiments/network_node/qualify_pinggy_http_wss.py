#!/usr/bin/env python3
"""Qualify Pinggy HTTP mode as a public MatrixFlow WSS + inner-TLS ingress.

This goes beyond a static HTTP page check: a local MatrixFlow BridgeController
is exposed by Pinggy's HTTPS tunnel, and the existing ingress watchdog probe
must complete both the public WebSocket upgrade and pinned inner TLS handshake.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from ingress_watchdog import command_for, endpoint_from_line, probe_endpoint
from reverse_tcp_bridge import BridgeController
from secure_tls_stream import certificate_sha256


def _read_output(pipe, output: queue.Queue[str | None]) -> None:
    try:
        for raw in iter(pipe.readline, ""):
            line = raw.rstrip("\r\n")
            print("[pinggy] " + line, flush=True)
            output.put(line)
    finally:
        output.put(None)


def _stop_process(process: subprocess.Popen[str] | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def qualify(startup_timeout: int, probe_timeout: int) -> int:
    with tempfile.TemporaryDirectory(prefix="matrixflow-pinggy-wss-") as temp:
        root = Path(temp)
        cert = root / "controller.crt"
        key = root / "controller.key"
        subprocess.run(
            [
                "openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256",
                "-nodes", "-days", "1", "-keyout", str(key), "-out", str(cert),
                "-subj", "/CN=matrixflow-pinggy-wss-qualification",
                "-addext", "basicConstraints=critical,CA:FALSE",
                "-addext", "keyUsage=critical,digitalSignature,keyEncipherment",
                "-addext", "extendedKeyUsage=serverAuth",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.chmod(key, 0o600)
        fingerprint = certificate_sha256(cert)

        controller = BridgeController(
            ["worker-01", "worker-02"],
            "local/matrixflow",
            "pinggy-wss-qualification",
            "local",
            "qualification",
            certfile=str(cert),
            keyfile=str(key),
            auth_validator=lambda *args: None,
            port=0,
        )
        controller.start()
        process = None
        try:
            command = command_for("pinggy-http", controller.port)
            print("PINGGY_HTTP_COMMAND " + json.dumps(command), flush=True)
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            output: queue.Queue[str | None] = queue.Queue()
            threading.Thread(
                target=_read_output,
                args=(process.stdout, output),
                daemon=True,
                name="pinggy-output",
            ).start()

            deadline = time.monotonic() + startup_timeout
            endpoint = None
            while time.monotonic() < deadline:
                if process.poll() is not None and output.empty():
                    raise RuntimeError("Pinggy SSH tunnel exited before announcing HTTPS URL")
                try:
                    line = output.get(timeout=0.5)
                except queue.Empty:
                    continue
                if line is None:
                    continue
                endpoint = endpoint_from_line("pinggy-http", line)
                if endpoint:
                    break

            if not endpoint:
                raise TimeoutError(
                    f"Pinggy did not announce a supported HTTPS hostname in {startup_timeout}s"
                )

            print("PINGGY_MATRIXFLOW_WSS_CANDIDATE=" + endpoint, flush=True)
            good = probe_endpoint(
                endpoint,
                timeout=probe_timeout,
                interval=1.0,
                expected_fingerprint=fingerprint,
            )
            if good.get("status") != "websocket_and_pinned_tls_pass":
                raise RuntimeError("MatrixFlow public WSS + pinned TLS probe returned " + repr(good))
            print("PINGGY_MATRIXFLOW_WSS_TLS_PASS " + json.dumps(good), flush=True)

            # Prove that the public HTTP tunnel reaches this controller's TLS
            # endpoint rather than accepting any TLS peer at the public edge.
            try:
                probe_endpoint(
                    endpoint,
                    timeout=4,
                    interval=0.5,
                    expected_fingerprint="0" * 64,
                )
            except TimeoutError:
                print("PINGGY_MATRIXFLOW_WRONG_INNER_TLS_PIN_REJECTED", flush=True)
            else:
                raise AssertionError("MatrixFlow ingress accepted an incorrect inner TLS pin")

            if process.poll() is not None:
                raise RuntimeError("Pinggy tunnel exited immediately after successful probe")
            print("PINGGY_MATRIXFLOW_HTTP_WSS_QUALIFICATION_PASS", flush=True)
            return 0
        finally:
            _stop_process(process)
            controller.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--startup-timeout", type=int, default=120)
    parser.add_argument("--probe-timeout", type=int, default=60)
    args = parser.parse_args()
    if args.startup_timeout <= 0 or args.probe_timeout <= 0:
        parser.error("timeouts must be positive")
    try:
        return qualify(args.startup_timeout, args.probe_timeout)
    except Exception as exc:
        print(
            "PINGGY_MATRIXFLOW_WSS_QUALIFICATION_FAIL "
            + type(exc).__name__ + ": " + str(exc)[:300],
            flush=True,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
