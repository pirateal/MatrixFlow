#!/usr/bin/env python3
"""End-to-end test for public WebSocket + pinned MatrixFlow TLS readiness."""
import os
import subprocess
import tempfile
from pathlib import Path

from ingress_watchdog import probe_endpoint
from reverse_tcp_bridge import BridgeController
from secure_tls_stream import certificate_sha256


def main():
    with tempfile.TemporaryDirectory() as temp:
        cert = Path(temp) / "controller.crt"
        key = Path(temp) / "controller.key"
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256",
            "-nodes", "-days", "1", "-keyout", str(key), "-out", str(cert),
            "-subj", "/CN=matrixflow-ingress-probe-test",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.chmod(key, 0o600)
        fingerprint = certificate_sha256(cert)
        controller = BridgeController(
            ["worker-01", "worker-02"], "local/matrixflow", "ingress-probe",
            "local", "local-sha", certfile=str(cert), keyfile=str(key),
            auth_validator=lambda *args: None, port=0,
        )
        controller.start()
        try:
            endpoint = f"ws://127.0.0.1:{controller.port}/mfrpc"
            result = probe_endpoint(
                endpoint, timeout=5, interval=0.05,
                expected_fingerprint=fingerprint,
            )
            assert result["status"] == "websocket_and_pinned_tls_pass", result

            try:
                probe_endpoint(
                    endpoint, timeout=0.2, interval=0.02,
                    expected_fingerprint="0" * 64,
                )
            except TimeoutError as exc:
                assert "public WebSocket ingress" in str(exc)
            else:
                raise AssertionError("ingress probe accepted the wrong TLS pin")
            print("INGRESS_WEBSOCKET_PINNED_TLS_INTEGRATION_PASS", result)
        finally:
            controller.close()


if __name__ == "__main__":
    main()
