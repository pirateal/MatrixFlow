#!/usr/bin/env python3
"""Incremental worker welcome plus delayed peer-route readiness regression."""
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from reverse_tcp_bridge import BridgeController, run_worker_session
from secure_tls_stream import certificate_sha256
from virtual_port_map import VirtualPortRegistry


def main():
    repo = "local/matrixflow-test"
    run_id = "local-run-peer-002"
    workers = ["worker-01", "worker-02"]
    routes = {"worker-01": "worker-02", "worker-02": "worker-01"}

    with tempfile.TemporaryDirectory() as temp_dir:
        cert = Path(temp_dir) / "controller.crt"
        key = Path(temp_dir) / "controller.key"
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256",
            "-nodes", "-days", "1", "-keyout", str(key), "-out", str(cert),
            "-subj", "/CN=matrixflow-local-integration",
            "-addext", "basicConstraints=critical,CA:FALSE",
            "-addext", "keyUsage=critical,digitalSignature,keyEncipherment",
            "-addext", "extendedKeyUsage=serverAuth",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.chmod(key, 0o600)
        fingerprint = certificate_sha256(cert)

        controller = BridgeController(
            workers, repo, run_id, "local", "local-sha",
            certfile=str(cert), keyfile=str(key),
            source_workers=workers, routes=routes, expected_reports=4,
            auth_validator=lambda *args: None, port=0,
            virtual_ports=VirtualPortRegistry(workers),
            incremental_welcome=True
        )
        port = controller.start()
        url = "ws://127.0.0.1:%d/mfrpc" % port
        errors = []
        results = {}

        def run(name, target):
            try:
                github_token = "local-worker-token-" + name + "-" + ("x" * 40)
                results[name] = run_worker_session(
                    url, github_token, repo, run_id, name, "peer",
                    target_worker=target,
                    target_address=("10.254.0.2" if name == "worker-01" else "10.254.0.1"),
                    streams=2, timeout=45, tls_fingerprint=fingerprint
                )
            except Exception as exc:
                errors.append((name, repr(exc)))

        threads = [
            threading.Thread(target=run, args=("worker-01", "worker-02"), daemon=True),
            threading.Thread(target=run, args=("worker-02", "worker-01"), daemon=True),
        ]
        try:
            # Prove that the first authenticated worker receives its welcome
            # before its peer has connected. Its route open must remain gated
            # until the complete peer roster is ready.
            threads[0].start()
            first_deadline = time.monotonic() + 10
            while time.monotonic() < first_deadline:
                if "worker-01" in controller.muxes:
                    break
                time.sleep(0.05)
            assert "worker-01" in controller.muxes, "first worker was not welcomed independently"
            assert not controller.ready.is_set(), "cohort became ready before the second worker connected"
            threads[1].start()
            if not controller.ready.wait(20):
                raise AssertionError("both worker reverse links did not authenticate")
            if not controller.result.wait(40):
                raise AssertionError(
                    "controller received only %d of 4 route reports" % len(controller.result_record)
                )
            time.sleep(0.2)
            reports = controller.result_record
            assert len(reports) == 4, reports
            assert set(reports) == {
                "worker-01-0", "worker-01-1", "worker-02-0", "worker-02-1"
            }
            assert {item["source"] for item in reports.values()} == set(workers)
            assert all(item["bytes"] > 262000 for item in reports.values())
            assert all(len(item["sha256"]) == 64 for item in reports.values())
            print("TWO_WORKER_BIDIRECTIONAL_FOUR_STREAM_LOCAL_PASS", reports)
        finally:
            controller.close()
            for thread in threads:
                thread.join(12)

        assert all(not thread.is_alive() for thread in threads), "worker thread did not stop"
        assert not errors, "worker errors: " + repr(errors)
        assert all(results[name]["route_pass"] for name in workers)
        assert all(results[name]["service_pass"] for name in workers)
        assert all(results[name]["streams"] == 2 for name in workers)
        print("TWO_WORKER_REVERSE_LINK_BIDIRECTIONAL_LOCAL_INTEGRATION_PASS", results)


if __name__ == "__main__":
    main()
