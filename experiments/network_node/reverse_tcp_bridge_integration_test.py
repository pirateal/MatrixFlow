#!/usr/bin/env python3
"""Local authenticated two-peer integration test for the reverse TLS bridge."""
import os
import subprocess
import tempfile
import threading
from pathlib import Path

from reverse_tcp_bridge import BridgeController, run_worker_session
from secure_tls_stream import certificate_sha256


def main():
    repo = "local/matrixflow-secure-bridge-test"
    run_id = "secure-two-peer-test-01"
    temp = tempfile.TemporaryDirectory()
    cert = Path(temp.name) / "controller.crt"
    key = Path(temp.name) / "controller.key"
    subprocess.run([
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256",
        "-nodes", "-days", "1", "-keyout", str(key), "-out", str(cert),
        "-subj", "/CN=matrixflow-secure-bridge-test",
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.chmod(key, 0o600)
    fingerprint = certificate_sha256(cert)

    workers = ["worker-01", "worker-02"]
    routes = {"worker-01": "worker-02", "worker-02": "worker-01"}
    controller = BridgeController(
        workers, repo, run_id, "local", "local-sha",
        certfile=str(cert), keyfile=str(key),
        source_workers=workers, routes=routes, expected_reports=2,
        auth_validator=lambda *args: None, port=0,
    )
    controller.start()
    url = "ws://127.0.0.1:%d/mfrpc" % controller.port
    results = {}
    errors = []
    report_acks = {
        "worker-01": threading.Event(),
        "worker-02": threading.Event(),
    }
    lock = threading.Lock()

    def peer(node_id, target_worker, target_address):
        try:
            result = run_worker_session(
                url, "local-test-github-token-" + node_id + "-x" * 48,
                repo, run_id, node_id, "peer", target_worker,
                target_address, streams=1, timeout=20,
                tls_fingerprint=fingerprint,
                on_report_sent=lambda report_id: report_acks[node_id].set(),
            )
            with lock:
                results[node_id] = result
        except Exception as exc:
            with lock:
                errors.append((node_id, repr(exc)))

    threads = [
        threading.Thread(
            target=peer,
            args=("worker-01", "worker-02", "10.254.0.2"),
            daemon=True,
        ),
        threading.Thread(
            target=peer,
            args=("worker-02", "worker-01", "10.254.0.1"),
            daemon=True,
        ),
    ]

    try:
        for thread in threads:
            thread.start()
        if not controller.ready.wait(10):
            raise AssertionError("both TLS-authenticated peers did not join")
        if not controller.result.wait(15):
            controller.close()
            for thread in threads:
                thread.join(5)
            raise AssertionError(
                "both directed transfers did not complete; reports=%r worker_errors=%r"
                % (controller.result_record, errors)
            )
        if not all(event.wait(5) for event in report_acks.values()):
            controller.close()
            for thread in threads:
                thread.join(5)
            raise AssertionError("controller observed reports before both workers received report OPEN acknowledgements")
        controller.close()
        for thread in threads:
            thread.join(5)
        if any(thread.is_alive() for thread in threads):
            raise AssertionError("peer worker did not shut down")
        if errors:
            raise AssertionError("peer test failures: %r" % errors)
        if set(results) != set(workers):
            raise AssertionError("both peers did not return a result: %r" % results)
        if len(controller.result_record) != 2:
            raise AssertionError("expected two independent directed route reports")
        print("SECURE_TWO_PEER_BIDIRECTIONAL_PASS", {
            "workers": workers,
            "directed_routes": sorted(
                (item["source"], item["bytes"], item["sha256"])
                for item in controller.result_record.values()
            ),
            "tls_fingerprint": fingerprint,
        })
    finally:
        controller.close()
        for thread in threads:
            thread.join(2)
        temp.cleanup()


if __name__ == "__main__":
    main()
