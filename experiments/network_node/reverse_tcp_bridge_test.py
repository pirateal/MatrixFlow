#!/usr/bin/env python3
"""Local multi-connection integration test for the remote worker bridge."""
import hashlib
import socketserver
import threading
import time

from reverse_tcp_bridge import BridgeController, EchoHandler, run_worker_session


def main():
    repo = "local/matrixflow-test"
    run_id = "local-run-001"
    controller = BridgeController(
        ["worker-01", "worker-02"], repo, run_id, "local", "local-sha",
        auth_validator=lambda *args: None, port=0
    )
    port = controller.start()
    url = "ws://127.0.0.1:%d/mfrpc" % port
    errors = []
    results = {}

    def run(name, role, target=None):
        try:
            github_token = "local-worker-token-" + name + "-" + ("x" * 40)
            results[name] = run_worker_session(
                url, github_token, repo, run_id, name, role,
                target_worker=target, timeout=30
            )
        except Exception as exc:
            errors.append((name, repr(exc)))

    target = threading.Thread(target=run, args=("worker-02", "target"), daemon=True)
    source = threading.Thread(
        target=run, args=("worker-01", "source", "worker-02"), daemon=True
    )
    try:
        target.start()
        source.start()
        if not controller.ready.wait(15):
            raise AssertionError("two worker reverse links did not authenticate")
        if not controller.result.wait(30):
            raise AssertionError("controller did not receive the remote route result")
        time.sleep(0.2)
        record = controller.result_record
        assert record["source"] == "worker-01"
        assert record["bytes"] > 262000
        assert len(record["sha256"]) == 64
        print("REMOTE_TCP_ROUTE_LOCAL_INTEGRATION_PASS", record)
    finally:
        controller.close()
        source.join(10)
        target.join(10)

    assert not source.is_alive(), "source worker did not stop"
    assert not target.is_alive(), "target worker did not stop"
    assert not errors, "worker errors: " + repr(errors)
    assert results["worker-01"]["route_pass"]
    assert results["worker-02"]["service_pass"]
    print("TWO_WORKER_REVERSE_LINK_PASS", results)


if __name__ == "__main__":
    main()
