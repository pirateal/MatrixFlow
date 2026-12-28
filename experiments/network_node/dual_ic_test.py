#!/usr/bin/env python3
"""Short deterministic regression test for the Dual-IC wire protocol."""
import hashlib
import socket
import threading
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dual_ic import Client, Server, transform


def main():
    server = Server(("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = Client("127.0.0.1", server.server_address[1])
    try:
        hello, _ = client.call("HELLO")
        assert hello["op"] == "HELLO_ACK"
        caps, _ = client.call("CAPS")
        assert caps["fp4_values"] == 16
        assert "nonlinear" in caps["operations"]

        payload = bytes((i * 11 + 2) & 15 for i in range(4096))
        tile_id = "regression-tile"
        ack, _ = client.call("TILE", payload, tile_id=tile_id)
        assert ack["sha256"] == hashlib.sha256(payload).hexdigest()

        for operation in ("identity", "xor5", "add3", "nonlinear"):
            meta, result = client.call("EXEC", tile_id=tile_id,
                                       operation=operation)
            expected = transform(payload, operation)
            assert meta["op"] == "RESULT"
            assert result == expected
            assert meta["sha256"] == hashlib.sha256(expected).hexdigest()

        feedback, returned = client.call("FEEDBACK", payload,
                                         operation="nonlinear")
        assert feedback["op"] == "FEEDBACK_ACK"
        assert returned == transform(payload, "nonlinear")

        # Independent concurrent connections prove the threaded service path.
        def worker(index):
            c = Client("127.0.0.1", server.server_address[1])
            try:
                data = bytes([(index + j) & 15 for j in range(1024)])
                _, body = c.call("FEEDBACK", data, operation="xor5")
                assert body == transform(data, "xor5")
                return hashlib.sha256(body).hexdigest()
            finally:
                c.close()

        results = []
        errors = []
        def run_worker(i):
            try:
                results.append(worker(i))
            except Exception as exc:
                errors.append(exc)
        workers = [threading.Thread(target=run_worker, args=(i,)) for i in range(4)]
        for w in workers: w.start()
        for w in workers: w.join(timeout=15)
        assert all(not w.is_alive() for w in workers), "worker thread timeout"
        assert not errors, repr(errors)
        assert len(results) == 4
        print("DUAL_IC_PROTOCOL_PASS", {
            "payload_bytes": len(payload),
            "operations": ["identity", "xor5", "add3", "nonlinear"],
            "concurrent_clients": len(results),
            "sha256": hashlib.sha256(payload).hexdigest()
        })
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
