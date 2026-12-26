#!/usr/bin/env python3
"""MatrixFlow TCP coordinator: two local CPU workers, bidirectional verified messages.

This is a real TCP socket test between independent worker processes/threads on one
host. It deliberately binds to loopback only; it is not a public relay service.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import threading
import time
from typing import Any


def _send(stream: Any, obj: dict) -> None:
    stream.write(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode() + b"\n")
    stream.flush()


def _recv(stream: Any) -> dict:
    line = stream.readline()
    if not line:
        raise RuntimeError("peer closed connection")
    return json.loads(line)


class MatrixFlowCoordinator:
    def __init__(self, rounds: int = 3):
        self.rounds = rounds
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(2)
        self.address = self.listener.getsockname()
        self.error: BaseException | None = None
        self.transferred = 0

    def serve(self) -> None:
        peers = {}
        try:
            for _ in range(2):
                conn, _ = self.listener.accept()
                conn.settimeout(15)
                stream = conn.makefile("rwb")
                hello = _recv(stream)
                worker = hello.get("worker")
                if worker not in ("cpu-a", "cpu-b") or worker in peers:
                    raise RuntimeError(f"invalid/duplicate worker registration: {worker}")
                peers[worker] = (conn, stream)
            for _, stream in peers.values():
                _send(stream, {"type": "ready", "workers": sorted(peers)})
            for sequence in range(self.rounds):
                messages = {}
                for worker, (_, stream) in peers.items():
                    msg = _recv(stream)
                    if msg.get("sequence") != sequence:
                        raise RuntimeError(f"{worker}: sequence mismatch")
                    payload = msg.get("payload")
                    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
                    if hashlib.sha256(raw).hexdigest() != msg.get("sha256"):
                        raise RuntimeError(f"{worker}: checksum mismatch")
                    messages[worker] = msg
                for worker, (_, stream) in peers.items():
                    other = "cpu-b" if worker == "cpu-a" else "cpu-a"
                    _send(stream, {"type": "message", "from": other, **messages[other]})
                    self.transferred += len(json.dumps(messages[other]).encode())
            for _, stream in peers.values():
                _send(stream, {"type": "complete", "rounds": self.rounds})
        except BaseException as exc:
            self.error = exc
        finally:
            for conn, stream in peers.values():
                try:
                    stream.close()
                    conn.close()
                except OSError:
                    pass
            self.listener.close()


def _worker(name: str, address: tuple[str, int], rounds: int, results: dict) -> None:
    with socket.create_connection(address, timeout=15) as conn:
        conn.settimeout(15)
        stream = conn.makefile("rwb")
        _send(stream, {"type": "hello", "worker": name})
        ready = _recv(stream)
        assert ready["type"] == "ready"
        received = []
        for sequence in range(rounds):
            # Small deterministic FP4-like matrix tile, represented as integer nodes.
            payload = {
                "matrixflow": "MF-TILE-v1",
                "worker": name,
                "sequence": sequence,
                "shape": [4, 4],
                "fp4_nodes": [((i * 3 + sequence + (0 if name == "cpu-a" else 7)) % 16)
                              for i in range(16)],
            }
            raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            _send(stream, {
                "sequence": sequence,
                "payload": payload,
                "sha256": hashlib.sha256(raw).hexdigest(),
            })
            reply = _recv(stream)
            assert reply["type"] == "message" and reply["sequence"] == sequence
            assert reply["from"] != name
            assert len(reply["payload"]["fp4_nodes"]) == 16
            received.append(reply)
        complete = _recv(stream)
        assert complete == {"type": "complete", "rounds": rounds}
        results[name] = {
            "received_messages": len(received),
            "peer": received[0]["from"],
            "all_tiles_16_nodes": all(len(x["payload"]["fp4_nodes"]) == 16 for x in received),
        }
        stream.close()


def run_self_test(rounds: int = 3) -> dict:
    coordinator = MatrixFlowCoordinator(rounds)
    server = threading.Thread(target=coordinator.serve, daemon=True)
    server.start()
    results = {}
    errors = []
    workers = [
        threading.Thread(target=lambda n=n: _worker(n, coordinator.address, rounds, results),
                         daemon=True)
        for n in ("cpu-a", "cpu-b")
    ]
    started = time.perf_counter()
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)
        if worker.is_alive():
            errors.append("worker timed out")
    server.join(timeout=30)
    if server.is_alive():
        errors.append("coordinator timed out")
    if coordinator.error:
        errors.append(repr(coordinator.error))
    if len(results) != 2:
        errors.append(f"only {len(results)} workers completed")
    if errors:
        raise RuntimeError("; ".join(errors))
    return {
        "status": "passed",
        "transport": "TCP loopback",
        "workers": 2,
        "rounds_each_direction": rounds,
        "messages_delivered": rounds * 2,
        "matrix_tile_shape": [4, 4],
        "fp4_node_values": "0..15",
        "serialized_bytes_relayed": coordinator.transferred,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "worker_results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100:
        parser.error("--rounds must be between 1 and 100")
    print(json.dumps(run_self_test(args.rounds), indent=2))


if __name__ == "__main__":
    main()
