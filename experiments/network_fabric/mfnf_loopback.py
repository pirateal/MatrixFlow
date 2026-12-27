#!/usr/bin/env python3
"""MFNF loopback relay proof: four persistent worker TCP sessions + coordinator."""
import asyncio
import base64
import hashlib
import json
import time

HOST = "127.0.0.1"
WORKERS = ("worker-0", "worker-1", "worker-2", "worker-3")
PAYLOAD_BYTES = 2 * 1024 * 1024


async def send(writer, obj):
    writer.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())
    await writer.drain()


class Relay:
    def __init__(self):
        self.peers = {}
        self.registered = asyncio.Event()
        self.forwarded_bytes = 0

    async def handle(self, reader, writer):
        peer_id = None
        try:
            while line := await reader.readline():
                msg = json.loads(line)
                if msg["type"] == "register":
                    peer_id = msg["worker"]
                    if peer_id not in WORKERS or peer_id in self.peers:
                        await send(writer, {"type": "error", "reason": "invalid_or_duplicate_worker"})
                        return
                    self.peers[peer_id] = writer
                    await send(writer, {"type": "registered", "worker": peer_id})
                    if len(self.peers) == len(WORKERS):
                        self.registered.set()
                elif msg["type"] == "data":
                    target = self.peers.get(msg["to"])
                    if target is None:
                        await send(writer, {"type": "error", "reason": "target_not_connected"})
                        continue
                    payload = base64.b64decode(msg["payload"], validate=True)
                    self.forwarded_bytes += len(payload)
                    await send(target, {
                        "type": "data", "from": peer_id, "sequence": msg["sequence"],
                        "sha256": msg["sha256"], "payload": msg["payload"]
                    })
                else:
                    await send(writer, {"type": "error", "reason": "unknown_message"})
        finally:
            if peer_id and self.peers.get(peer_id) is writer:
                del self.peers[peer_id]
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass


async def worker(worker_id, port, result):
    reader, writer = await asyncio.open_connection(HOST, port, limit=PAYLOAD_BYTES * 2)
    await send(writer, {"type": "register", "worker": worker_id})
    registered = json.loads(await asyncio.wait_for(reader.readline(), 10))
    assert registered == {"type": "registered", "worker": worker_id}
    result[worker_id] = "connected"
    try:
        if worker_id == "worker-1":
            msg = json.loads(await asyncio.wait_for(reader.readline(), 20))
            assert msg["type"] == "data" and msg["from"] == "worker-0"
            payload = base64.b64decode(msg["payload"], validate=True)
            digest = hashlib.sha256(payload).hexdigest()
            assert len(payload) == PAYLOAD_BYTES
            assert digest == msg["sha256"]
            await send(writer, {
                "type": "data", "to": "worker-0", "sequence": msg["sequence"],
                "sha256": digest, "payload": base64.b64encode(b"ACK:" + digest.encode()).decode()
            })
            result["receiver_sha256"] = digest
        elif worker_id == "worker-0":
            # Wait until all four sessions are registered before the coordinator sends.
            while len(result) < len(WORKERS):
                await asyncio.sleep(0.01)
            payload = bytes((i * 31 + 7) & 0xff for i in range(PAYLOAD_BYTES))
            digest = hashlib.sha256(payload).hexdigest()
            started = time.perf_counter()
            await send(writer, {
                "type": "data", "to": "worker-1", "sequence": 1,
                "sha256": digest, "payload": base64.b64encode(payload).decode()
            })
            ack = json.loads(await asyncio.wait_for(reader.readline(), 20))
            elapsed = time.perf_counter() - started
            ack_payload = base64.b64decode(ack["payload"], validate=True)
            assert ack["type"] == "data" and ack["from"] == "worker-1"
            assert ack_payload == b"ACK:" + digest.encode()
            result.update({
                "sender_sha256": digest, "roundtrip_seconds": elapsed,
                "payload_bytes": len(payload),
                "effective_mib_s": (len(payload) / (1024 * 1024)) / elapsed
            })
    finally:
        writer.close()
        await writer.wait_closed()


async def main():
    relay = Relay()
    server = await asyncio.start_server(relay.handle, HOST, 0, limit=PAYLOAD_BYTES * 2)
    port = server.sockets[0].getsockname()[1]
    results = {}
    async with server:
        tasks = [asyncio.create_task(worker(w, port, results)) for w in WORKERS]
        await asyncio.gather(*tasks)
        server.close()
        await server.wait_closed()
    assert results["sender_sha256"] == results["receiver_sha256"]
    assert relay.forwarded_bytes >= PAYLOAD_BYTES
    print("MFNF_LOOPBACK_FOUR_WORKERS=PASS")
    print("MFNF_PERSISTENT_SESSIONS=4")
    print("MFNF_WORKER_TO_WORKER_ROUTE=worker-0->coordinator->worker-1")
    print("MFNF_SHA256_EXACT=PASS")
    print(f"MFNF_PAYLOAD_BYTES={results['payload_bytes']}")
    print(f"MFNF_RELAY_FORWARDED_BYTES={relay.forwarded_bytes}")
    print(f"MFNF_ROUNDTRIP_SECONDS={results['roundtrip_seconds']:.6f}")
    print(f"MFNF_EFFECTIVE_MIB_S={results['effective_mib_s']:.2f}")
    print("NOTE=Loopback protocol validation only; not an Internet/NAT test.")


if __name__ == "__main__":
    asyncio.run(main())
