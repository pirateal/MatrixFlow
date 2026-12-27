#!/usr/bin/env python3
"""MHRF Phase 3D: bounded concurrent bidirectional binary relay benchmark."""
import argparse, hashlib, http.client, json, ssl, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlencode, urlsplit

CHUNK = 1024 * 1024
TOTAL_MIB = 64
LEVELS = (1, 2, 4, 8)
_local = threading.local()
_clients = []
_clients_lock = threading.Lock()

class Client:
    def __init__(self, base, secret):
        u = urlsplit(base)
        if u.scheme != "https" or not u.hostname:
            raise ValueError("relay URL must be HTTPS")
        self.prefix = u.path.rstrip("/")
        self.conn = http.client.HTTPSConnection(
            u.hostname, u.port or 443, timeout=35,
            context=ssl.create_default_context())
        self.secret = secret

    def request(self, path, data=None, headers=None, method=None, timeout=35):
        h = {"Authorization": "Bearer " + self.secret, "Connection": "keep-alive"}
        h.update(headers or {})
        self.conn.timeout = timeout
        self.conn.request(method or ("POST" if data is not None else "GET"),
                          self.prefix + path, body=data, headers=h)
        response = self.conn.getresponse()
        status = response.status
        response_headers = {k.lower(): v for k, v in response.getheaders()}
        body = response.read()
        return status, response_headers, body

    def close(self):
        self.conn.close()

def get_client(base, secret):
    client = getattr(_local, "client", None)
    if client is None:
        client = Client(base, secret)
        _local.client = client
        with _clients_lock:
            _clients.append(client)
    return client

def payload(seq, salt):
    return bytes(((i * 31 + seq * 17 + salt) & 255) for i in range(CHUNK))

def publish(c, tid, leg, sender, receiver, nonce, data):
    meta = {"id": tid, "leg": leg, "sender": sender,
            "receiver": receiver, "nonce": nonce}
    code, _, raw = c.request("/v2/publish", data, {
        "X-MHRF-Meta": json.dumps(meta), "Content-Type": "application/octet-stream"})
    if code != 201:
        raise RuntimeError("publish HTTP %d: %s" % (code, raw[:200]))
    result = json.loads(raw)
    if result.get("bytes") != len(data) or result.get("sha256") != hashlib.sha256(data).hexdigest():
        raise RuntimeError("publish manifest mismatch")

def receive(c, tid, leg, receiver, nonce):
    path = "/v2/receive?" + urlencode({
        "id": tid, "leg": leg, "receiver": receiver,
        "nonce": nonce, "wait_ms": 20000})
    code, headers, data = c.request(path, method="GET", timeout=30)
    if code != 200:
        raise RuntimeError("receive HTTP %d: %s" % (code, data[:200]))
    if int(headers.get("content-length", "-1")) != len(data):
        raise RuntimeError("received length mismatch")
    if hashlib.sha256(data).hexdigest() != headers.get("x-mhrf-sha256"):
        raise RuntimeError("received SHA-256 mismatch")
    return data

def ack(c, tid, leg, receiver, nonce):
    body = json.dumps({"id": tid, "leg": leg, "receiver": receiver, "nonce": nonce}).encode()
    code, _, raw = c.request("/v2/ack", body, {"Content-Type": "application/json"})
    if code != 200:
        raise RuntimeError("ack HTTP %d: %s" % (code, raw[:200]))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=("sender", "receiver"), required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--secret", required=True)
    p.add_argument("--nonce", required=True)
    p.add_argument("--sender-id", default="worker-x86")
    p.add_argument("--receiver-id", default="worker-arm")
    a = p.parse_args()
    summary = []
    try:
        for concurrency in LEVELS:
            started = time.monotonic()
            verified = 0
            def transfer(seq):
                c = get_client(a.base, a.secret)
                tid = hashlib.sha256(
                    (a.nonce + ":c" + str(concurrency) + ":s" + str(seq)).encode()
                ).hexdigest()
                forward = payload(seq, 11)
                reply = payload(seq, 97)
                if a.role == "sender":
                    publish(c, tid, "forward", a.sender_id, a.receiver_id, a.nonce, forward)
                    got = receive(c, tid, "reply", a.sender_id, a.nonce)
                    if got != reply:
                        raise RuntimeError("reply content mismatch")
                    ack(c, tid, "reply", a.sender_id, a.nonce)
                else:
                    got = receive(c, tid, "forward", a.receiver_id, a.nonce)
                    if got != forward:
                        raise RuntimeError("forward content mismatch")
                    ack(c, tid, "forward", a.receiver_id, a.nonce)
                    publish(c, tid, "reply", a.receiver_id, a.sender_id, a.nonce, reply)
                return len(forward)
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(transfer, seq) for seq in range(TOTAL_MIB)]
                for future in as_completed(futures):
                    verified += future.result()
            elapsed = max(time.monotonic() - started, 1e-9)
            if verified != TOTAL_MIB * 1024 * 1024:
                raise RuntimeError("total verified bytes mismatch")
            result = {
                "role": a.role,
                "concurrency": concurrency,
                "payload_mib_each_direction": TOTAL_MIB,
                "chunk_bytes": CHUNK,
                "chunks": TOTAL_MIB,
                "verified_bytes_each_direction": verified,
                "roundtrip_seconds": round(elapsed, 4),
                "upload_mib_s": round(TOTAL_MIB / elapsed, 3),
                "download_mib_s": round(TOTAL_MIB / elapsed, 3),
                "effective_mib_s": round((2 * TOTAL_MIB) / elapsed, 3),
                "persistent_https_per_thread": True,
                "sha256_verified": True,
            }
            summary.append(result)
            print("MHRF_RELAY_V4_TRANSFER " + json.dumps(result, sort_keys=True), flush=True)
        print("MHRF_RELAY_V4_PASS role=" + a.role, flush=True)
    finally:
        for client in _clients:
            client.close()

if __name__ == "__main__":
    main()
