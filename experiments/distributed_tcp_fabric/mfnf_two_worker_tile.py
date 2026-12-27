"""Two-worker MatrixFlow INT4 tile handoff, compute, and independent validation.

The GitHub Actions artifact store is deliberately used as a safe baseline transport.
This is not a live TCP/WAN benchmark.
"""
from __future__ import annotations
import argparse, hashlib, json, os, socket, struct, time
from pathlib import Path

from mfnf_tile_envelope import TileEnvelope, to_mf4_frame, from_mf4_frame
from mf_tcp_protocol import encode_frame, recv_frame

A = (1, 2, 3, 4)
B = (5, 6, 7, 8)
SHAPE = (2, 2, 2)

def pack_i4(values):
    out = bytearray()
    for i in range(0, len(values), 2):
        hi = values[i] & 15
        lo = values[i + 1] & 15 if i + 1 < len(values) else 0
        out.append((hi << 4) | lo)
    return bytes(out)

def unpack_i4(data, count):
    values = []
    for byte in data:
        for nibble in (byte >> 4, byte & 15):
            values.append(nibble - 16 if nibble & 8 else nibble)
    if count & 1 and (data[-1] & 15):
        raise ValueError("non-zero INT4 padding nibble")
    return values[:count]

def matmul(payload):
    vals = unpack_i4(payload, 8)
    left, right = vals[:4], vals[4:]
    return [sum(left[r*2+k] * right[k*2+c] for k in range(2))
            for r in range(2) for c in range(2)]

def produce(path):
    started = time.perf_counter()
    env = TileEnvelope(
        session_id="gha-session-001", task_id="int4-matmul-2x2",
        source_worker="worker-a", destination_worker="worker-b",
        sequence=1, tensor_id="weights-and-activations",
        tile_index=(0, 0, 0), dtype="int4", shape=SHAPE,
        payload=pack_i4(A + B))
    wire = encode_frame(to_mf4_frame(env, peer_id=1))
    Path(path).write_bytes(wire)
    print(json.dumps({"stage":"produce","wire_bytes":len(wire),
        "payload_sha256":hashlib.sha256(env.payload).hexdigest(),
        "elapsed_ms":(time.perf_counter()-started)*1000}, sort_keys=True))

def compute(source, destination):
    started = time.perf_counter()
    wire = Path(source).read_bytes()
    left, right = socket.socketpair()
    try:
        left.sendall(wire)
        frame = recv_frame(right)
    finally:
        left.close(); right.close()
    env = from_mf4_frame(frame, expected_peer_id=1)
    if env.dtype != "int4" or env.shape != SHAPE:
        raise ValueError("unexpected tile dtype or shape")
    result = matmul(env.payload)
    record = {"task_id":env.task_id, "source_worker":env.source_worker,
        "destination_worker":env.destination_worker, "sequence":env.sequence,
        "result_shape":[2,2], "result":result,
        "input_sha256":hashlib.sha256(env.payload).hexdigest(),
        "compute_ms":(time.perf_counter()-started)*1000}
    Path(destination).write_text(json.dumps(record, sort_keys=True)+"\\n")
    print(json.dumps({"stage":"compute","result":result,
        "compute_ms":record["compute_ms"]}, sort_keys=True))

def validate(source):
    record=json.loads(Path(source).read_text())
    reference=[sum(A[r*2+k]*B[k*2+c] for k in range(2))
               for r in range(2) for c in range(2)]
    if record.get("result") != reference or record.get("result_shape") != [2,2]:
        raise SystemExit(f"independent reference mismatch: got {record.get('result')}, expected {reference}")
    digest=hashlib.sha256(struct.pack("!4i", *reference)).hexdigest()
    print(json.dumps({"stage":"validate","passed":True,"result":reference,
        "reference_sha256":digest,"independent_reference":True}, sort_keys=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage", choices=("produce","compute","validate"))
    p.add_argument("--input", default="tile.mf4")
    p.add_argument("--output", default="result.json")
    a=p.parse_args()
    {"produce":lambda:produce(a.output),
     "compute":lambda:compute(a.input,a.output),
     "validate":lambda:validate(a.input)}[a.stage]()

if __name__ == "__main__":
    main()
