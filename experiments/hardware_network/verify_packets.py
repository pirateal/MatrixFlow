#!/usr/bin/env python3
"""Verify packets emitted by five independent MatrixFlow RTL simulations."""
import argparse
from pathlib import Path

NODES = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inbound", default="inbound")
    ap.add_argument("--local-role", required=True, choices=NODES)
    args = ap.parse_args()
    root = Path(args.inbound)
    seen = {}
    for role, node_id in NODES.items():
        candidates = list(root.glob(f"mf-hw-{role}/*.hex"))
        if len(candidates) != 1:
            raise SystemExit(f"EXPECTED_ONE_PACKET role={role} found={len(candidates)}")
        raw = candidates[0].read_text().strip().splitlines()
        if len(raw) != 1:
            raise SystemExit(f"EXPECTED_ONE_PACKET_LINE role={role}")
        packet = int(raw[0], 16)
        magic = (packet >> 24) & 0xff
        src = (packet >> 20) & 0xf
        dst = (packet >> 16) & 0xf
        opcode = (packet >> 12) & 0xf
        result = (packet >> 8) & 0xf
        checksum = (packet >> 4) & 0xf
        seq = packet & 0xf
        expected = 0xA ^ 0x5 ^ src ^ dst ^ opcode ^ result ^ seq
        if magic != 0xA5 or src != node_id or dst != 0xF or checksum != expected:
            raise SystemExit(f"INVALID_PACKET role={role} packet={packet:08x}")
        seen[role] = packet
        print(f"RX role={args.local_role} from={role} packet={packet:08x} checksum=OK")
    if len(seen) != 5:
        raise SystemExit("FIVE_NODE_PACKET_SET_INCOMPLETE")
    print(f"FIVE_NODE_RTL_PACKET_EXCHANGE=PASS receiver={args.local_role} packets={len(seen)}")
if __name__ == "__main__":
    main()
