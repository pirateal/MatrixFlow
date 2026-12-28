#!/usr/bin/env python3
"""Pack MatrixFlow two-input FP4 truth tables into nibble-packed logic images."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable

TABLE_ENTRIES = 16 * 16
TABLE_BYTES = TABLE_ENTRIES // 2

def op_nonlinear(a: int, b: int) -> int:
    return (a + b + ((a ^ b) >> 1) + 1) & 0xF

def op_xor_product(a: int, b: int) -> int:
    return ((a ^ b) ^ ((a * b) >> 2)) & 0xF

def op_add(a: int, b: int) -> int:
    return (a + b) & 0xF

def op_mul(a: int, b: int) -> int:
    return (a * b) & 0xF

def op_xor(a: int, b: int) -> int:
    return a ^ b

def op_sub(a: int, b: int) -> int:
    return (a - b) & 0xF

OPERATIONS: dict[str, Callable[[int, int], int]] = {
    "nonlinear": op_nonlinear,
    "xor_product": op_xor_product,
    "add": op_add,
    "mul": op_mul,
    "xor": op_xor,
    "sub": op_sub,
}

def make_table(op_name: str) -> list[int]:
    try:
        fn = OPERATIONS[op_name]
    except KeyError as exc:
        raise ValueError(f"unknown operation {op_name!r}; choose from {sorted(OPERATIONS)}") from exc
    values = [fn(a, b) for a in range(16) for b in range(16)]
    if len(values) != TABLE_ENTRIES or any(not 0 <= x <= 15 for x in values):
        raise ValueError(f"operation {op_name!r} did not produce 256 FP4 results")
    return values

def pack_table(values: list[int]) -> bytes:
    if len(values) != TABLE_ENTRIES:
        raise ValueError(f"expected {TABLE_ENTRIES} truth-table entries, got {len(values)}")
    packed = bytearray(TABLE_BYTES)
    for index, value in enumerate(values):
        if not 0 <= value <= 15:
            raise ValueError(f"entry {index} is outside FP4 range: {value}")
        byte_index = index // 2
        if index & 1:
            packed[byte_index] |= value << 4
        else:
            packed[byte_index] = value
    return bytes(packed)

def unpack_table(data: bytes) -> list[int]:
    if len(data) != TABLE_BYTES:
        raise ValueError(f"expected {TABLE_BYTES} bytes, got {len(data)}")
    values: list[int] = []
    for byte in data:
        values.extend((byte & 0xF, (byte >> 4) & 0xF))
    return values

def make_verilog_hex(values: list[int]) -> str:
    """Return 256 hex nibbles with table[0] in the least-significant nibble."""
    return "".join(f"{value:x}" for value in reversed(values))

def self_test() -> None:
    for name in OPERATIONS:
        original = make_table(name)
        packed = pack_table(original)
        restored = unpack_table(packed)
        assert len(packed) == 128
        assert restored == original
        assert len(make_verilog_hex(original)) == 256
    print(f"PASS: {len(OPERATIONS)} FP4 operations; {TABLE_ENTRIES} entries each; 128 bytes per table; pack/unpack exact")

def build_image(rows: int, cols: int, op_pattern: list[str], alignment: int) -> tuple[bytes, dict]:
    if rows < 1 or cols < 1:
        raise ValueError("rows and columns must both be positive")
    if alignment < 1 or alignment & (alignment - 1):
        raise ValueError("alignment must be a positive power of two")
    if not op_pattern:
        raise ValueError("at least one operation is required")
    for name in op_pattern:
        if name not in OPERATIONS:
            raise ValueError(f"unknown operation {name!r}; choose from {sorted(OPERATIONS)}")

    image = bytearray()
    tiles = []
    for tile_id in range(rows * cols):
        row, col = divmod(tile_id, cols)
        op_name = op_pattern[tile_id % len(op_pattern)]
        table = make_table(op_name)
        packed = pack_table(table)
        padding = (-len(image)) % alignment
        if padding:
            image.extend(b"\x00" * padding)
        offset = len(image)
        image.extend(packed)
        tiles.append({
            "tile_id": tile_id,
            "row": row,
            "col": col,
            "operation": op_name,
            "offset_bytes": offset,
            "size_bytes": len(packed),
            "sha256": hashlib.sha256(packed).hexdigest(),
            "verilog_parameter_hex": make_verilog_hex(table),
        })

    manifest = {
        "schema": "matrixflow-fp4-logic-image-v1",
        "grid": {"rows": rows, "cols": cols, "tiles": rows * cols},
        "addressing": "entry_index = (A << 4) | B; A and B are unsigned FP4 values",
        "packing": "two 4-bit results per byte; even entry in low nibble, odd entry in high nibble",
        "table_entries": TABLE_ENTRIES,
        "table_bytes": TABLE_BYTES,
        "alignment_bytes": alignment,
        "image_bytes": len(image),
        "image_sha256": hashlib.sha256(image).hexdigest(),
        "tiles": tiles,
    }
    return bytes(image), manifest

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--cols", type=int, default=32)
    parser.add_argument("--ops", nargs="+", default=["nonlinear", "xor_product", "add", "mul", "xor"])
    parser.add_argument("--alignment", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("fp4_logic_image.bin"))
    parser.add_argument("--manifest", type=Path, default=Path("fp4_logic_image.json"))
    parser.add_argument("--memhex", type=Path, default=None, help="optional one-byte-per-line $readmemh image")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()

    image, manifest = build_image(args.rows, args.cols, args.ops, args.alignment)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(image)
    if args.memhex is not None:
        args.memhex.parent.mkdir(parents=True, exist_ok=True)
        args.memhex.write_text("".join(f"{byte:02x}\\n" for byte in image), encoding="ascii")
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "image": str(args.output),
        "manifest": str(args.manifest),
        "memhex": str(args.memhex) if args.memhex is not None else None,
        "grid": manifest["grid"],
        "table_bytes": TABLE_BYTES,
        "image_bytes": len(image),
        "image_sha256": manifest["image_sha256"],
    }, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
