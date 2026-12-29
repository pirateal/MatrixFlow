#!/usr/bin/env python3
"""MFVOL2 append-only logical-block tape controller.

Supports raw blocks, bounded seed/formula/residual blocks, and Stage 3C
serialized adaptive-tile blocks. Computational records use closed decoders.
"""
from __future__ import annotations

import hashlib
import os
import struct
import zlib
from pathlib import Path

from mfvol2_computational_codec import (
    FORMULA_LATTICE_V1, choose_representation, decode_candidate,
)
from mfvol2_tiled_record import encode_tiled_record, decode_tiled_record

MAGIC = b"MFVOL2\0\0"
VERSION = 2
HEADER = struct.Struct("<8sII")
RECORD = struct.Struct("<4sBBQ6I3I32s")
TRAILER = struct.Struct("<4sQ")
RECORD_MAGIC = b"MFR2"
COMMIT_MAGIC = b"CMIT"
RAW_BLOCK = 1
COMPUTED_BLOCK = 2
TILED_BLOCK = 3
MAX_BLOCK_BYTES = 256 * 1024
MAX_RECORD_BYTES = MAX_BLOCK_BYTES * 2 + 4096


def _header_bytes() -> bytes:
    version = struct.pack("<I", VERSION)
    return HEADER.pack(MAGIC, VERSION, zlib.crc32(MAGIC + version) & 0xFFFFFFFF)


class MFVOL2Controller:
    """Synchronous 6D logical-block controller with append-only generations."""

    def __init__(self, path: str | Path, create: bool = False):
        self.path = Path(path)
        self.cursor = -1
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                raise FileExistsError(self.path)
            with self.path.open("wb") as f:
                f.write(_header_bytes())
                f.flush()
                os.fsync(f.fileno())
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.scan()

    def scan(self) -> dict:
        records = []
        errors = []
        incomplete_tail = False
        valid_end = HEADER.size
        last_generation = {}
        with self.path.open("rb") as f:
            raw = f.read(HEADER.size)
            if len(raw) != HEADER.size:
                raise ValueError("MFVOL2 header is truncated")
            magic, version, crc = HEADER.unpack(raw)
            expected = zlib.crc32(MAGIC + struct.pack("<I", VERSION)) & 0xFFFFFFFF
            if (magic, version, crc) != (MAGIC, VERSION, expected):
                raise ValueError("invalid MFVOL2 header")
            while True:
                offset = f.tell()
                raw = f.read(RECORD.size)
                if not raw:
                    break
                if len(raw) != RECORD.size:
                    incomplete_tail = True
                    break
                (rec_magic, rec_version, kind, seq, *tail) = RECORD.unpack(raw)
                coords = tuple(tail[:6])
                generation, logical_len, payload_len = tail[6:9]
                digest = tail[9]
                if rec_magic != RECORD_MAGIC or rec_version != VERSION:
                    errors.append(f"record framing mismatch at offset {offset}")
                    break
                if seq != len(records):
                    errors.append(f"non-monotonic sequence at offset {offset}")
                    break
                if kind not in (RAW_BLOCK, COMPUTED_BLOCK, TILED_BLOCK):
                    errors.append(f"unknown record kind {kind} at sequence {seq}")
                    break
                if payload_len > MAX_RECORD_BYTES or logical_len > MAX_BLOCK_BYTES:
                    errors.append(f"record length exceeds limit at sequence {seq}")
                    break
                expected_generation = last_generation.get(coords, -1) + 1
                if generation != expected_generation:
                    errors.append(f"invalid generation for {coords} at sequence {seq}")
                    break
                payload_offset = f.tell()
                payload = f.read(payload_len)
                trailer_raw = f.read(TRAILER.size)
                if len(payload) != payload_len or len(trailer_raw) != TRAILER.size:
                    incomplete_tail = True
                    break
                trailer_magic, trailer_seq = TRAILER.unpack(trailer_raw)
                if trailer_magic != COMMIT_MAGIC or trailer_seq != seq:
                    errors.append(f"commit trailer mismatch at sequence {seq}")
                    break
                if hashlib.sha256(payload).digest() != digest:
                    errors.append(f"payload digest mismatch at sequence {seq}")
                    break
                if kind == RAW_BLOCK and logical_len != payload_len:
                    errors.append(f"raw block length mismatch at sequence {seq}")
                    break
                if kind == COMPUTED_BLOCK and payload_len < 11:
                    errors.append(f"computed block envelope truncated at sequence {seq}")
                    break
                if kind == TILED_BLOCK and payload_len < 39:
                    errors.append(f"tiled block envelope truncated at sequence {seq}")
                    break
                records.append({
                    "seq": seq, "kind": kind, "coords": coords,
                    "generation": generation, "logical_len": logical_len,
                    "payload_len": payload_len, "sha256": digest.hex(),
                    "offset": offset, "payload_offset": payload_offset,
                })
                last_generation[coords] = generation
                valid_end = f.tell()
        self.records = records
        self.valid_end = valid_end
        self.incomplete_tail = incomplete_tail
        self.errors = errors
        self.directory = {}
        for record in records:
            key = record["coords"]
            self.directory.setdefault(key, []).append(record)
        return {
            "record_count": len(records), "valid_end": valid_end,
            "incomplete_tail": incomplete_tail, "errors": errors,
            "logical_blocks": len(self.directory),
        }

    def recover(self, truncate_incomplete_tail: bool = False) -> dict:
        state = self.scan()
        if state["errors"]:
            raise IOError("committed volume corruption: " + "; ".join(state["errors"]))
        if truncate_incomplete_tail and state["incomplete_tail"]:
            with self.path.open("r+b") as f:
                f.truncate(state["valid_end"])
                f.flush()
                os.fsync(f.fileno())
            state = self.scan()
        return state

    @staticmethod
    def _validate_coords(coords) -> tuple[int, ...]:
        if len(coords) != 6 or any(type(v) is not int or not 0 <= v <= 0xFFFFFFFF for v in coords):
            raise ValueError("coords must contain six unsigned 32-bit integers")
        return tuple(coords)

    def write_block(
        self, coords, data: bytes, representation: str = "raw",
        seed: bytes | None = None,
    ) -> int:
        coords = self._validate_coords(coords)
        logical = bytes(data)
        if len(logical) > MAX_BLOCK_BYTES:
            raise ValueError("logical block exceeds 256 KiB")
        if representation not in ("raw", "auto", "computed", "tiled"):
            raise ValueError("representation must be raw, auto, computed, or tiled")
        kind = RAW_BLOCK
        payload = logical
        if representation == "tiled":
            payload = encode_tiled_record(logical)
            kind = TILED_BLOCK
        elif representation in ("auto", "computed"):
            if seed is None:
                if representation == "computed":
                    raise ValueError("computed representation requires an explicit 256-byte seed")
            else:
                candidate = choose_representation(logical, bytes(seed))
                if representation == "computed" or candidate["representation"] == "seed-formula-residual":
                    kind = COMPUTED_BLOCK
                    payload = candidate["payload"]
        if len(payload) > MAX_RECORD_BYTES:
            raise ValueError("encoded record exceeds configured limit")
        state = self.scan()
        if state["errors"]:
            raise IOError("cannot write to a corrupt volume")
        if state["incomplete_tail"]:
            raise IOError("recover incomplete tail before writing")
        previous = self.directory.get(coords, [])
        generation = (previous[-1]["generation"] + 1) if previous else 0
        seq = len(self.records)
        digest = hashlib.sha256(payload).digest()
        header = RECORD.pack(
            RECORD_MAGIC, VERSION, kind, seq, *coords,
            generation, len(logical), len(payload), digest,
        )
        with self.path.open("ab") as f:
            f.write(header)
            f.write(payload)
            f.write(TRAILER.pack(COMMIT_MAGIC, seq))
            f.flush()
            os.fsync(f.fileno())
        self.scan()
        return generation

    def read_block(self, coords, generation: int | None = None) -> bytes:
        coords = self._validate_coords(coords)
        versions = self.directory.get(coords, [])
        if not versions:
            raise KeyError(coords)
        if generation is None:
            record = versions[-1]
        else:
            matches = [r for r in versions if r["generation"] == generation]
            if not matches:
                raise KeyError((coords, generation))
            record = matches[-1]
        with self.path.open("rb") as f:
            f.seek(record["payload_offset"])
            payload = f.read(record["payload_len"])
        if hashlib.sha256(payload).hexdigest() != record["sha256"]:
            raise IOError("block changed after scan")
        if record["kind"] == RAW_BLOCK:
            logical = payload
        elif record["kind"] == COMPUTED_BLOCK:
            logical = decode_candidate(payload, record["logical_len"])
        elif record["kind"] == TILED_BLOCK:
            logical = decode_tiled_record(payload)
        else:
            raise IOError("unsupported record kind")
        if len(logical) != record["logical_len"]:
            raise IOError("reconstructed logical length mismatch")
        return logical

    def logical_order(self) -> list[tuple[int, ...]]:
        return sorted(self.directory)

    def rewind(self) -> None:
        self.cursor = -1

    def seek(self, coords) -> tuple[int, ...]:
        coords = self._validate_coords(coords)
        order = self.logical_order()
        try:
            self.cursor = order.index(coords)
        except ValueError as exc:
            raise KeyError(coords) from exc
        return coords

    def space_forward(self, count: int = 1):
        if type(count) is not int or count < 0:
            raise ValueError("count must be a non-negative integer")
        order = self.logical_order()
        self.cursor = min(len(order), self.cursor + count)
        return order[self.cursor] if self.cursor < len(order) else None

    def space_backward(self, count: int = 1):
        if type(count) is not int or count < 0:
            raise ValueError("count must be a non-negative integer")
        order = self.logical_order()
        self.cursor = max(-1, self.cursor - count)
        return order[self.cursor] if self.cursor >= 0 else None

    def verify(self) -> dict:
        state = self.scan()
        if state["errors"] or state["incomplete_tail"]:
            return {**state, "valid": False}
        try:
            for coords, versions in self.directory.items():
                for record in versions:
                    self.read_block(coords, record["generation"])
        except (IOError, ValueError):
            return {**state, "valid": False}
        return {**state, "valid": True}
