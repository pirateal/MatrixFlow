#!/usr/bin/env python3
"""MFVOL2 Stage 1: append-only logical-block tape controller.

Stage 1 stores raw blocks only. Computational representations are deliberately
deferred until the logical addressing, commit, navigation and recovery layer
has independent tests.
"""
from __future__ import annotations

import hashlib
import os
import struct
import zlib
from pathlib import Path

MAGIC = b"MFVOL2\0\0"
VERSION = 2
HEADER = struct.Struct("<8sII")
RECORD = struct.Struct("<4sBBQ6I3I32s")
TRAILER = struct.Struct("<4sQ")
RECORD_MAGIC = b"MFR2"
COMMIT_MAGIC = b"CMIT"
RAW_BLOCK = 1
MAX_BLOCK_BYTES = 256 * 1024
MAX_RECORD_BYTES = 512 * 1024 * 1024


def _header_bytes() -> bytes:
    version = struct.pack("<I", VERSION)
    return HEADER.pack(MAGIC, VERSION, zlib.crc32(MAGIC + version) & 0xFFFFFFFF)


class MFVOL2Controller:
    """Synchronous raw-block controller with 6D addressing and generation history."""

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
                if payload_len > MAX_RECORD_BYTES or logical_len > MAX_BLOCK_BYTES:
                    errors.append(f"record length exceeds limit at sequence {seq}")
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
                records.append({
                    "seq": seq, "kind": kind, "coords": coords,
                    "generation": generation, "logical_len": logical_len,
                    "payload_len": payload_len, "sha256": digest.hex(),
                    "offset": offset, "payload_offset": payload_offset,
                })
                valid_end = f.tell()
        self.records = records
        self.valid_end = valid_end
        self.incomplete_tail = incomplete_tail
        self.errors = errors
        self.directory = {}
        for record in records:
            if record["kind"] == RAW_BLOCK:
                key = record["coords"]
                self.directory.setdefault(key, []).append(record)
        for versions in self.directory.values():
            versions.sort(key=lambda r: r["generation"])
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

    def write_block(self, coords, data: bytes) -> int:
        coords = self._validate_coords(coords)
        payload = bytes(data)
        if len(payload) > MAX_BLOCK_BYTES:
            raise ValueError("logical block exceeds 256 KiB")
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
            RECORD_MAGIC, VERSION, RAW_BLOCK, seq, *coords,
            generation, len(payload), len(payload), digest,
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
        return payload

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
        for coords, versions in self.directory.items():
            for record in versions:
                self.read_block(coords, record["generation"])
        return {**state, "valid": True}
