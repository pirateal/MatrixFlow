#!/usr/bin/env python3
"""Minimal append-only MatrixFlow multidimensional tape-volume prototype."""
from __future__ import annotations
import hashlib
import os
import struct
import zlib
from pathlib import Path

MAGIC = b"MFVOL1\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sII")
RECORD = struct.Struct("<4sQ6IBI32s")
TRAILER = struct.Struct("<4sQ")
RECORD_MAGIC = b"MFR1"
COMMIT_MAGIC = b"CMIT"
MAX_RECORD_BYTES = 512 * 1024 * 1024

def _header_bytes() -> bytes:
    version_bytes = struct.pack("<I", VERSION)
    checksum = zlib.crc32(MAGIC + version_bytes) & 0xFFFFFFFF
    return HEADER.pack(MAGIC, VERSION, checksum)

class TapeVolume:
    """Append-only record stream with six-dimensional addresses and commit trailers."""
    def __init__(self, path: str | Path, create: bool = False):
        self.path = Path(path)
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                raise FileExistsError(self.path)
            with self.path.open("wb") as handle:
                handle.write(_header_bytes())
                handle.flush()
                os.fsync(handle.fileno())
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.scan()

    def scan(self) -> dict:
        records, errors = [], []
        incomplete_tail = False
        valid_end = 0
        with self.path.open("rb") as handle:
            header = handle.read(HEADER.size)
            if len(header) != HEADER.size:
                raise ValueError("volume header is truncated")
            magic, version, checksum = HEADER.unpack(header)
            expected = zlib.crc32(MAGIC + struct.pack("<I", VERSION)) & 0xFFFFFFFF
            if magic != MAGIC or version != VERSION or checksum != expected:
                raise ValueError("volume header is invalid")
            valid_end = HEADER.size
            while True:
                offset = handle.tell()
                raw = handle.read(RECORD.size)
                if not raw:
                    break
                if len(raw) != RECORD.size:
                    incomplete_tail = True
                    break
                rec_magic, seq, x, y, z, t, p, c, kind, length, digest = RECORD.unpack(raw)
                if rec_magic != RECORD_MAGIC:
                    errors.append("record magic mismatch at offset %d" % offset)
                    break
                if length > MAX_RECORD_BYTES:
                    errors.append("record length exceeds limit at sequence %d" % seq)
                    break
                payload_offset = handle.tell()
                payload = handle.read(length)
                trailer_raw = handle.read(TRAILER.size)
                if len(payload) != length or len(trailer_raw) != TRAILER.size:
                    incomplete_tail = True
                    break
                trailer_magic, trailer_seq = TRAILER.unpack(trailer_raw)
                if trailer_magic != COMMIT_MAGIC or trailer_seq != seq:
                    errors.append("commit trailer mismatch at sequence %d" % seq)
                    break
                if hashlib.sha256(payload).digest() != digest:
                    errors.append("payload digest mismatch at sequence %d" % seq)
                    break
                records.append({
                    "seq": seq, "coords": [x, y, z, t, p, c], "kind": kind,
                    "length": length, "sha256": digest.hex(), "offset": offset,
                    "payload_offset": payload_offset,
                })
                valid_end = handle.tell()
        self.records, self.valid_end = records, valid_end
        self.incomplete_tail, self.errors = incomplete_tail, errors
        return {
            "record_count": len(records), "valid_end": valid_end,
            "incomplete_tail": incomplete_tail, "errors": errors, "records": records,
        }

    def recover(self, truncate_incomplete_tail: bool = False) -> dict:
        state = self.scan()
        if state["errors"]:
            raise IOError("volume contains committed-record corruption: " + "; ".join(state["errors"]))
        if truncate_incomplete_tail and state["incomplete_tail"]:
            with self.path.open("r+b") as handle:
                handle.truncate(state["valid_end"])
                handle.flush()
                os.fsync(handle.fileno())
            state = self.scan()
        return state

    def append(self, coords: tuple[int, int, int, int, int, int], kind: int, payload: bytes) -> int:
        state = self.scan()
        if state["errors"]:
            raise IOError("cannot append to a corrupt volume")
        if state["incomplete_tail"]:
            raise IOError("recover/truncate incomplete tail before appending")
        if len(coords) != 6 or any(type(v) is not int or not 0 <= v <= 0xFFFFFFFF for v in coords):
            raise ValueError("coords must contain six unsigned 32-bit integers")
        if type(kind) is not int or not 0 <= kind <= 255:
            raise ValueError("kind must be an unsigned byte")
        payload = bytes(payload)
        if len(payload) > MAX_RECORD_BYTES:
            raise ValueError("payload exceeds record limit")
        seq = len(state["records"])
        digest = hashlib.sha256(payload).digest()
        packed = RECORD.pack(RECORD_MAGIC, seq, *coords, kind, len(payload), digest)
        with self.path.open("ab") as handle:
            handle.write(packed)
            handle.write(payload)
            handle.write(TRAILER.pack(COMMIT_MAGIC, seq))
            handle.flush()
            os.fsync(handle.fileno())
        self.scan()
        return seq

    def read_record(self, record: dict) -> bytes:
        with self.path.open("rb") as handle:
            handle.seek(record["payload_offset"])
            payload = handle.read(record["length"])
        if hashlib.sha256(payload).hexdigest() != record["sha256"]:
            raise IOError("record changed after volume scan")
        return payload

    def read_kind(self, kind: int) -> list[tuple[dict, bytes]]:
        return [(r, self.read_record(r)) for r in self.records if r["kind"] == kind]

    def reverse_read(self) -> list[tuple[dict, bytes]]:
        return [(r, self.read_record(r)) for r in reversed(self.records)]
