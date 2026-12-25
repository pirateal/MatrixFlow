"""Matrix-backed virtual LTO tape controller."""
from __future__ import annotations
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
import numpy as np


class TapeError(RuntimeError):
    """Base class for tape-controller errors."""


class TapeNotLoadedError(TapeError):
    pass


class TapeFullError(TapeError):
    pass


class TapeFormatError(TapeError):
    pass


class MatrixLTOTape:
    MAGIC = b"MFLTO1\0\0"

    def __init__(self, rows: int = 1024, columns: int = 1024, block_size: int = 4096):
        if rows <= 0 or columns <= 0 or block_size <= 0:
            raise ValueError("rows, columns and block_size must be positive")
        cells = rows * columns
        if cells % block_size:
            raise ValueError("rows * columns must be divisible by block_size")
        self.rows, self.columns, self.block_size = rows, columns, block_size
        self.matrix = np.zeros((rows, columns), dtype=np.uint8)
        self.capacity_blocks = cells // block_size
        self._lengths: list[int | None] = [None] * self.capacity_blocks
        self._checksums: list[str | None] = [None] * self.capacity_blocks
        self.position = 0
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def _require_loaded(self) -> None:
        if not self.loaded:
            raise TapeNotLoadedError("tape must be loaded before I/O or positioning")

    def _view(self, block: int) -> np.ndarray:
        start = block * self.block_size
        return self.matrix.reshape(-1)[start:start + self.block_size]

    def write_block(self, data: bytes | bytearray | memoryview) -> int:
        """Write one logical block at the current head and advance the head."""
        self._require_loaded()
        payload = bytes(data)
        if len(payload) > self.block_size:
            raise ValueError("payload exceeds configured block_size")
        if self.position >= self.capacity_blocks:
            raise TapeFullError("tape capacity exhausted")
        block = self.position
        view = self._view(block)
        view[:] = 0
        if payload:
            view[:len(payload)] = np.frombuffer(payload, dtype=np.uint8)
        self._lengths[block] = len(payload)
        self._checksums[block] = hashlib.sha256(payload).hexdigest()
        self.position += 1
        return block

    def read_block(self) -> bytes:
        """Read one logical block at the current head and advance the head."""
        self._require_loaded()
        if self.position >= self.capacity_blocks:
            raise EOFError("end of tape capacity")
        block = self.position
        length = self._lengths[block]
        if length is None:
            raise EOFError(f"unwritten tape block at index {block}")
        payload = self._view(block)[:length].tobytes()
        if hashlib.sha256(payload).hexdigest() != self._checksums[block]:
            raise TapeFormatError(f"checksum mismatch in block {block}")
        self.position += 1
        return payload

    def seek(self, block: int) -> None:
        self._require_loaded()
        if not isinstance(block, int) or isinstance(block, bool):
            raise TypeError("block index must be an integer")
        if block < 0 or block > self.capacity_blocks:
            raise IndexError("head position outside tape")
        self.position = block

    def rewind(self) -> None:
        self._require_loaded()
        self.position = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        """Write a byte stream as blocks; return the number of blocks written."""
        self._require_loaded()
        payload = memoryview(bytes(data))
        count = 0
        for offset in range(0, len(payload), self.block_size):
            self.write_block(payload[offset:offset + self.block_size])
            count += 1
        return count

    def read(self, blocks: int) -> bytes:
        """Read consecutive blocks, stopping at the first unwritten block."""
        self._require_loaded()
        if blocks < 0:
            raise ValueError("blocks must be non-negative")
        chunks = []
        for _ in range(blocks):
            try:
                chunks.append(self.read_block())
            except EOFError:
                break
        return b"".join(chunks)

    @property
    def written_blocks(self) -> int:
        return sum(length is not None for length in self._lengths)

    @property
    def used_bytes(self) -> int:
        return sum(length for length in self._lengths if length is not None)

    def save_image(self, path: str | os.PathLike[str]) -> None:
        """Persist matrix bytes and metadata atomically."""
        metadata = {"version": 1, "rows": self.rows, "columns": self.columns,
                    "block_size": self.block_size, "position": self.position,
                    "lengths": self._lengths, "checksums": self._checksums}
        header = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(self.MAGIC)
                stream.write(struct.pack(">Q", len(header)))
                stream.write(header)
                stream.write(self.matrix.tobytes(order="C"))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    @classmethod
    def load_image(cls, path: str | os.PathLike[str]) -> "MatrixLTOTape":
        try:
            with Path(path).open("rb") as stream:
                if stream.read(len(cls.MAGIC)) != cls.MAGIC:
                    raise TapeFormatError("not a MatrixLTO image")
                raw_size = stream.read(8)
                if len(raw_size) != 8:
                    raise TapeFormatError("truncated image header")
                header_size = struct.unpack(">Q", raw_size)[0]
                if header_size > 16 * 1024 * 1024:
                    raise TapeFormatError("unreasonable metadata size")
                metadata = json.loads(stream.read(header_size))
                if metadata.get("version") != 1:
                    raise TapeFormatError("unsupported image version")
                tape = cls(metadata["rows"], metadata["columns"], metadata["block_size"])
                expected = tape.rows * tape.columns
                raw = stream.read(expected)
                if len(raw) != expected or stream.read(1):
                    raise TapeFormatError("matrix payload length mismatch")
                tape.matrix = np.frombuffer(raw, dtype=np.uint8).copy().reshape(tape.rows, tape.columns)
                lengths, checksums = metadata["lengths"], metadata["checksums"]
                if len(lengths) != tape.capacity_blocks or len(checksums) != tape.capacity_blocks:
                    raise TapeFormatError("block metadata length mismatch")
                if any(v is not None and (not isinstance(v, int) or v < 0 or v > tape.block_size) for v in lengths):
                    raise TapeFormatError("invalid block length metadata")
                if any(v is not None and (not isinstance(v, str) or len(v) != 64) for v in checksums):
                    raise TapeFormatError("invalid checksum metadata")
                if any((a is None) != (b is None) for a, b in zip(lengths, checksums)):
                    raise TapeFormatError("inconsistent block metadata")
                tape._lengths, tape._checksums = lengths, checksums
                tape.position = metadata["position"]
                if not isinstance(tape.position, int) or not 0 <= tape.position <= tape.capacity_blocks:
                    raise TapeFormatError("invalid saved head position")
                return tape
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, TapeFormatError):
                raise
            raise TapeFormatError(f"invalid MatrixLTO image: {exc}") from exc


if __name__ == "__main__":
    tape = MatrixLTOTape()
    tape.load()
    tape.write(b"MatrixFlow MatrixLTO CPU demonstration")
    tape.rewind()
    print(tape.read(1))
    tape.unload()
