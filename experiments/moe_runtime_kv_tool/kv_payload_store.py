"""Bounded, byte-backed KV page storage layered over the metadata allocator.

The tier field remains a placement model. This module stores actual fixed-size
page payloads in bounded memory or a local file-backed mmap; it does not claim
to perform NVMe, RDMA, CXL, or distributed transfers.
"""
from __future__ import annotations

import mmap
import os
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

from moe_runtime import (
    CacheCapacityError,
    CacheTier,
    PagedKVCache,
)


class KVPayloadCapacityError(RuntimeError):
    """The bounded physical backing store cannot hold another page."""


class KVPagePayloadStore:
    """Fixed-slot page backing store using memory bytearrays or a local mmap."""

    def __init__(
        self,
        *,
        page_bytes: int,
        max_pages: int,
        backing: str = "memory",
        path: str | Path | None = None,
    ) -> None:
        if page_bytes <= 0 or max_pages <= 0:
            raise ValueError("page_bytes and max_pages must be positive")
        if backing not in ("memory", "file"):
            raise ValueError("backing must be 'memory' or 'file'")
        if backing == "memory" and path is not None:
            raise ValueError("path is only valid for file-backed storage")
        self.page_bytes = int(page_bytes)
        self.max_pages = int(max_pages)
        self.backing = backing
        self.path = Path(path) if path is not None else None
        self._page_to_slot: dict[int, int] = {}
        self._free_slots = list(reversed(range(self.max_pages)))
        self._memory_pages: dict[int, bytearray] = {}
        self._file = None
        self._mapping = None
        self._closed = False
        self.bytes_written = 0
        self.bytes_read = 0

        if self.backing == "file":
            if self.path is None:
                self._file = tempfile.TemporaryFile(mode="w+b")
            else:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._file = self.path.open("w+b")
            self._file.truncate(self.page_bytes * self.max_pages)
            self._file.flush()
            self._mapping = mmap.mmap(
                self._file.fileno(), self.page_bytes * self.max_pages
            )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("KV page payload store is closed")

    def _slot(self, page_id: int) -> int:
        self._check_open()
        try:
            return self._page_to_slot[page_id]
        except KeyError as exc:
            raise KeyError(f"payload page is not allocated: {page_id}") from exc

    @property
    def allocated_page_ids(self) -> list[int]:
        self._check_open()
        return sorted(self._page_to_slot)

    def allocate_page(self, page_id: int) -> None:
        self._check_open()
        if page_id in self._page_to_slot:
            raise ValueError(f"payload page already allocated: {page_id}")
        if not self._free_slots:
            raise KVPayloadCapacityError(
                f"payload backing is full ({self.max_pages} pages)"
            )
        slot = self._free_slots.pop()
        self._page_to_slot[page_id] = slot
        if self.backing == "memory":
            self._memory_pages[page_id] = bytearray(self.page_bytes)
        else:
            start = slot * self.page_bytes
            self._mapping[start:start + self.page_bytes] = bytes(self.page_bytes)

    def write(self, page_id: int, offset: int, payload: bytes | bytearray | memoryview) -> None:
        slot = self._slot(page_id)
        data = bytes(payload)
        if offset < 0 or offset + len(data) > self.page_bytes:
            raise ValueError(
                f"write [{offset}, {offset + len(data)}) outside {self.page_bytes}-byte page"
            )
        if self.backing == "memory":
            self._memory_pages[page_id][offset:offset + len(data)] = data
        else:
            start = slot * self.page_bytes + offset
            self._mapping[start:start + len(data)] = data
        self.bytes_written += len(data)

    def read(self, page_id: int, offset: int = 0, length: int | None = None) -> bytes:
        slot = self._slot(page_id)
        count = self.page_bytes - offset if length is None else length
        if offset < 0 or count < 0 or offset + count > self.page_bytes:
            raise ValueError(
                f"read [{offset}, {offset + count}) outside {self.page_bytes}-byte page"
            )
        if self.backing == "memory":
            result = bytes(self._memory_pages[page_id][offset:offset + count])
        else:
            start = slot * self.page_bytes + offset
            result = self._mapping[start:start + count]
        self.bytes_read += len(result)
        return result

    def copy_page(self, source_page_id: int, destination_page_id: int, length: int) -> None:
        if length < 0 or length > self.page_bytes:
            raise ValueError("page copy length outside page bounds")
        data = self.read(source_page_id, 0, length)
        self.allocate_page(destination_page_id)
        self.write(destination_page_id, 0, data)

    def release_page(self, page_id: int) -> None:
        slot = self._slot(page_id)
        if self.backing == "memory":
            del self._memory_pages[page_id]
        else:
            start = slot * self.page_bytes
            self._mapping[start:start + self.page_bytes] = bytes(self.page_bytes)
        del self._page_to_slot[page_id]
        self._free_slots.append(slot)

    def stats(self) -> dict:
        self._check_open()
        allocated = len(self._page_to_slot)
        return {
            "backing": self.backing,
            "page_bytes": self.page_bytes,
            "max_pages": self.max_pages,
            "allocated_pages": allocated,
            "allocated_page_ids": self.allocated_page_ids,
            "physical_capacity_bytes": self.page_bytes * self.max_pages,
            "physical_allocated_bytes": self.page_bytes * allocated,
            "free_capacity_bytes": self.page_bytes * (self.max_pages - allocated),
            "bytes_written": self.bytes_written,
            "bytes_read": self.bytes_read,
            "path": str(self.path) if self.path is not None else None,
        }

    def close(self) -> None:
        if self._closed:
            return
        if self._mapping is not None:
            self._mapping.flush()
            self._mapping.close()
            self._mapping = None
        if self._file is not None:
            self._file.close()
            self._file = None
        self._memory_pages.clear()
        self._page_to_slot.clear()
        self._free_slots.clear()
        self._closed = True

    def __enter__(self) -> "KVPagePayloadStore":
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class PagedKVPayloadCache:
    """KV page allocator plus byte-exact per-token payload storage.

    The allocator owns logical sequence/page references and simulated tier
    placement. The payload store owns actual bounded page bytes. Copy-on-write
    and partial-prefix copies duplicate the live payload bytes as well as the
    metadata, so forks remain independently writable.
    """

    def __init__(
        self,
        *,
        kv_bytes_per_token: int,
        page_tokens: int = 16,
        max_pages: int = 64,
        backing: str = "memory",
        path: str | Path | None = None,
    ) -> None:
        if kv_bytes_per_token <= 0 or page_tokens <= 0 or max_pages <= 0:
            raise ValueError("KV bytes/token, page_tokens and max_pages must be positive")
        page_bytes = int(kv_bytes_per_token) * int(page_tokens)
        self.kv_bytes_per_token = int(kv_bytes_per_token)
        self.page_tokens = int(page_tokens)
        self.cache = PagedKVCache(
            kv_bytes_per_token=self.kv_bytes_per_token,
            page_tokens=self.page_tokens,
            tier_capacities={
                CacheTier.LOCAL: page_bytes * max_pages,
                CacheTier.HOST: 0,
                CacheTier.NVME: 0,
                CacheTier.REMOTE: 0,
            },
        )
        self.payloads = KVPagePayloadStore(
            page_bytes=page_bytes,
            max_pages=max_pages,
            backing=backing,
            path=path,
        )

    def create_sequence(self, sequence_id: str) -> None:
        self.cache.create_sequence(sequence_id)

    def _ensure_existing_pages(self, page_ids: Iterable[int]) -> None:
        for page_id in page_ids:
            if page_id not in self.payloads.allocated_page_ids:
                self.payloads.allocate_page(page_id)

    def append(self, sequence_id: str, token_payloads: Sequence[bytes]) -> None:
        if sequence_id not in self.cache.sequences:
            raise KeyError(sequence_id)
        payloads = [bytes(item) for item in token_payloads]
        if any(len(item) != self.kv_bytes_per_token for item in payloads):
            raise ValueError(
                f"each token payload must be exactly {self.kv_bytes_per_token} bytes"
            )
        if not payloads:
            return

        previous_page_ids = list(self.cache.sequences[sequence_id])
        previous_tokens = self.cache.sequence_tokens[sequence_id]
        previous_pages = {
            page_id: self.cache.pages[page_id].token_count
            for page_id in previous_page_ids
        }
        self.cache.append(sequence_id, len(payloads))
        current_page_ids = list(self.cache.sequences[sequence_id])

        # If append triggered copy-on-write on the old partial tail, copy the
        # already-written portion into the replacement physical page.
        for index, old_page_id in enumerate(previous_page_ids):
            new_page_id = current_page_ids[index]
            if new_page_id != old_page_id:
                self.payloads.copy_page(
                    old_page_id,
                    new_page_id,
                    previous_pages[old_page_id] * self.kv_bytes_per_token,
                )

        self._ensure_existing_pages(current_page_ids)
        for payload_index, payload in enumerate(payloads):
            logical_position = previous_tokens + payload_index
            page_index, token_slot = divmod(logical_position, self.page_tokens)
            page_id = current_page_ids[page_index]
            self.payloads.write(
                page_id,
                token_slot * self.kv_bytes_per_token,
                payload,
            )

    def fork_prefix(
        self,
        source_id: str,
        child_id: str,
        prefix_tokens: int | None = None,
    ) -> None:
        if source_id not in self.cache.sequences:
            raise KeyError(source_id)
        source_page_ids = list(self.cache.sequences[source_id])
        source_tokens = self.cache.sequence_tokens[source_id]
        count = source_tokens if prefix_tokens is None else prefix_tokens
        self.cache.fork_prefix(source_id, child_id, prefix_tokens)
        child_page_ids = list(self.cache.sequences[child_id])
        remaining = count
        for source_page_id, child_page_id in zip(source_page_ids, child_page_ids):
            child_page = self.cache.pages[child_page_id]
            if child_page_id != source_page_id:
                copy_bytes = child_page.token_count * self.kv_bytes_per_token
                self.payloads.copy_page(
                    source_page_id,
                    child_page_id,
                    copy_bytes,
                )
            remaining -= child_page.token_count
            if remaining <= 0:
                break

    def read_token(self, sequence_id: str, token_index: int) -> bytes:
        if sequence_id not in self.cache.sequences:
            raise KeyError(sequence_id)
        if not 0 <= token_index < self.cache.sequence_tokens[sequence_id]:
            raise IndexError("token_index outside sequence")
        page_index, token_slot = divmod(token_index, self.page_tokens)
        page_id = self.cache.sequences[sequence_id][page_index]
        return self.payloads.read(
            page_id,
            token_slot * self.kv_bytes_per_token,
            self.kv_bytes_per_token,
        )

    def read_sequence(self, sequence_id: str) -> bytes:
        if sequence_id not in self.cache.sequences:
            raise KeyError(sequence_id)
        return b"".join(
            self.read_token(sequence_id, token_index)
            for token_index in range(self.cache.sequence_tokens[sequence_id])
        )

    def move_page(self, page_id: int, destination: CacheTier) -> None:
        self.cache.move_page(page_id, destination)

    def release(self, sequence_id: str) -> None:
        if sequence_id not in self.cache.sequences:
            raise KeyError(sequence_id)
        self.cache.release(sequence_id)
        live_pages = set(self.cache.pages)
        for page_id in list(self.payloads.allocated_page_ids):
            if page_id not in live_pages:
                self.payloads.release_page(page_id)

    def stats(self) -> dict:
        allocator = self.cache.stats()
        payload = self.payloads.stats()
        return {
            "allocator": allocator,
            "payload_store": payload,
            "logical_payload_bytes": (
                allocator["logical_tokens"] * self.kv_bytes_per_token
            ),
            "payload_roundtrip_capacity_bytes": payload["physical_allocated_bytes"],
            "payload_internal_fragmentation_bytes": (
                payload["physical_allocated_bytes"]
                - allocator["logical_tokens"] * self.kv_bytes_per_token
            ),
        }

    def close(self) -> None:
        self.payloads.close()

    def __enter__(self) -> "PagedKVPayloadCache":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

class KVPageDiskStore:
    """Bounded fixed-slot file store using explicit read/write/flush operations.

    This is ordinary filesystem I/O. The file may be backed by a runner's
    temporary filesystem; the class makes no claim about the underlying SSD,
    NVMe device, durability domain, or physical media.
    """

    def __init__(
        self,
        *,
        page_bytes: int,
        max_pages: int,
        path: str | Path | None = None,
    ) -> None:
        if page_bytes <= 0 or max_pages < 0:
            raise ValueError("page_bytes must be positive and max_pages non-negative")
        self.page_bytes = int(page_bytes)
        self.max_pages = int(max_pages)
        self.path = Path(path) if path is not None else None
        self._page_to_slot: dict[int, int] = {}
        self._free_slots = list(reversed(range(self.max_pages)))
        self._closed = False
        self.bytes_written = 0
        self.bytes_read = 0
        self.initialization_bytes = 0
        self.sync_count = 0
        if self.path is None:
            self._file = tempfile.TemporaryFile(mode="w+b")
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("w+b")
        self._file.truncate(self.page_bytes * self.max_pages)
        self._file.flush()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("KV disk page store is closed")

    @property
    def allocated_page_ids(self) -> list[int]:
        self._check_open()
        return sorted(self._page_to_slot)

    def _slot(self, page_id: int) -> int:
        self._check_open()
        try:
            return self._page_to_slot[page_id]
        except KeyError as exc:
            raise KeyError(f"disk payload page is not allocated: {page_id}") from exc

    def allocate_page(self, page_id: int) -> None:
        self._check_open()
        if page_id in self._page_to_slot:
            raise ValueError(f"disk payload page already allocated: {page_id}")
        if not self._free_slots:
            raise KVPayloadCapacityError(
                f"disk payload backing is full ({self.max_pages} pages)"
            )
        slot = self._free_slots.pop()
        self._page_to_slot[page_id] = slot
        start = slot * self.page_bytes
        self._file.seek(start)
        written = self._file.write(bytes(self.page_bytes))
        if written != self.page_bytes:
            del self._page_to_slot[page_id]
            self._free_slots.append(slot)
            raise OSError("short write while initializing disk payload page")
        self.initialization_bytes += written

    def write(
        self,
        page_id: int,
        offset: int,
        payload: bytes | bytearray | memoryview,
    ) -> None:
        slot = self._slot(page_id)
        data = bytes(payload)
        if offset < 0 or offset + len(data) > self.page_bytes:
            raise ValueError(
                f"write [{offset}, {offset + len(data)}) outside {self.page_bytes}-byte page"
            )
        self._file.seek(slot * self.page_bytes + offset)
        written = self._file.write(data)
        if written != len(data):
            raise OSError("short write to disk payload page")
        self.bytes_written += written

    def read(self, page_id: int, offset: int = 0, length: int | None = None) -> bytes:
        slot = self._slot(page_id)
        count = self.page_bytes - offset if length is None else length
        if offset < 0 or count < 0 or offset + count > self.page_bytes:
            raise ValueError(
                f"read [{offset}, {offset + count}) outside {self.page_bytes}-byte page"
            )
        self._file.seek(slot * self.page_bytes + offset)
        data = self._file.read(count)
        if len(data) != count:
            raise OSError(f"short read from disk payload page: expected {count}, got {len(data)}")
        self.bytes_read += len(data)
        return data

    def flush_page(self, page_id: int) -> None:
        self._slot(page_id)
        self._file.flush()
        os.fsync(self._file.fileno())
        self.sync_count += 1

    def release_page(self, page_id: int) -> None:
        slot = self._slot(page_id)
        del self._page_to_slot[page_id]
        self._free_slots.append(slot)

    def stats(self) -> dict:
        self._check_open()
        allocated = len(self._page_to_slot)
        return {
            "backing": "filesystem_file_io",
            "page_bytes": self.page_bytes,
            "max_pages": self.max_pages,
            "allocated_pages": allocated,
            "allocated_page_ids": self.allocated_page_ids,
            "physical_capacity_bytes": self.page_bytes * self.max_pages,
            "physical_allocated_bytes": self.page_bytes * allocated,
            "bytes_written": self.bytes_written,
            "bytes_read": self.bytes_read,
            "initialization_bytes": self.initialization_bytes,
            "fsync_count": self.sync_count,
            "path": str(self.path) if self.path is not None else None,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._file.flush()
        self._file.close()
        self._page_to_slot.clear()
        self._free_slots.clear()
        self._closed = True

    def __enter__(self) -> "KVPageDiskStore":
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class TieredPagedKVPayloadCache:
    """Paged KV cache with real HOST-memory <-> filesystem-page transfers.

    HOST pages are resident bytearrays. NVME pages use explicit file seek,
    read, write and fsync calls. On CPU runners HOST means process/host RAM;
    NVME means a file on the runner filesystem, not a verified physical NVMe.
    LOCAL/REMOTE are intentionally unsupported in this first two-tier backend.
    """

    def __init__(
        self,
        *,
        kv_bytes_per_token: int,
        page_tokens: int = 16,
        host_pages: int = 4,
        nvme_pages: int = 16,
        disk_path: str | Path | None = None,
    ) -> None:
        if kv_bytes_per_token <= 0 or page_tokens <= 0:
            raise ValueError("KV bytes/token and page_tokens must be positive")
        if host_pages < 0 or nvme_pages < 0 or host_pages + nvme_pages <= 0:
            raise ValueError("host_pages and nvme_pages must be non-negative and nonzero in total")
        self.kv_bytes_per_token = int(kv_bytes_per_token)
        self.page_tokens = int(page_tokens)
        self.page_bytes = self.kv_bytes_per_token * self.page_tokens
        self.cache = PagedKVCache(
            kv_bytes_per_token=self.kv_bytes_per_token,
            page_tokens=self.page_tokens,
            tier_capacities={
                CacheTier.LOCAL: 0,
                CacheTier.HOST: self.page_bytes * int(host_pages),
                CacheTier.NVME: self.page_bytes * int(nvme_pages),
                CacheTier.REMOTE: 0,
            },
        )
        self.host_pages = KVPagePayloadStore(
            page_bytes=self.page_bytes,
            max_pages=max(1, int(host_pages)),
            backing="memory",
        )
        self.disk_pages = KVPageDiskStore(
            page_bytes=self.page_bytes,
            max_pages=int(nvme_pages),
            path=disk_path,
        )
        self._page_tier: dict[int, CacheTier] = {}
        self._closed = False
        self.transfer_counts = {"host_to_nvme": 0, "nvme_to_host": 0}
        self.transfer_bytes = {"host_to_nvme": 0, "nvme_to_host": 0}

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("tiered KV payload cache is closed")

    def _store(self, tier: CacheTier):
        if tier == CacheTier.HOST:
            return self.host_pages
        if tier == CacheTier.NVME:
            return self.disk_pages
        raise ValueError(f"tier {tier.name} is not supported by the two-tier payload backend")

    def _ensure_page_storage(self, page_id: int) -> None:
        self._check_open()
        if page_id in self._page_tier:
            return
        tier = self.cache.pages[page_id].tier
        self._store(tier).allocate_page(page_id)
        self._page_tier[page_id] = tier

    def _read_page(self, page_id: int, offset: int = 0, length: int | None = None) -> bytes:
        tier = self._page_tier[page_id]
        return self._store(tier).read(page_id, offset, length)

    def _write_page(
        self,
        page_id: int,
        offset: int,
        payload: bytes | bytearray | memoryview,
    ) -> None:
        tier = self._page_tier[page_id]
        self._store(tier).write(page_id, offset, payload)

    def _copy_page_prefix(self, source_page_id: int, destination_page_id: int, length: int) -> None:
        if length < 0 or length > self.page_bytes:
            raise ValueError("page copy length outside page bounds")
        self._ensure_page_storage(destination_page_id)
        data = self._read_page(source_page_id, 0, length)
        self._write_page(destination_page_id, 0, data)
        if self._page_tier[destination_page_id] == CacheTier.NVME:
            self.disk_pages.flush_page(destination_page_id)

    def create_sequence(self, sequence_id: str) -> None:
        self._check_open()
        self.cache.create_sequence(sequence_id)

    def append(self, sequence_id: str, token_payloads: Sequence[bytes]) -> None:
        self._check_open()
        if sequence_id not in self.cache.sequences:
            raise KeyError(sequence_id)
        payloads = [bytes(item) for item in token_payloads]
        if any(len(item) != self.kv_bytes_per_token for item in payloads):
            raise ValueError(
                f"each token payload must be exactly {self.kv_bytes_per_token} bytes"
            )
        if not payloads:
            return
        old_page_ids = list(self.cache.sequences[sequence_id])
        previous_tokens = self.cache.sequence_tokens[sequence_id]
        old_token_counts = {
            page_id: self.cache.pages[page_id].token_count for page_id in old_page_ids
        }
        self.cache.append(sequence_id, len(payloads))
        new_page_ids = list(self.cache.sequences[sequence_id])
        for index, old_page_id in enumerate(old_page_ids):
            new_page_id = new_page_ids[index]
            if new_page_id != old_page_id:
                self._copy_page_prefix(
                    old_page_id,
                    new_page_id,
                    old_token_counts[old_page_id] * self.kv_bytes_per_token,
                )
        for page_id in new_page_ids:
            self._ensure_page_storage(page_id)
        touched_nvme: set[int] = set()
        for payload_index, payload in enumerate(payloads):
            logical_position = previous_tokens + payload_index
            page_index, token_slot = divmod(logical_position, self.page_tokens)
            page_id = new_page_ids[page_index]
            self._write_page(page_id, token_slot * self.kv_bytes_per_token, payload)
            if self._page_tier[page_id] == CacheTier.NVME:
                touched_nvme.add(page_id)
        for page_id in touched_nvme:
            self.disk_pages.flush_page(page_id)

    def fork_prefix(
        self,
        source_id: str,
        child_id: str,
        prefix_tokens: int | None = None,
    ) -> None:
        self._check_open()
        if source_id not in self.cache.sequences:
            raise KeyError(source_id)
        source_page_ids = list(self.cache.sequences[source_id])
        count = (
            self.cache.sequence_tokens[source_id]
            if prefix_tokens is None
            else prefix_tokens
        )
        self.cache.fork_prefix(source_id, child_id, prefix_tokens)
        remaining = count
        for source_page_id, child_page_id in zip(
            source_page_ids, self.cache.sequences[child_id]
        ):
            child_page = self.cache.pages[child_page_id]
            if child_page_id != source_page_id:
                self._copy_page_prefix(
                    source_page_id,
                    child_page_id,
                    child_page.token_count * self.kv_bytes_per_token,
                )
            remaining -= child_page.token_count
            if remaining <= 0:
                break

    def read_token(self, sequence_id: str, token_index: int) -> bytes:
        self._check_open()
        if sequence_id not in self.cache.sequences:
            raise KeyError(sequence_id)
        if not 0 <= token_index < self.cache.sequence_tokens[sequence_id]:
            raise IndexError("token_index outside sequence")
        page_index, token_slot = divmod(token_index, self.page_tokens)
        page_id = self.cache.sequences[sequence_id][page_index]
        return self._read_page(
            page_id,
            token_slot * self.kv_bytes_per_token,
            self.kv_bytes_per_token,
        )

    def read_sequence(self, sequence_id: str) -> bytes:
        self._check_open()
        if sequence_id not in self.cache.sequences:
            raise KeyError(sequence_id)
        return b"".join(
            self.read_token(sequence_id, index)
            for index in range(self.cache.sequence_tokens[sequence_id])
        )

    def move_page(self, page_id: int, destination: CacheTier) -> None:
        self._check_open()
        if page_id not in self.cache.pages:
            raise KeyError(page_id)
        source = self.cache.pages[page_id].tier
        if source == destination:
            return
        if source not in (CacheTier.HOST, CacheTier.NVME) or destination not in (
            CacheTier.HOST,
            CacheTier.NVME,
        ):
            raise ValueError("only HOST <-> NVME payload transfers are implemented")
        if self.cache.used[destination] + self.page_bytes > self.cache.capacities.get(destination, 0):
            raise CacheCapacityError(f"insufficient capacity in {destination.name}")

        source_store = self._store(source)
        destination_store = self._store(destination)
        payload = source_store.read(page_id, 0, self.page_bytes)
        destination_store.allocate_page(page_id)
        try:
            destination_store.write(page_id, 0, payload)
            if destination == CacheTier.NVME:
                destination_store.flush_page(page_id)
            self.cache.move_page(page_id, destination)
        except Exception:
            destination_store.release_page(page_id)
            raise
        source_store.release_page(page_id)
        self._page_tier[page_id] = destination
        key = "host_to_nvme" if source == CacheTier.HOST else "nvme_to_host"
        self.transfer_counts[key] += 1
        self.transfer_bytes[key] += self.page_bytes

    def spill_page(self, page_id: int) -> None:
        self.move_page(page_id, CacheTier.NVME)

    def fetch_page(self, page_id: int) -> None:
        self.move_page(page_id, CacheTier.HOST)

    def release(self, sequence_id: str) -> None:
        self._check_open()
        if sequence_id not in self.cache.sequences:
            raise KeyError(sequence_id)
        self.cache.release(sequence_id)
        live_pages = set(self.cache.pages)
        for page_id, tier in list(self._page_tier.items()):
            if page_id not in live_pages:
                self._store(tier).release_page(page_id)
                del self._page_tier[page_id]

    def stats(self) -> dict:
        self._check_open()
        return {
            "allocator": self.cache.stats(),
            "host_payload_store": self.host_pages.stats(),
            "nvme_payload_store": self.disk_pages.stats(),
            "page_tiers": {
                str(page_id): tier.name.lower()
                for page_id, tier in sorted(self._page_tier.items())
            },
            "transfers": {
                "counts": dict(self.transfer_counts),
                "bytes": dict(self.transfer_bytes),
            },
            "limitations": [
                "HOST means process/host RAM in this CPU reference",
                "NVME is a filesystem file, not a verified physical NVMe device",
                "LOCAL and REMOTE payload transports are not implemented",
            ],
        }

    def close(self) -> None:
        if self._closed:
            return
        self.host_pages.close()
        self.disk_pages.close()
        self._closed = True

    def __enter__(self) -> "TieredPagedKVPayloadCache":
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

