import tempfile
import unittest
from pathlib import Path

from moe_runtime import CacheCapacityError, CacheTier
from kv_payload_store import TieredPagedKVPayloadCache

def payload(index: int, size: int = 8) -> bytes:
    return bytes(((index * 29 + offset * 3) % 256) for offset in range(size))


class TieredKVTransferTests(unittest.TestCase):
    def test_spill_and_fetch_copy_full_page_through_filesystem(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kv-spill.bin"
            values = [payload(i) for i in range(4)]
            with TieredPagedKVPayloadCache(
                kv_bytes_per_token=8,
                page_tokens=4,
                host_pages=2,
                nvme_pages=1,
                disk_path=path,
            ) as cache:
                cache.create_sequence("prompt")
                cache.append("prompt", values)
                page_id = cache.cache.sequences["prompt"][0]
                self.assertEqual(cache.cache.pages[page_id].tier, CacheTier.HOST)
                self.assertEqual(cache.read_sequence("prompt"), b"".join(values))

                cache.spill_page(page_id)
                self.assertEqual(cache.cache.pages[page_id].tier, CacheTier.NVME)
                self.assertEqual(cache.read_sequence("prompt"), b"".join(values))
                spilled = cache.stats()
                self.assertEqual(spilled["nvme_payload_store"]["allocated_pages"], 1)
                self.assertEqual(spilled["host_payload_store"]["allocated_pages"], 0)
                self.assertEqual(spilled["transfers"]["counts"]["host_to_nvme"], 1)
                self.assertEqual(spilled["transfers"]["bytes"]["host_to_nvme"], 32)
                self.assertGreaterEqual(spilled["nvme_payload_store"]["fsync_count"], 1)

                cache.fetch_page(page_id)
                self.assertEqual(cache.cache.pages[page_id].tier, CacheTier.HOST)
                self.assertEqual(cache.read_sequence("prompt"), b"".join(values))
                restored = cache.stats()
                self.assertEqual(restored["nvme_payload_store"]["allocated_pages"], 0)
                self.assertEqual(restored["host_payload_store"]["allocated_pages"], 1)
                self.assertEqual(restored["transfers"]["counts"]["nvme_to_host"], 1)
                self.assertEqual(restored["transfers"]["bytes"]["nvme_to_host"], 32)
                self.assertEqual(restored["nvme_payload_store"]["bytes_read"], 32)
                self.assertEqual(restored["nvme_payload_store"]["bytes_written"], 32)
            self.assertEqual(path.stat().st_size, 32)

    def test_allocator_places_new_pages_in_file_when_host_capacity_is_full(self):
        values = [payload(i) for i in range(8)]
        with TieredPagedKVPayloadCache(
            kv_bytes_per_token=8,
            page_tokens=4,
            host_pages=1,
            nvme_pages=1,
        ) as cache:
            cache.create_sequence("prompt")
            cache.append("prompt", values)
            page_ids = cache.cache.sequences["prompt"]
            self.assertEqual(len(page_ids), 2)
            self.assertEqual(cache.cache.pages[page_ids[0]].tier, CacheTier.HOST)
            self.assertEqual(cache.cache.pages[page_ids[1]].tier, CacheTier.NVME)
            self.assertEqual(cache.read_sequence("prompt"), b"".join(values))
            self.assertEqual(cache.stats()["nvme_payload_store"]["allocated_pages"], 1)

    def test_disk_capacity_failure_preserves_host_page_and_payload(self):
        values = [payload(i) for i in range(8)]
        with TieredPagedKVPayloadCache(
            kv_bytes_per_token=8,
            page_tokens=4,
            host_pages=2,
            nvme_pages=1,
        ) as cache:
            cache.create_sequence("prompt")
            cache.append("prompt", values)
            page_a, page_b = cache.cache.sequences["prompt"]
            cache.spill_page(page_a)
            with self.assertRaises(CacheCapacityError):
                cache.spill_page(page_b)
            self.assertEqual(cache.cache.pages[page_b].tier, CacheTier.HOST)
            self.assertEqual(cache.read_sequence("prompt"), b"".join(values))
            self.assertEqual(cache.stats()["nvme_payload_store"]["allocated_pages"], 1)

    def test_spilled_shared_prefix_remains_readable_from_both_sequences(self):
        values = [payload(i) for i in range(4)]
        with TieredPagedKVPayloadCache(
            kv_bytes_per_token=8,
            page_tokens=4,
            host_pages=1,
            nvme_pages=1,
        ) as cache:
            cache.create_sequence("parent")
            cache.append("parent", values)
            page_id = cache.cache.sequences["parent"][0]
            cache.fork_prefix("parent", "child")
            self.assertEqual(cache.cache.pages[page_id].references, 2)
            cache.spill_page(page_id)
            self.assertEqual(cache.cache.pages[page_id].tier, CacheTier.NVME)
            self.assertEqual(cache.read_sequence("parent"), b"".join(values))
            self.assertEqual(cache.read_sequence("child"), b"".join(values))
            cache.release("child")
            self.assertEqual(cache.read_sequence("parent"), b"".join(values))
            cache.release("parent")
            self.assertEqual(cache.stats()["nvme_payload_store"]["allocated_pages"], 0)


if __name__ == "__main__":
    unittest.main()
