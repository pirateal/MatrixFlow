import tempfile
import unittest
from pathlib import Path

from moe_runtime import CacheCapacityError
from kv_payload_store import PagedKVPayloadCache


def token_payload(index: int, size: int = 8) -> bytes:
    return bytes(((index * 17 + offset) % 256) for offset in range(size))


class MemoryKVPagePayloadTests(unittest.TestCase):
    def test_memory_append_read_and_page_boundary(self):
        with PagedKVPayloadCache(
            kv_bytes_per_token=8,
            page_tokens=4,
            max_pages=4,
            backing="memory",
        ) as cache:
            cache.create_sequence("prompt")
            payloads = [token_payload(index) for index in range(6)]
            cache.append("prompt", payloads)
            self.assertEqual(cache.read_sequence("prompt"), b"".join(payloads))
            self.assertEqual(
                [cache.read_token("prompt", i) for i in range(6)],
                payloads,
            )
            stats = cache.stats()
            self.assertEqual(stats["allocator"]["physical_pages"], 2)
            self.assertEqual(stats["payload_store"]["allocated_pages"], 2)
            self.assertEqual(stats["logical_payload_bytes"], 48)
            self.assertEqual(stats["payload_roundtrip_capacity_bytes"], 64)
            self.assertEqual(stats["payload_internal_fragmentation_bytes"], 16)

    def test_partial_prefix_copy_is_independent_after_append(self):
        with PagedKVPayloadCache(
            kv_bytes_per_token=8,
            page_tokens=4,
            max_pages=4,
            backing="memory",
        ) as cache:
            parent_payloads = [token_payload(i) for i in range(6)]
            cache.create_sequence("parent")
            cache.append("parent", parent_payloads)
            cache.fork_prefix("parent", "child", prefix_tokens=5)

            child_prefix = parent_payloads[:5]
            self.assertEqual(cache.read_sequence("child"), b"".join(child_prefix))

            child_new = token_payload(99)
            cache.append("child", [child_new])
            self.assertEqual(
                cache.read_sequence("child"),
                b"".join(child_prefix + [child_new]),
            )
            self.assertEqual(cache.read_sequence("parent"), b"".join(parent_payloads))
            self.assertEqual(cache.cache.sequence_tokens["parent"], 6)
            self.assertEqual(cache.cache.sequence_tokens["child"], 6)

    def test_full_prefix_pages_are_shared_and_released_by_reference_count(self):
        with PagedKVPayloadCache(
            kv_bytes_per_token=8,
            page_tokens=4,
            max_pages=4,
            backing="memory",
        ) as cache:
            parent_payloads = [token_payload(i) for i in range(4)]
            cache.create_sequence("parent")
            cache.append("parent", parent_payloads)
            parent_page = cache.cache.sequences["parent"][0]

            cache.fork_prefix("parent", "child")
            self.assertEqual(cache.cache.sequences["child"][0], parent_page)
            self.assertEqual(cache.cache.pages[parent_page].references, 2)

            child_payload = token_payload(77)
            cache.append("child", [child_payload])
            self.assertEqual(cache.read_sequence("parent"), b"".join(parent_payloads))
            self.assertEqual(
                cache.read_sequence("child"),
                b"".join(parent_payloads + [child_payload]),
            )

            cache.release("child")
            self.assertIn(parent_page, cache.payloads.allocated_page_ids)
            self.assertEqual(cache.cache.pages[parent_page].references, 1)
            cache.release("parent")
            self.assertEqual(cache.payloads.allocated_page_ids, [])
            self.assertEqual(cache.stats()["payload_store"]["physical_allocated_bytes"], 0)

    def test_wrong_payload_size_is_rejected_before_append(self):
        with PagedKVPayloadCache(
            kv_bytes_per_token=8,
            page_tokens=4,
            max_pages=2,
        ) as cache:
            cache.create_sequence("s")
            with self.assertRaises(ValueError):
                cache.append("s", [b"short"])
            self.assertEqual(cache.cache.sequence_tokens["s"], 0)

    def test_bounded_page_capacity_failure_is_explicit(self):
        with PagedKVPayloadCache(
            kv_bytes_per_token=8,
            page_tokens=2,
            max_pages=1,
        ) as cache:
            cache.create_sequence("s")
            with self.assertRaises(CacheCapacityError):
                cache.append("s", [token_payload(0), token_payload(1), token_payload(2)])
            self.assertEqual(cache.payloads.allocated_page_ids, [])


class FileBackedKVPagePayloadTests(unittest.TestCase):
    def test_file_backed_round_trip_and_bounded_file_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kv-pages.bin"
            payloads = [token_payload(i) for i in range(5)]
            with PagedKVPayloadCache(
                kv_bytes_per_token=8,
                page_tokens=4,
                max_pages=3,
                backing="file",
                path=path,
            ) as cache:
                cache.create_sequence("file-prompt")
                cache.append("file-prompt", payloads)
                self.assertEqual(
                    cache.read_sequence("file-prompt"),
                    b"".join(payloads),
                )
                store_stats = cache.stats()["payload_store"]
                self.assertEqual(store_stats["backing"], "file")
                self.assertEqual(store_stats["allocated_pages"], 2)
                self.assertEqual(store_stats["physical_capacity_bytes"], 96)
            self.assertEqual(path.stat().st_size, 96)


if __name__ == "__main__":
    unittest.main()
