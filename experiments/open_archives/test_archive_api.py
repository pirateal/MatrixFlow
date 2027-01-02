import unittest
from experiments.open_archives.archive_api import SOURCES, search


class ArchiveApiTests(unittest.TestCase):
    def test_registry_contains_public_sources(self):
        self.assertGreaterEqual(len(SOURCES), 9)
        self.assertIn("wikisource", SOURCES)
        self.assertIn("project_gutenberg", SOURCES)

    def test_query_validation(self):
        with self.assertRaises(ValueError):
            search(" ")
        with self.assertRaises(ValueError):
            search("books", limit=0)

    def test_unknown_source_is_isolated(self):
        result = search("test", sources=["not_a_real_archive"])
        self.assertEqual(result["results"]["not_a_real_archive"]["status"], "unsupported_source")

    def test_live_public_endpoints(self):
        # Runs on GitHub-hosted x86-64 and ARM64 workers.
        result = search("computer architecture", limit=2)
        self.assertEqual(set(result["results"]), set(SOURCES))
        ok = [name for name, value in result["results"].items() if value["status"] == "ok"]
        self.assertGreaterEqual(len(ok), 6, f"fewer than six sources responded: {result['results']}")
        for name in ok:
            for record in result["results"][name]["records"]:
                self.assertTrue(record["source"])
                self.assertTrue(record["title"])
                self.assertTrue(record["url"])


if __name__ == "__main__":
    unittest.main()
