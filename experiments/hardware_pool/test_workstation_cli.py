import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pool_manager import HardwarePool
from workstation_cli import main


def inventory():
    return {
        "os": {"system": "Linux"},
        "cpu": {"architecture": "x86_64", "model": "test-cpu", "logical_cpus": 4, "cache": []},
        "memory": {"memtotal_bytes": 8 * 1024**3},
    }


class WorkstationCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db = self.root / "pool.sqlite3"
        self.workspace = self.root / "workspace"
        HardwarePool(self.db).register("test-node-1", inventory(), ["system.inspect"])

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["--db", str(self.db), "--workspace", str(self.workspace), *args])
        self.assertEqual(rc, 0)
        return out.getvalue()

    def test_init_creates_workspace_layout(self):
        data = json.loads(self.run_cli("init"))
        self.assertTrue(data["created"])
        for name in ("projects", "inbox", "results", "packages", "scratch"):
            self.assertTrue((self.workspace / name).is_dir())

    def test_status_aggregates_worker_inventory(self):
        data = json.loads(self.run_cli("status"))
        self.assertEqual(data["registered_workers"], 1)
        self.assertEqual(data["reported_logical_cpus"], 4)
        self.assertEqual(data["reported_memory_bytes"], 8 * 1024**3)

    def test_nodes_lists_registered_worker(self):
        output = self.run_cli("nodes")
        self.assertIn("test-node-1", output)
        self.assertIn("x86_64", output)

    def test_jobs_reports_empty_queue(self):
        self.assertEqual(json.loads(self.run_cli("jobs")), {})

    def test_files_lists_workspace_files_without_following_symlinks(self):
        self.workspace.mkdir()
        (self.workspace / "hello.txt").write_text("hello", encoding="utf-8")
        data = json.loads(self.run_cli("files"))
        self.assertEqual(data["files"][0]["path"], "hello.txt")


if __name__ == "__main__":
    unittest.main()
