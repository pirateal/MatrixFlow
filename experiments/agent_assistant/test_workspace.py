import tempfile
import unittest
from pathlib import Path

from workspace import ProjectWorkspace, WorkspaceError


class ProjectWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = ProjectWorkspace(self.tmp.name)
        self.task = "a" * 32

    def tearDown(self):
        self.tmp.cleanup()

    def test_write_and_read_static_preview(self):
        written = self.workspace.write_files(self.task, [
            {"path": "index.html", "content": "<h1>Hello</h1>"},
            {"path": "assets/site.css", "content": "h1 { color: blue }"},
        ])
        self.assertEqual(len(written), 2)
        self.assertEqual(self.workspace.list_files(self.task)[0]["path"], "assets/site.css")
        body, mime = self.workspace.read_preview(self.task, "index.html")
        self.assertIn(b"Hello", body)
        self.assertTrue(mime.startswith("text/html"))

    def test_reject_path_traversal(self):
        with self.assertRaises(WorkspaceError):
            self.workspace.write_files(self.task, [{"path": "../escape.html", "content": "x"}])

    def test_reject_unsupported_file_type(self):
        with self.assertRaises(WorkspaceError):
            self.workspace.write_files(self.task, [{"path": "run.py", "content": "print(1)"}])

    def test_reject_oversized_batch(self):
        with self.assertRaises(WorkspaceError):
            self.workspace.write_files(self.task, [{"path": "index.html", "content": "x" * 70000}])

    def test_reject_too_many_files(self):
        files = [{"path": f"{i}.txt", "content": "x"} for i in range(13)]
        with self.assertRaises(WorkspaceError):
            self.workspace.write_files(self.task, files)

    def test_reject_invalid_task_id(self):
        with self.assertRaises(WorkspaceError):
            self.workspace.write_files("../bad", [{"path": "index.html", "content": "x"}])

    def test_missing_preview(self):
        with self.assertRaises(FileNotFoundError):
            self.workspace.read_preview(self.task, "missing.html")


if __name__ == "__main__":
    unittest.main()
