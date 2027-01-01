import importlib.util
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).with_name("server.py")
SPEC = importlib.util.spec_from_file_location("matrixflow_workstation_server", MODULE)
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)


class WorkstationSafetyTests(unittest.TestCase):
    def test_diagnostic_allowlist_contains_expected_commands(self):
        self.assertIn(("pwd",), server.SAFE_COMMANDS)
        self.assertIn(("lscpu",), server.SAFE_COMMANDS)
        self.assertIn(("free", "-h"), server.SAFE_COMMANDS)

    def test_arbitrary_shell_and_mutating_commands_are_not_allowlisted(self):
        for command in [
            ("bash", "-c", "id"),
            ("sudo", "id"),
            ("rm", "-rf", "workspace"),
            ("curl", "https://example.com"),
            ("python3", "-c", "print(1)"),
            ("ls", ";", "whoami"),
        ]:
            self.assertNotIn(command, server.SAFE_COMMANDS)

    def test_workspace_file_path_is_confined(self):
        with tempfile.TemporaryDirectory() as temp:
            original = server.ROOT
            server.ROOT = Path(temp).resolve()
            try:
                self.assertEqual(server.safe_file("hello.txt"), Path(temp) / "hello.txt")
                with self.assertRaises(ValueError):
                    server.safe_file("../outside.txt")
                with self.assertRaises(ValueError):
                    server.safe_file("")
            finally:
                server.ROOT = original

    def test_workspace_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as temp:
            original = server.ROOT
            root = Path(temp) / "workspace"
            root.mkdir()
            outside = Path(temp) / "outside"
            outside.mkdir()
            (root / "link").symlink_to(outside, target_is_directory=True)
            server.ROOT = root.resolve()
            try:
                with self.assertRaises(ValueError):
                    server.safe_file("link/secret.txt")
            finally:
                server.ROOT = original


if __name__ == "__main__":
    unittest.main()
