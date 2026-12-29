from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
import server

class WorkstationSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.old_root=server.WORKSPACE_ROOT
        server.WORKSPACE_ROOT=Path(self.temp.name)/"workspaces"
        server.WORKSPACE_ROOT.mkdir(parents=True)
    def tearDown(self):
        server.WORKSPACE_ROOT=self.old_root
        self.temp.cleanup()
    def test_rejects_path_traversal_and_hidden_files(self):
        for value in ("../secret.py","coder/../../secret.py",".env","/etc/passwd",""):
            with self.subTest(value=value):
                with self.assertRaises(ValueError): server._safe_relative(value)
    def test_agent_writes_only_inside_own_workspace(self):
        result=server.dispatch_tool("coder","workspace_write",{"path":"proposal.py","content":"print('proposal only')\n"})
        self.assertTrue(result["written"])
        self.assertEqual(result["path"],"coder/proposal.py")
        self.assertTrue((server.WORKSPACE_ROOT/"coder"/"proposal.py").is_file())
        self.assertFalse((server.WORKSPACE_ROOT/"reviewer"/"proposal.py").exists())
    def test_peer_reads_other_workspace_but_writes_own(self):
        server.dispatch_tool("coder","workspace_write",{"path":"proposal.md","content":"draft"})
        read=server.dispatch_tool("reviewer","workspace_read",{"path":"coder/proposal.md"})
        self.assertEqual(read["content"],"draft")
        server.dispatch_tool("reviewer","workspace_write",{"path":"review.md","content":"review"})
        self.assertTrue((server.WORKSPACE_ROOT/"reviewer"/"review.md").is_file())
        self.assertEqual((server.WORKSPACE_ROOT/"coder"/"proposal.md").read_text(),"draft")
    def test_workspace_listing_is_role_scoped(self):
        server.dispatch_tool("coder","workspace_write",{"path":"src/demo.c","content":"int main(void) { return 0; }"})
        self.assertEqual([r["path"] for r in server.workspace_listing("coder")],["coder/src/demo.c"])
        self.assertEqual(server.workspace_listing("reviewer"),[])
    def test_rejects_non_text_extensions_and_large_files(self):
        with self.assertRaises(ValueError):
            server.dispatch_tool("coder","workspace_write",{"path":"payload.exe","content":"no"})
        with self.assertRaises(ValueError):
            server.dispatch_tool("coder","workspace_write",{"path":"large.py","content":"x"*(server.MAX_FILE+1)})
    def test_sandbox_command_is_offline_read_only_and_resource_limited(self):
        server.dispatch_tool("coder", "workspace_write",
                             {"path": "smoke.py", "content": "print('sandbox ok')"})
        command = server._sandbox_command("coder", "smoke.py")
        self.assertIn("--network", command)
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertIn("--read-only", command)
        self.assertIn("--cap-drop", command)
        self.assertIn("--pids-limit", command)
        self.assertIn("--cpus", command)
        self.assertIn("--memory", command)
        self.assertIn("python:3.12-alpine", command)
        self.assertTrue(any("readonly" in item for item in command))
        with self.assertRaises(ValueError):
            server._sandbox_command("reviewer", "../smoke.py")

    def test_project_reader_rejects_traversal(self):
        with self.assertRaises(ValueError): server.project_path("../../outside.py")
    def test_benchmark_is_deterministic_and_bounded(self):
        a=server.dispatch_tool("coder","matrixflow_benchmark",{"size":16})
        b=server.dispatch_tool("reviewer","matrixflow_benchmark",{"size":16})
        self.assertEqual(a["checksum"],b["checksum"])
        self.assertEqual(a["multiply_accumulates"],16**3)
        with self.assertRaises(ValueError):
            server.dispatch_tool("coder","matrixflow_benchmark",{"size":2048})
    def test_control_actions_are_fixed_allowlist(self):
        old=server.BUNDLED_OLLAMA
        try:
            server.BUNDLED_OLLAMA=False
            cmd=server._control_command("shutdown")
            self.assertEqual(cmd[-3:],["stop","webtop","code-server"])
            self.assertNotIn("sh",cmd)
            restart=server._control_command("restart")
            self.assertIn("--force-recreate",restart)
            self.assertEqual(restart[-2:],["webtop","code-server"])
            server.BUNDLED_OLLAMA=True
            cmd=server._control_command("start")
            self.assertIn("ollama",cmd)
            self.assertIn("--profile",cmd)
            with self.assertRaises(ValueError): server._control_command("exec")
        finally: server.BUNDLED_OLLAMA=old
    def test_loopback_guard(self):
        self.assertTrue(server._loopback("127.0.0.1"))
        self.assertTrue(server._loopback("::1"))
        self.assertFalse(server._loopback("192.0.2.10"))

if __name__=="__main__":
    unittest.main()
