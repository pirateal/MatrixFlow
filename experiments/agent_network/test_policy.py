import os
import tempfile
import unittest

from policy import ApprovalRequired, PermissionPolicy, PolicyDenied
from protocol import TaskRequest


class PolicyTests(unittest.TestCase):
    def task(self, **kwargs):
        values = dict(
            task_id="task-1", capability="project.read", payload={},
            permissions=("project.read",), allowed_paths=(), allowed_hosts=(),
        )
        values.update(kwargs)
        return TaskRequest(**values)

    def test_capability_is_denied_by_default(self):
        with self.assertRaises(PolicyDenied):
            PermissionPolicy().authorize(self.task(), "shell.run")

    def test_path_must_be_inside_granted_root(self):
        with tempfile.TemporaryDirectory() as root:
            allowed = os.path.join(root, "workspace")
            os.makedirs(allowed)
            task = self.task(allowed_paths=(allowed,))
            PermissionPolicy().authorize(task, "project.read", path=os.path.join(allowed, "a.txt"))
            with self.assertRaises(PolicyDenied):
                PermissionPolicy().authorize(task, "project.read", path=os.path.join(root, "outside.txt"))

    def test_mutation_requires_approval(self):
        task = self.task(
            capability="project.write",
            permissions=("project.write",),
        )
        with self.assertRaises(ApprovalRequired):
            PermissionPolicy().authorize(task, "project.write")
        PermissionPolicy().authorize(task, "project.write", approval_granted=True)

    def test_https_host_allowlist(self):
        task = self.task(
            capability="http.request",
            permissions=("http.request",),
            allowed_hosts=("example.com",),
        )
        PermissionPolicy().authorize(task, "http.request", url="https://example.com/data")
        with self.assertRaises(PolicyDenied):
            PermissionPolicy().authorize(task, "http.request", url="https://evil.example/data")
        with self.assertRaises(PolicyDenied):
            PermissionPolicy().authorize(task, "http.request", url="http://example.com/data")


if __name__ == "__main__":
    unittest.main()
