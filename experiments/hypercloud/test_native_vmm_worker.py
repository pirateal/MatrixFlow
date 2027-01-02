#!/usr/bin/env python3
import unittest
from vm_worker import VmWorkerExecutor


class FakeNativeClient:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def create_vm(self):
        self.calls.append(("create",))
        return 314

    def run_demo_guest(self, vm_id):
        self.calls.append(("run", vm_id))
        if self.fail:
            raise RuntimeError("simulated native guest failure")
        return {"value": 42, "exits": 2}

    def destroy_vm(self, vm_id):
        self.calls.append(("destroy", vm_id))


class NativeVmmWorkerTests(unittest.TestCase):
    def executor(self, client):
        worker = object.__new__(VmWorkerExecutor)
        worker.native_vmm_client = client
        return worker

    def test_demo_guest_runs_and_vm_is_destroyed(self):
        client = FakeNativeClient()
        result = self.executor(client).native_vmm_run_demo_guest()
        self.assertEqual(result, {"value": 42, "exits": 2})
        self.assertEqual(client.calls, [
            ("create",), ("run", 314), ("destroy", 314)
        ])

    def test_vm_is_destroyed_when_guest_execution_fails(self):
        client = FakeNativeClient(fail=True)
        with self.assertRaisesRegex(RuntimeError, "simulated native guest failure"):
            self.executor(client).native_vmm_run_demo_guest()
        self.assertEqual(client.calls, [
            ("create",), ("run", 314), ("destroy", 314)
        ])

    def test_missing_native_endpoint_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "not configured"):
            self.executor(None).native_vmm_run_demo_guest()


if __name__ == "__main__":
    unittest.main(verbosity=2)
