import base64, hashlib, json, unittest
from unittest.mock import patch
from github_state_store import GitHubBranchStore, MAX_OBJECT_BYTES

class FakeStore(GitHubBranchStore):
    def __init__(self):
        super().__init__("token", "owner/repo")
        self.objects = {branch:{} for branch in self.branches}
    def _write_branch(self, branch, path, key, data):
        self.objects[branch][path] = {"key":key,"data":data,"sha256":hashlib.sha256(data).hexdigest()}
        return hashlib.sha256(data).hexdigest()
    def _read_branch(self, branch, path):
        item=self.objects[branch].get(path)
        if item is not None and hashlib.sha256(item["data"]).hexdigest()!=item["sha256"]:
            raise ValueError("stored object SHA-256 mismatch")
        return item

class GitHubStateStoreTests(unittest.TestCase):
    def setUp(self): self.store=FakeStore()
    def test_write_read_two_replicas_and_verify(self):
        result=self.store.put("projects/demo/config.json", b'{"workers":4}')
        self.assertTrue(result["protected"])
        self.assertEqual(result["replicas"],2)
        self.assertEqual(self.store.get("projects/demo/config.json"),b'{"workers":4}')
        self.assertTrue(self.store.verify("projects/demo/config.json")["replicas_match"])
    def test_missing_primary_can_read_mirror(self):
        self.store.put("config/runtime.json", b'{}')
        self.store.objects[self.store.branches[0]].clear()
        self.assertEqual(self.store.get("config/runtime.json"),b'{}')
    def test_invalid_paths_rejected(self):
        for key in ("../secret","/absolute","a/../../b",""):
            with self.assertRaises(ValueError): self.store.put(key,b"x")
    def test_size_limit(self):
        with self.assertRaises(ValueError): self.store.put("large.bin",b"x"*(MAX_OBJECT_BYTES+1))
    def test_corrupt_digest_rejected(self):
        path="objects/a.json"
        self.store.objects[self.store.branches[0]][path]={"key":"a","data":b"bad","sha256":"wrong"}
        with self.assertRaises(ValueError): self.store.get("a")

if __name__ == "__main__": unittest.main()
