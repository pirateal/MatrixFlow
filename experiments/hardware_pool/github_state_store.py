#!/usr/bin/env python3
"""Two-branch GitHub-backed MatrixFlow state store.

The controller is the only GitHub writer. Workers access this store through
authenticated MatrixFlow pool-control RPC; GitHub credentials never leave it.
Only non-secret configuration/state belongs here when the repository is public.
"""
from __future__ import annotations
import base64, hashlib, json, re, urllib.error, urllib.parse, urllib.request
from threading import RLock

MAX_OBJECT_BYTES = 256 * 1024
_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")

class GitHubAPIError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(f"GitHub API {status}: {message}")
        self.status = status

class GitHubBranchStore:
    def __init__(self, token, repository, primary="matrixflow-state-primary",
                 mirror="matrixflow-state-mirror", api="https://api.github.com"):
        if not token or not repository or "/" not in repository:
            raise ValueError("GitHub token and owner/repository are required")
        if primary == mirror:
            raise ValueError("replica branches must be different")
        self.token, self.repository = token, repository
        self.branches = (primary, mirror)
        self.api = api.rstrip("/")
        self._lock = RLock()

    def _request(self, method, path, body=None, allow_404=False):
        data = None if body is None else json.dumps(body, separators=(",", ":")).encode()
        req = urllib.request.Request(self.api + path, data=data, method=method, headers={
            "Authorization": "Bearer " + self.token,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "MatrixFlow-State-Store/1.0",
            **({"Content-Type": "application/json"} if data is not None else {}),
        })
        try:
            with urllib.request.urlopen(req, timeout=20) as response:
                raw = response.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            if allow_404 and exc.code == 404:
                return None
            raise GitHubAPIError(exc.code, detail) from exc

    def _repo_path(self, suffix):
        return "/repos/" + self.repository + suffix

    def bootstrap(self):
        """Create both state refs from the repository's default branch if absent."""
        repo = self._request("GET", self._repo_path(""))
        default = repo["default_branch"]
        source = self._request("GET", self._repo_path("/git/ref/heads/" + urllib.parse.quote(default, safe="/")))
        source_sha = source["object"]["sha"]
        created = []
        for branch in self.branches:
            ref = self._request("GET", self._repo_path("/git/ref/heads/" + urllib.parse.quote(branch, safe="/")), allow_404=True)
            if ref is None:
                self._request("POST", self._repo_path("/git/refs"), {
                    "ref": "refs/heads/" + branch, "sha": source_sha
                })
                created.append(branch)
        return {"repository": self.repository, "branches": list(self.branches), "created": created}

    @staticmethod
    def _validate_key(key):
        if not isinstance(key, str) or not _KEY.fullmatch(key) or ".." in key.split("/"):
            raise ValueError("key must be a safe relative path (letters, digits, dot, dash, underscore, slash)")
        return "objects/" + key + ".json"

    def _read_branch(self, branch, path):
        encoded_path = urllib.parse.quote(path, safe="/")
        doc = self._request("GET", self._repo_path("/contents/" + encoded_path + "?ref=" + urllib.parse.quote(branch, safe="")), allow_404=True)
        if doc is None:
            return None
        if doc.get("encoding") != "base64":
            raise ValueError("unexpected GitHub contents encoding")
        raw = base64.b64decode("".join(doc.get("content", "").split()), validate=True)
        envelope = json.loads(raw)
        payload = base64.b64decode(envelope["payload_b64"], validate=True)
        digest = hashlib.sha256(payload).hexdigest()
        if envelope.get("sha256") != digest:
            raise ValueError("stored object SHA-256 mismatch")
        return {"key": envelope["key"], "data": payload, "sha256": digest, "blob_sha": doc["sha"]}

    def _write_branch(self, branch, path, key, data):
        encoded_path = urllib.parse.quote(path, safe="/")
        existing = self._request("GET", self._repo_path("/contents/" + encoded_path + "?ref=" + urllib.parse.quote(branch, safe="")), allow_404=True)
        digest = hashlib.sha256(data).hexdigest()
        envelope = json.dumps({
            "schema": 1, "key": key, "sha256": digest,
            "payload_b64": base64.b64encode(data).decode("ascii")
        }, sort_keys=True, separators=(",", ":")).encode()
        body = {"message": "MatrixFlow state update: " + key,
                "content": base64.b64encode(envelope).decode("ascii"),
                "branch": branch}
        if existing is not None:
            body["sha"] = existing["sha"]
        self._request("PUT", self._repo_path("/contents/" + encoded_path), body)
        return digest

    def put(self, key, data):
        path = self._validate_key(key)
        if isinstance(data, str):
            data = data.encode("utf-8")
        if not isinstance(data, bytes) or len(data) > MAX_OBJECT_BYTES:
            raise ValueError(f"state object must be bytes up to {MAX_OBJECT_BYTES} bytes")
        digest = hashlib.sha256(data).hexdigest()
        with self._lock:
            # Primary first; mirror acknowledgement is required for protected status.
            self._write_branch(self.branches[0], path, key, data)
            self._write_branch(self.branches[1], path, key, data)
        return {"key": key, "sha256": digest, "bytes": len(data), "replicas": 2, "protected": True}

    def get(self, key):
        path = self._validate_key(key)
        item = self._read_branch(self.branches[0], path)
        if item is None:
            item = self._read_branch(self.branches[1], path)
        if item is None:
            raise KeyError(key)
        if item["key"] != key:
            raise ValueError("state key does not match object path")
        return item["data"]

    def list(self, prefix=""):
        if prefix and (not isinstance(prefix, str) or not _KEY.fullmatch(prefix.rstrip("/"))):
            raise ValueError("invalid key prefix")
        tree = self._request("GET", self._repo_path("/git/trees/" + urllib.parse.quote(self.branches[0], safe="") + "?recursive=1"))
        marker = "objects/" + prefix
        keys = []
        for entry in tree.get("tree", []):
            path = entry.get("path", "")
            if entry.get("type") == "blob" and path.startswith(marker) and path.endswith(".json"):
                keys.append(path[len("objects/"):-5])
        return sorted(keys)

    def verify(self, key):
        path = self._validate_key(key)
        a = self._read_branch(self.branches[0], path)
        b = self._read_branch(self.branches[1], path)
        if a is None or b is None:
            return {"key": key, "replicas_match": False, "primary_present": a is not None, "mirror_present": b is not None}
        return {"key": key, "replicas_match": a["sha256"] == b["sha256"],
                "primary_sha256": a["sha256"], "mirror_sha256": b["sha256"]}
