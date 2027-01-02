"""Bounded static project workspace for the MatrixFlow interview assistant."""
from __future__ import annotations
import json, re, mimetypes
from pathlib import Path

ALLOWED = {".html", ".css", ".js", ".json", ".txt", ".svg"}
MAX_FILE = 64 * 1024
MAX_TOTAL = 256 * 1024
MAX_FILES = 12

class WorkspaceError(ValueError):
    pass

class ProjectWorkspace:
    def __init__(self, root: str):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def task_root(self, task_id: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{32}", task_id):
            raise WorkspaceError("invalid task id")
        path = (self.root / task_id).resolve()
        if path.parent != self.root:
            raise WorkspaceError("workspace path rejected")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def list_files(self, task_id: str) -> list[dict]:
        root = self.task_root(task_id)
        result = []
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.is_symlink():
                rel = path.relative_to(root).as_posix()
                result.append({"path": rel, "bytes": path.stat().st_size})
        return result

    def write_files(self, task_id: str, files: list[dict]) -> list[dict]:
        if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
            raise WorkspaceError("model must return 1-12 files")
        root = self.task_root(task_id)
        clean = []
        total = 0
        seen = set()
        for item in files:
            if not isinstance(item, dict):
                raise WorkspaceError("each file must be an object")
            name, content = item.get("path"), item.get("content")
            if not isinstance(name, str) or not isinstance(content, str):
                raise WorkspaceError("file path and content must be text")
            name = name.replace("\\", "/")
            parts = name.split("/")
            if (not name or name.startswith("/") or any(p in ("", ".", "..") for p in parts)
                or not re.fullmatch(r"[A-Za-z0-9._/-]{1,120}", name)):
                raise WorkspaceError("unsafe file path")
            if Path(name).suffix.lower() not in ALLOWED:
                raise WorkspaceError("file type is not allowed: " + name)
            if name in seen:
                raise WorkspaceError("duplicate file path")
            seen.add(name)
            encoded = content.encode("utf-8")
            if len(encoded) > MAX_FILE:
                raise WorkspaceError("file exceeds 64 KiB: " + name)
            total += len(encoded)
            if total > MAX_TOTAL:
                raise WorkspaceError("project exceeds 256 KiB")
            clean.append((name, content, len(encoded)))
        # Validate the entire batch before writing any file.
        for name, content, size in clean:
            target = (root / name).resolve()
            if root not in target.parents:
                raise WorkspaceError("workspace path escaped root")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        return [{"path": n, "bytes": size} for n, _, size in clean]

    def read_preview(self, task_id: str, relative: str) -> tuple[bytes, str]:
        root = self.task_root(task_id)
        relative = relative or "index.html"
        if relative.startswith("/") or "\\" in relative:
            raise WorkspaceError("invalid preview path")
        parts = relative.split("/")
        if any(p in ("", ".", "..") for p in parts):
            raise WorkspaceError("invalid preview path")
        target = (root / relative).resolve()
        if root not in target.parents or not target.is_file() or target.is_symlink():
            raise FileNotFoundError(relative)
        data = target.read_bytes()
        if len(data) > MAX_FILE:
            raise WorkspaceError("preview file too large")
        mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if mime not in ("text/html", "text/css", "text/javascript", "application/javascript",
                        "application/json", "text/plain", "image/svg+xml"):
            raise WorkspaceError("preview content type rejected")
        return data, mime + "; charset=utf-8"
