#!/usr/bin/env python3
"""
MatrixFlow TapeDrive: one-file, tape-style Linux backup/restore utility.

Creates a portable .mftape gzip archive containing:
  - payload.tar.gz: filesystem content and metadata
  - catalog.json: per-entry metadata and SHA-256 checksums
  - SHA256SUMS: archive integrity checksum

Commands:
  sudo python3 matrixflow_tapedrive.py backup --output /path/to/server.mftape
  python3 matrixflow_tapedrive.py verify /path/to/server.mftape
  sudo python3 matrixflow_tapedrive.py restore /path/to/server.mftape --target /mnt/recovery

Restore always targets a separate, empty directory. It never overwrites the running OS.
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
import tempfile
import time
from pathlib import Path

VERSION = "1.0"
DEFAULT_EXCLUDES = {
    "proc", "sys", "dev", "run", "tmp", "mnt", "media", "lost+found",
    "var/cache", "var/tmp", "var/run", "swapfile",
}
CHUNK = 1024 * 1024


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def excluded(rel, extra):
    value = rel.as_posix().lstrip("./")
    if not value:
        return False
    parts = value.split("/")
    if parts[0] in {"proc", "sys", "dev", "run", "tmp", "mnt", "media"}:
        return True
    if value in DEFAULT_EXCLUDES or any(value.startswith(x + "/") for x in DEFAULT_EXCLUDES):
        return True
    if value.startswith("var/lib/matrixflow-tapedrive/"):
        return True
    return any(value == x or value.startswith(x.rstrip("/") + "/") for x in extra)


def scan_tree(root, extra):
    entries = []
    for base, dirs, files in os.walk(root, topdown=True, followlinks=False):
        base_path = Path(base)
        rel_base = base_path.relative_to(root)
        dirs[:] = sorted(
            d for d in dirs
            if not excluded(rel_base / d, extra)
            and not (base_path / d).is_symlink()
        )
        for name in sorted(dirs + files):
            p = base_path / name
            rel = p.relative_to(root)
            if excluded(rel, extra):
                continue
            try:
                st = p.lstat()
            except OSError as exc:
                print("WARNING: cannot stat " + str(p) + ": " + str(exc), file=sys.stderr)
                continue
            item = {
                "path": rel.as_posix(),
                "mode": stat.S_IMODE(st.st_mode),
                "uid": st.st_uid,
                "gid": st.st_gid,
                "mtime_ns": st.st_mtime_ns,
                "type": "symlink" if stat.S_ISLNK(st.st_mode) else
                        "directory" if stat.S_ISDIR(st.st_mode) else
                        "file" if stat.S_ISREG(st.st_mode) else "special",
            }
            if item["type"] == "file":
                try:
                    item["size"] = st.st_size
                    item["sha256"] = sha256_file(p)
                except OSError as exc:
                    print("WARNING: cannot checksum " + str(p) + ": " + str(exc), file=sys.stderr)
                    continue
            elif item["type"] == "symlink":
                item["target"] = os.readlink(p)
            elif item["type"] == "special":
                # Device nodes, sockets and FIFOs are recorded but not recreated.
                item["device"] = st.st_rdev
            entries.append(item)
    return entries


def make_backup(args):
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise RuntimeError("Backup root is not a directory: " + str(root))
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    extra = args.exclude or []
    print("Scanning " + str(root) + " ...")
    entries = scan_tree(root, extra)
    catalog = {
        "format": "MatrixFlow TapeDrive",
        "format_version": VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_root": str(root),
        "hostname": os.uname().nodename,
        "entries": entries,
        "entry_count": len(entries),
        "file_count": sum(x["type"] == "file" for x in entries),
        "directory_count": sum(x["type"] == "directory" for x in entries),
    }
    fd, payload_name = tempfile.mkstemp(prefix="matrixflow-payload-", suffix=".tar.gz")
    os.close(fd)
    payload = Path(payload_name)
    fd, catalog_name = tempfile.mkstemp(prefix="matrixflow-catalog-", suffix=".json")
    os.close(fd)
    catalog_path = Path(catalog_name)
    try:
        print("Writing filesystem payload ...")
        with tarfile.open(payload, "w:gz", compresslevel=6, dereference=False) as tar:
            for item in entries:
                src = root / item["path"]
                try:
                    tar.add(src, arcname=item["path"], recursive=False)
                except (OSError, PermissionError) as exc:
                    raise RuntimeError("Archive failed at " + str(src) + ": " + str(exc))
        catalog_path.write_text(json.dumps(catalog, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        checksum = sha256_file(payload)
        catalog_checksum = sha256_file(catalog_path)
        sums = checksum + "  payload.tar.gz\n" + catalog_checksum + "  catalog.json\n"
        with tarfile.open(output, "w") as bundle:
            bundle.add(payload, arcname="payload.tar.gz")
            bundle.add(catalog_path, arcname="catalog.json")
            info = tarfile.TarInfo("SHA256SUMS")
            data = sums.encode("utf-8")
            info.size = len(data)
            info.mtime = int(time.time())
            import io
            bundle.addfile(info, io.BytesIO(data))
        print("Backup created: " + str(output))
        print("Entries: " + str(len(entries)) + "; files: " + str(catalog["file_count"]))
        print("Bundle bytes: " + str(output.stat().st_size))
        print("Bundle SHA-256: " + sha256_file(output))
        print("NOTE: live filesystem backup is crash-consistent, not application-consistent.")
        print("Quiesce databases/services or use filesystem snapshots for production consistency.")
    finally:
        payload.unlink(missing_ok=True)
        catalog_path.unlink(missing_ok=True)


def unpack_bundle(archive, work):
    with tarfile.open(archive, "r:gz") as bundle:
        names = set(bundle.getnames())
        required = {"payload.tar.gz", "catalog.json", "SHA256SUMS"}
        if not required.issubset(names):
            raise RuntimeError("Not a valid TapeDrive bundle; required members missing.")
        for name in required:
            member = bundle.getmember(name)
            if not member.isfile():
                raise RuntimeError("Invalid bundle member: " + name)
            if member.size > 1024 * 1024 * 1024 * 1024:
                raise RuntimeError("Unreasonable member size: " + name)
            src = bundle.extractfile(member)
            if src is None:
                raise RuntimeError("Cannot read bundle member: " + name)
            with open(work / name, "wb") as out:
                shutil.copyfileobj(src, out)
    expected = {}
    for line in (work / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            expected[parts[1]] = parts[0]
    for name in ("payload.tar.gz", "catalog.json"):
        if name not in expected:
            raise RuntimeError("Checksum entry missing: " + name)
        if sha256_file(work / name) != expected[name]:
            raise RuntimeError("Checksum mismatch: " + name)
    catalog = json.loads((work / "catalog.json").read_text(encoding="utf-8"))
    if catalog.get("format") != "MatrixFlow TapeDrive":
        raise RuntimeError("Catalog format mismatch.")
    return catalog


def verify_backup(args):
    archive = Path(args.archive).resolve()
    with tempfile.TemporaryDirectory(prefix="matrixflow-verify-") as tmp:
        catalog = unpack_bundle(archive, Path(tmp))
        with tarfile.open(Path(tmp) / "payload.tar.gz", "r:gz") as payload:
            payload_names = set(payload.getnames())
            for item in catalog["entries"]:
                if item["type"] in ("file", "directory", "symlink") and item["path"] not in payload_names:
                    raise RuntimeError("Catalog entry missing from payload: " + item["path"])
        print("TapeDrive archive integrity: PASS")
        print("Catalog entries: " + str(catalog["entry_count"]))
        print("Files: " + str(catalog["file_count"]))
        print("Created UTC: " + catalog["created_utc"])
        print("Archive SHA-256: " + sha256_file(archive))


def restore_backup(args):
    archive = Path(args.archive).resolve()
    target = Path(args.target).resolve()
    if target == Path("/") or target == Path("/home") or target == Path("/etc") or target == Path("/usr"):
        raise RuntimeError("Unsafe restore target refused: " + str(target))
    if target.exists() and any(target.iterdir()):
        raise RuntimeError("Restore target must be empty: " + str(target))
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="matrixflow-restore-") as tmp:
        work = Path(tmp)
        catalog = unpack_bundle(archive, work)
        print("Extracting into staging directory: " + str(target))
        with tarfile.open(work / "payload.tar.gz", "r:gz") as payload:
            # Validate paths before extraction; data filter blocks unsafe links/devices.
            for member in payload.getmembers():
                name = Path(member.name)
                if name.is_absolute() or ".." in name.parts:
                    raise RuntimeError("Unsafe archive path refused: " + member.name)
            payload.extractall(target, filter="data")
        # Restore recorded ownership and basic mode/time metadata after extraction.
        # ACLs, xattrs, device nodes and boot sectors are outside this first format.
        for item in sorted(catalog["entries"], key=lambda x: x["path"].count("/"), reverse=True):
            path = target / item["path"]
            if not path.exists() and not path.is_symlink():
                continue
            try:
                if hasattr(os, "chown"):
                    os.chown(path, item["uid"], item["gid"], follow_symlinks=False)
                if item["type"] != "symlink":
                    os.chmod(path, item["mode"], follow_symlinks=False)
                os.utime(path, ns=(item["mtime_ns"], item["mtime_ns"]), follow_symlinks=False)
            except (PermissionError, OSError) as exc:
                print("WARNING: metadata restore failed for " + str(path) + ": " + str(exc), file=sys.stderr)
        print("Restored " + str(catalog["entry_count"]) + " catalog entries.")
        print("Recovered root tree: " + str(target))
        print("This is a staging restore. Review it before a rescue-media cutover.")
        print("Bootloader, EFI partitions, kernel/hypervisor and hardware setup need separate handling.")


def main():
    parser = argparse.ArgumentParser(description="MatrixFlow tape-style Linux backup and restore")
    sub = parser.add_subparsers(dest="command", required=True)
    backup = sub.add_parser("backup", help="create a full filesystem archive")
    backup.add_argument("--root", default="/", help="filesystem root to capture (default: /)")
    backup.add_argument("--output", required=True, help="output .mftape path")
    backup.add_argument("--exclude", action="append", help="additional relative path to exclude")
    backup.set_defaults(func=make_backup)
    verify = sub.add_parser("verify", help="verify archive checksum and catalog")
    verify.add_argument("archive")
    verify.set_defaults(func=verify_backup)
    restore = sub.add_parser("restore", help="restore into a separate empty directory")
    restore.add_argument("archive")
    restore.add_argument("--target", required=True)
    restore.set_defaults(func=restore_backup)
    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as exc:
        print("TapeDrive ERROR: " + str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
