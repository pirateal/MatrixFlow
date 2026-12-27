#!/usr/bin/env python3
"""Privacy-minimised UCX and RDMA transport inventory; no peer connections."""
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path


def run(args):
    if not shutil.which(args[0]):
        return {"available": False, "reason": "not_installed"}
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return {
            "available": True,
            "returncode": p.returncode,
            "stdout": p.stdout[:16000],
            "stderr": p.stderr[:4000],
        }
    except Exception as exc:
        return {"available": True, "error": type(exc).__name__ + ": " + str(exc)}


def read_text(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def main():
    rdma = []
    root = Path("/sys/class/infiniband")
    if root.exists():
        for device in sorted(root.iterdir()):
            ports = []
            for port in sorted((device / "ports").glob("*")):
                gids = port / "gids"
                gid_types = port / "gid_attrs" / "types"
                ports.append({
                    "port": port.name,
                    "state": read_text(port / "state"),
                    "phys_state": read_text(port / "phys_state"),
                    "rate": read_text(port / "rate"),
                    "link_layer": read_text(port / "link_layer"),
                    "gid_count": len(list(gids.glob("*"))) if gids.exists() else 0,
                    "gid_types": [read_text(item) for item in sorted(gid_types.glob("*"))]
                                 if gid_types.exists() else [],
                })
            rdma.append({"device": device.name, "ports": ports})

    result = {
        "sample_id": os.getenv("MFIF_SAMPLE_ID", "local"),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "ucx_version": run(["ucx_info", "-v"]),
        "ucx_devices": run(["ucx_info", "-d"]),
        "rdma_devices": rdma,
        "rdma_link": run(["rdma", "link", "show"]),
        "ibv_devices": run(["ibv_devices"]),
        "scope": "Inventory only. No RDMA peer, listener, tunnel or transfer is started.",
    }
    Path("ucx-probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
