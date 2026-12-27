#!/usr/bin/env python3
"""MHRF RDMA provider and port qualification probe.

This probe separates kernel-visible RDMA devices, userspace verbs providers,
GID/netdev mapping and readiness for an RDMA-CM perftest. A local ACTIVE link
does not imply that a second worker is reachable.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def run(command: list[str], timeout: float = 10.0) -> dict[str, Any]:
    try:
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, timeout=timeout, check=False)
        return {"available": True, "returncode": result.returncode,
                "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc), "stdout": "", "stderr": ""}


def read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def parse_rdma_link(text: str) -> list[dict[str, Any]]:
    links = []
    pattern = re.compile(
        r"link\s+(?P<device>[^/\s]+)/(?P<port>\d+)\s+"
        r"state\s+(?P<state>\S+)\s+physical_state\s+(?P<physical>\S+)"
        r"(?:\s+netdev\s+(?P<netdev>\S+))?"
    )
    for line in text.splitlines():
        match = pattern.search(line)
        if match:
            row = match.groupdict()
            row["port"] = int(row["port"])
            links.append(row)
    return links


def parse_ibv_devices(text: str) -> list[str]:
    devices = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].lower() not in ("device", "------"):
            if re.fullmatch(r"[A-Za-z0-9_.-]+", fields[0]):
                devices.append(fields[0])
    return sorted(set(devices))


def parse_gid_tool_output(text: str) -> dict[str, list[dict[str, Any]]]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return {}
    result: dict[str, list[dict[str, Any]]] = {}
    for device in payload.get("devices", []):
        name = str(device.get("name", ""))
        if not name:
            continue
        rows = []
        for gid in device.get("gids", []):
            rows.append({
                "port": int(gid.get("port", 1)),
                "index": int(gid.get("index", -1)),
                "type": str(gid.get("type", "unknown")),
                "netdev": gid.get("netdev"),
                "ifindex": int(gid.get("ifindex", 0)),
                "address_family": str(gid.get("address_family", "unknown")),
                "usable": True,
                "private_ipv4_assigned": interface_has_private_ipv4(gid.get("netdev")),
            })
        result[name] = [row for row in rows if row["index"] >= 0]
    return result


def interface_has_private_ipv4(interface: str | None) -> bool:
    if not interface:
        return False
    result = run(["ip", "-j", "-4", "addr", "show", "dev", interface])
    if result.get("returncode") != 0:
        return False
    try:
        rows = json.loads(result.get("stdout", "[]"))
    except json.JSONDecodeError:
        return False
    import ipaddress
    for row in rows:
        for item in row.get("addr_info", []):
            try:
                addr = ipaddress.ip_address(item.get("local", ""))
            except ValueError:
                continue
            if addr.version == 4 and addr.is_private and not addr.is_loopback:
                return True
    return False


def parse_gid_entries(device_root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for port_dir in sorted((device_root / "ports").glob("*")):
        port = port_dir.name
        gid_dir = port_dir / "gids"
        type_dir = port_dir / "gid_attrs/types"
        netdev_dir = port_dir / "gid_attrs/ndevs"
        for gid_path in sorted(gid_dir.glob("*"), key=lambda p: int(p.name) if p.name.isdigit() else 999999):
            if not gid_path.name.isdigit():
                continue
            index = int(gid_path.name)
            gid = read_text(gid_path) or ""
            gid_type = read_text(type_dir / str(index)) or "unknown"
            netdev = read_text(netdev_dir / str(index))
            if not gid or gid in ("::", "0.0.0.0", "0000:0000:0000:0000:0000:0000:0000:0000"):
                continue
            import ipaddress
            try:
                parsed_gid = ipaddress.ip_address(gid)
                family = "ipv4_mapped" if parsed_gid.version == 6 and parsed_gid.ipv4_mapped else (
                    "ipv4" if parsed_gid.version == 4 else "ipv6"
                )
            except ValueError:
                family = "unknown"
            entries.append({
                "port": int(port) if port.isdigit() else port,
                "index": index, "type": gid_type, "netdev": netdev,
                "address_family": family, "usable": True,
            })
    return entries


def choose_gid(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not entries:
        return None

    def score(item: dict[str, Any]) -> tuple[int, int, int, int, int]:
        kind = str(item.get("type", "")).lower()
        family = str(item.get("address_family", "")).lower()
        return (
            3 if "roce v2" in kind else 2 if "roce v1" in kind else 1,
            3 if family == "ipv4_mapped" else 2 if family == "ipv4" else 1 if family == "ipv6" else 0,
            1 if item.get("private_ipv4_assigned") else 0,
            1 if item.get("netdev") else 0,
            -int(item.get("index", 999999)),
        )
    return sorted(entries, key=score, reverse=True)[0]


def _provider_libraries(ldconfig_text: str) -> dict[str, bool]:
    text = ldconfig_text.lower()
    return {
        "libibverbs": "libibverbs.so" in text,
        "libmana_provider": "libmana-rdmav" in text,
        "libmlx5_provider": "libmlx5-rdmav" in text,
        "librdmacm": "librdmacm.so" in text,
    }




def parse_ibv_devinfo_gids(text: str, device_name: str,
                           fallback_netdev: str | None = None) -> list[dict[str, Any]]:
    """Parse GID metadata from ibv_devinfo -v or -e without retaining GID values."""
    import ipaddress

    gids: list[dict[str, Any]] = []
    current_device: str | None = None
    current_port = 1
    table_index = 0
    seen: set[tuple[int, str]] = set()

    def add(index: int, raw_gid: str, line: str) -> None:
        try:
            parsed = ipaddress.ip_address(raw_gid.strip().strip(",;"))
        except ValueError:
            return
        if parsed.is_unspecified:
            return
        lower = line.lower()
        if "roce v2" in lower:
            gid_type = "RoCE v2"
        elif "roce v1" in lower or "ib/roce v1" in lower:
            gid_type = "RoCE v1"
        elif isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
            gid_type = "RoCE v2 (IPv4-mapped GID; inferred)"
        elif isinstance(parsed, ipaddress.IPv6Address) and parsed.is_link_local:
            gid_type = "link-local (RoCE version unknown)"
        else:
            gid_type = "unknown"
        key = (index, str(parsed))
        if key in seen:
            return
        seen.add(key)
        gids.append({
            "port": current_port, "index": index, "type": gid_type,
            "netdev": fallback_netdev, "usable": True,
        })

    for line in text.splitlines():
        match = re.search(r"\bhca_id:\s*(\S+)", line)
        if match:
            current_device = match.group(1)
            table_index = 0
            continue
        if re.search(r"\bport:\s*(\d+)", line):
            port_match = re.search(r"\bport:\s*(\d+)", line)
            if port_match:
                current_port = int(port_match.group(1))
            continue

        # Verbose format: GID[ 0]: <address>
        indexed = re.search(r"GID\[\s*(\d+)\s*\]:\s*(\S+)", line, re.I)
        if indexed and current_device in (None, device_name):
            if current_device is None:
                current_device = device_name
            add(int(indexed.group(1)), indexed.group(2), line)
            continue

        # Extended (-e) format prints rows with the device name and a GID,
        # followed by optional type and interface metadata; row order is GID index.
        fields = line.split()
        if fields and fields[0] == device_name:
            gid_token = next((field.strip(",;") for field in fields[1:]
                              if ":" in field and not field.lower().startswith("gid")), None)
            if gid_token:
                add(table_index, gid_token, line)
                table_index += 1

    return gids


def provider_files() -> dict[str, bool]:
    roots = [Path("/usr/lib"), Path("/lib")]
    paths = []
    for root in roots:
        paths.extend(root.glob("*/libibverbs/libmana-rdmav*.so*"))
        paths.extend(root.glob("*/libibverbs/libmlx5-rdmav*.so*"))
        paths.extend(root.glob("libibverbs/libmana-rdmav*.so*"))
        paths.extend(root.glob("libibverbs/libmlx5-rdmav*.so*"))
    names = [p.name for p in paths]
    return {
        "libmana_provider": any("libmana-rdmav" in n for n in names),
        "libmlx5_provider": any("libmlx5-rdmav" in n for n in names),
    }

def _state_token(value: Any) -> str:
    """Normalize sysfs values like '4: ACTIVE' and '5: LinkUp'."""
    if value is None:
        return ""
    tokens = re.findall(r"[A-Za-z_]+", str(value).lower())
    return tokens[-1].replace("_", "") if tokens else ""


def classify(devices: list[dict[str, Any]], libs: dict[str, bool],
             perftest: dict[str, Any]) -> dict[str, Any]:
    if not devices:
        return {"state": "NO_KERNEL_RDMA_DEVICE",
                "detail": "No RDMA device is visible in sysfs."}
    usable = [d for d in devices if d.get("listed_by_ibv_devices")
              and d.get("ibv_devinfo_available")]
    if not usable:
        return {"state": "KERNEL_DEVICE_USERSPACE_UNAVAILABLE",
                "detail": "Kernel RDMA device exists but libibverbs could not open it."}
    ready = []
    for device in usable:
        name = device["name"]
        # ibv_devices listing plus a successful device-specific ibv_devinfo
        # call proves that libibverbs found and opened a userspace provider.
        # Provider .so lookup is diagnostic only; ldconfig does not always index
        # provider plug-ins installed in libibverbs subdirectories.
        active = any(
            _state_token(p.get("state")) == "active"
            and _state_token(p.get("physical_state")) == "linkup"
            for p in device.get("ports", [])
        ) or any(
            _state_token(l.get("state")) == "active"
            and _state_token(l.get("physical")) == "linkup"
            for l in device.get("rdma_link", [])
        )
        gid = choose_gid(device.get("gid_entries", []))
        if active and gid:
            ready.append({"device": name, "gid_index": gid["index"],
                          "gid_type": gid["type"], "netdev": gid.get("netdev"),
                          "gid_address_family": gid.get("address_family", "unknown"),
                          "private_ipv4_assigned": bool(gid.get("private_ipv4_assigned")),
                          "provider_opened_by_ibv_devinfo": True})
    if not ready:
        return {"state": "VERBS_DEVICE_NO_ACTIVE_ROCE_GID",
                "detail": "Userspace verbs opened a device, but no active port with a usable GID was found."}
    if not libs.get("librdmacm"):
        return {"state": "VERBS_READY_RDMACM_MISSING",
                "detail": "The userspace verbs provider is available but librdmacm is missing.",
                "candidate_devices": ready}
    if not perftest.get("available"):
        return {"state": "VERBS_READY_PERFTEST_MISSING",
                "detail": "A usable verbs/GID device exists, but ib_write_bw is unavailable.",
                "candidate_devices": ready}
    return {"state": "LOCAL_RDMA_READY",
            "detail": "Userspace verbs opened an active device with a usable GID and perftest is installed.",
            "candidate_devices": ready}


def collect(gid_tool: str | None = None) -> dict[str, Any]:
    rdma_links_result = run(["rdma", "link"])
    ibv_devices_result = run(["ibv_devices"])
    ibv_info = run(["ibv_devinfo", "-v"], timeout=20.0)
    ldconfig = run(["ldconfig", "-p"])
    provider_libraries = _provider_libraries(ldconfig.get("stdout", ""))
    provider_libraries.update(provider_files())
    sys_devices = sorted(p.name for p in Path("/sys/class/infiniband").glob("*"))
    verbs_devices = parse_ibv_devices(ibv_devices_result.get("stdout", ""))
    gid_tool_result = run([gid_tool]) if gid_tool else {"returncode": 127, "stdout": ""}
    gid_tool_entries = parse_gid_tool_output(gid_tool_result.get("stdout", ""))

    devices: list[dict[str, Any]] = []
    for name in sys_devices:
        root = Path("/sys/class/infiniband") / name
        driver_path = root / "device/driver"
        try:
            driver = driver_path.resolve().name if driver_path.exists() else None
        except OSError:
            driver = None
        ports = []
        for port_dir in sorted((root / "ports").glob("*")):
            port = port_dir.name
            ports.append({
                "port": int(port) if port.isdigit() else port,
                "state": read_text(port_dir / "state"),
                "physical_state": read_text(port_dir / "phys_state"),
                "link_layer": read_text(port_dir / "link_layer"),
                "gid_table_length": read_text(port_dir / "gid_tbl_len"),
            })
        gids = parse_gid_entries(root)
        device_info = run(["ibv_devinfo", "-v", "-d", name], timeout=15.0)
        links = [x for x in parse_rdma_link(rdma_links_result.get("stdout", ""))
                 if x["device"] == name]
        if not gids:
            gids = gid_tool_entries.get(name, [])
        if not gids and device_info.get("returncode") == 0:
            fallback_netdev = next((x.get("netdev") for x in links if x.get("netdev")), None)
            gids = parse_ibv_devinfo_gids(device_info.get("stdout", ""), name, fallback_netdev)
        for gid in gids:
            gid.setdefault("private_ipv4_assigned", interface_has_private_ipv4(gid.get("netdev")))
        devices.append({
            "name": name, "kernel_driver": driver,
            "rdma_link": links, "ports": ports,
            "gid_entries": gids, "preferred_gid": choose_gid(gids),
            "listed_by_ibv_devices": name in verbs_devices,
            "ibv_devinfo_returncode": device_info.get("returncode"),
            "ibv_devinfo_available": device_info.get("returncode") == 0,
            "ibv_devinfo_stderr": device_info.get("stderr") or device_info.get("error"),
            "ibv_devinfo_output": None,
        })

    perftest_help = run(["ib_write_bw", "--help"], timeout=10.0)
    help_text = (perftest_help.get("stdout", "") + "\n" + perftest_help.get("stderr", "")).lower()
    perftest = {
        "available": perftest_help.get("available", False)
                     and perftest_help.get("returncode") in (0, 1),
        "rdma_cm": "-r" in help_text or "rdma_cm" in help_text,
        "gid_index": "-x" in help_text or "gid" in help_text,
        "data_validation": "data_validation" in help_text,
        "help_excerpt": "\n".join((perftest_help.get("stdout") or perftest_help.get("stderr") or "").splitlines()[:80]),
    }

    fmt = "$" + "{binary:Package}=" + "$" + "{Version}" + chr(10)
    packages = run(["dpkg-query", "-W", "-f=" + fmt,
                    "rdma-core", "ibverbs-providers", "ibverbs-utils", "perftest"])
    modules = {
        "mana_ib": run(["modinfo", "mana_ib"]),
        "mlx5_ib": run(["modinfo", "mlx5_ib"]),
        "mlx5_core": run(["modinfo", "mlx5_core"]),
    }
    lspci = run(["lspci", "-Dnnk"])
    pci_lines = [
        line for line in (lspci.get("stdout") or "").splitlines()
        if any(term in line.lower() for term in
               ("mellanox", "connectx", "microsoft corporation device", "1414:00ba"))
    ]

    return {
        "schema_version": "mhrf.rdma-qualification.v1",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": platform.machine(),
        "kernel": run(["uname", "-r"]).get("stdout"),
        "userspace_packages": packages.get("stdout"),
        "provider_libraries": provider_libraries,
        "verbs_devices": verbs_devices,
        "sysfs_rdma_devices": sys_devices,
        "rdma_links": parse_rdma_link(rdma_links_result.get("stdout", "")),
        "rdma_link_command": rdma_links_result,
        "ibv_devices_command": {
            "available": ibv_devices_result.get("available"),
            "returncode": ibv_devices_result.get("returncode"),
            "device_count": len(verbs_devices),
        },
        "ibv_devinfo_command": {
            "available": ibv_info.get("available"),
            "returncode": ibv_info.get("returncode"),
            "stderr": ibv_info.get("stderr") or ibv_info.get("error"),
        },
        "devices": devices,
        "perftest": perftest,
        "kernel_modules": modules,
        "rdma_pci_devices": pci_lines,
        "classification": classify(devices, provider_libraries, perftest),
    }


def self_test() -> int:
    links = parse_rdma_link(
        "link manae_0/1 state ACTIVE physical_state LINK_UP\n"
        "link mana_0/1 state ACTIVE physical_state LINK_UP netdev eth0\n"
        "link mlx5_0/1 state DOWN physical_state DISABLED netdev enp1s0\n"
    )
    assert len(links) == 3
    assert links[1]["netdev"] == "eth0"
    assert links[2]["state"] == "DOWN"
    devices = parse_ibv_devices(
        "    device                 node GUID\n"
        "    ------                 ---------\n"
        "    mana_0                 0011223344556677\n"
        "    mlx5_0                 8899aabbccddeeff\n"
    )
    assert devices == ["mana_0", "mlx5_0"]
    entries = [
        {"index": 0, "type": "RoCE v1", "netdev": "eth0", "usable": True},
        {"index": 4, "type": "RoCE v2", "netdev": "eth0", "usable": True},
    ]
    assert choose_gid(entries)["index"] == 4
    assert _provider_libraries(
        "libmana-rdmav34.so libmlx5-rdmav50.so libibverbs.so"
    ) == {
        "libibverbs": True, "libmana_provider": True,
        "libmlx5_provider": True, "librdmacm": False,
    }
    print("MHRF_RDMA_PROBE_SELFTEST=PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("collect", "self-test"))
    parser.add_argument("--output")
    parser.add_argument("--gid-tool")
    args = parser.parse_args()
    if args.command == "self-test":
        return self_test()
    profile = collect(args.gid_tool)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "MHRF_RDMA_PROBE": "COMPLETE",
        "architecture": profile["architecture"],
        "sysfs_devices": profile["sysfs_rdma_devices"],
        "verbs_devices": profile["verbs_devices"],
        "classification": profile["classification"]["state"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
