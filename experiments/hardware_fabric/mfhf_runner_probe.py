#!/usr/bin/env python3
"""MatrixFlow Hardware Fabric: privacy-minimised GitHub runner topology probe."""
from __future__ import annotations
import argparse, json, os, platform, re, subprocess, sys, time
from pathlib import Path

def run(cmd, timeout=8):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return p.stdout.strip() if p.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""

def read_text(path):
    try: return path.read_text(errors="replace").strip()
    except OSError: return ""

def linux_probe():
    root = Path("/sys/devices/system/cpu")
    status = read_text(Path("/proc/self/status"))
    match = re.search(r"Cpus_allowed_list:\s*([^\n]+)", status)
    allowed = set()
    if match:
        for part in match.group(1).split(","):
            ends = part.split("-")
            allowed.update(range(int(ends[0]), int(ends[-1]) + 1))
    cpu_ids = sorted(int(p.name[3:]) for p in root.glob("cpu[0-9]*") if p.name[3:].isdigit())
    if allowed: cpu_ids = [c for c in cpu_ids if c in allowed]
    packages, cores = {}, set()
    for cpu in cpu_ids:
        base = root / f"cpu{cpu}" / "topology"
        package = read_text(base / "physical_package_id") or "unknown"
        core = read_text(base / "core_id") or str(cpu)
        packages.setdefault(package, []).append(cpu)
        cores.add((package, core))
    caches = {}
    for cpu in cpu_ids:
        for idx in (root / f"cpu{cpu}" / "cache").glob("index*"):
            level, typ = read_text(idx / "level"), read_text(idx / "type")
            if level == "3" and typ in ("Unified", "Data"):
                caches.setdefault(f"L{level}-{typ}", set()).add(read_text(idx / "shared_cpu_list") or str(cpu))
    node_root = Path("/sys/devices/system/node")
    nodes = sorted(p.name for p in node_root.glob("node[0-9]*") if p.name[4:].isdigit())
    distances = {n: read_text(node_root / n / "distance").split() for n in nodes if read_text(node_root / n / "distance")}
    cpuinfo = read_text(Path("/proc/cpuinfo"))
    model = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.lower().startswith(("model name", "hardware"))), platform.processor())
    flags_line = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.lower().startswith(("flags", "features"))), "")
    wanted = {"avx", "avx2", "avx512f", "avx512_vnni", "amx_tile", "amx_int8", "sse4_2", "neon", "asimd"}
    dmi_vendor = read_text(Path("/sys/class/dmi/id/sys_vendor"))
    dmi_product = read_text(Path("/sys/class/dmi/id/product_name"))
    meminfo = read_text(Path("/proc/meminfo"))
    mem_kb = next((int(x.split()[1]) for x in meminfo.splitlines() if x.startswith("MemTotal:")), 0)
    # PCIe and attached-device inventory. BDFs and link properties are useful;
    # serial numbers, MAC addresses and IP addresses are deliberately excluded.
    pci_devices = []
    pci_root = Path("/sys/bus/pci/devices")
    for dev in sorted(pci_root.iterdir()) if pci_root.exists() else []:
        def prop(name): return read_text(dev / name)
        cls = prop("class")
        driver = ""
        try: driver = (dev / "driver").resolve().name
        except OSError: pass
        pci_devices.append({
            "vendor_id": prop("vendor"), "device_id": prop("device"),
            "class_code": cls, "driver": driver,
            "link_speed_gt_s": prop("current_link_speed"),
            "link_width": prop("current_link_width"),
            "max_link_speed_gt_s": prop("max_link_speed"),
            "max_link_width": prop("max_link_width"),
            "iommu_group_present": (dev / "iommu_group").exists(),
        })
    net_devices = []
    for nic in sorted(Path("/sys/class/net").iterdir()) if Path("/sys/class/net").exists() else []:
        if nic.name == "lo": continue
        net_devices.append({
            "name": nic.name,
            "operstate": read_text(nic / "operstate"),
            "speed_mbps": read_text(nic / "speed"),
            "mtu": read_text(nic / "mtu"),
            "device_driver": (nic / "device" / "driver").resolve().name if (nic / "device" / "driver").exists() else "",
        })
    rdma_devices = []
    for dev in sorted(Path("/sys/class/infiniband").iterdir()) if Path("/sys/class/infiniband").exists() else []:
        rdma_devices.append({
            "device": dev.name,
            "node_type": read_text(dev / "node_type"),
            "ports": sorted(p.name for p in dev.glob("ports/*") if p.is_dir()),
        })
    accel_devices = []
    for dev in pci_devices:
        try: class_num = int((dev.get("class_code") or "0x0")[2:4], 16)
        except ValueError: class_num = 0
        if class_num in (0x03, 0x12, 0x13): # display, processing accelerator, accelerator
            accel_devices.append(dev)
    thunderbolt = sorted(p.name for p in Path("/sys/bus/thunderbolt/devices").glob("*")) if Path("/sys/bus/thunderbolt/devices").exists() else []
    usb4 = sorted(p.name for p in Path("/sys/bus/usb4/devices").glob("*")) if Path("/sys/bus/usb4/devices").exists() else []
    board_vendor = read_text(Path("/sys/class/dmi/id/board_vendor"))
    board_name = read_text(Path("/sys/class/dmi/id/board_name"))
    return {
        "os": platform.platform(), "architecture": platform.machine(), "cpu_model": model,
        "logical_cpus_visible": len(cpu_ids), "allowed_cpu_ids": cpu_ids,
        "visible_socket_ids": sorted(packages), "visible_socket_count": len(packages),
        "physical_cores_visible": len(cores), "logical_cpus_by_socket": {k: len(v) for k,v in packages.items()},
        "l3_cache_sharing_groups": {k: sorted(v) for k,v in caches.items()},
        "numa_nodes_visible": nodes, "numa_node_count": len(nodes), "numa_distances": distances,
        "memory_total_mib": round(mem_kb/1024), "simd_features": sorted(set(flags_line.split()) & wanted),
        "hypervisor_flag_visible": "hypervisor" in flags_line.split() or Path("/sys/hypervisor").exists(),
        "dmi_vendor": dmi_vendor, "dmi_product": dmi_product,
        "motherboard_vendor": board_vendor, "motherboard_model": board_name,
        "pci_device_count": len(pci_devices), "pci_devices": pci_devices,
        "accelerator_pci_devices": accel_devices, "network_interfaces": net_devices,
        "rdma_devices": rdma_devices, "thunderbolt_devices": thunderbolt, "usb4_devices": usb4,
        "topology_source": "Linux sysfs and /proc; guest-visible where virtualised"
    }

def windows_probe():
    ps = r"""
    $cpu = Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,SocketDesignation
    $cs = Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model,NumberOfProcessors,NumberOfLogicalProcessors,TotalPhysicalMemory,HypervisorPresent
    $nodes = @(Get-CimInstance Win32_NumaNode -ErrorAction SilentlyContinue | Select-Object NodeNumber)
    @{cpu=@($cpu); system=$cs; numa_nodes=$nodes} | ConvertTo-Json -Depth 5 -Compress
    """
    raw = run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], 15)
    data = json.loads(raw) if raw else {}
    cpus = data.get("cpu", [])
    if isinstance(cpus, dict): cpus = [cpus]
    system = data.get("system", {})
    return {
        "os": platform.platform(), "architecture": platform.machine(),
        "cpu_model": cpus[0].get("Name", "") if cpus else platform.processor(),
        "logical_cpus_visible": system.get("NumberOfLogicalProcessors", os.cpu_count() or 0),
        "visible_socket_count": system.get("NumberOfProcessors", len(cpus)),
        "physical_cores_visible": sum(int(c.get("NumberOfCores") or 0) for c in cpus),
        "logical_cpus_by_socket": {c.get("SocketDesignation", f"socket-{i}"): int(c.get("NumberOfLogicalProcessors") or 0) for i,c in enumerate(cpus)},
        "numa_node_count": len(data.get("numa_nodes", [])),
        "memory_total_mib": round(int(system.get("TotalPhysicalMemory") or 0)/(1024*1024)),
        "hypervisor_flag_visible": system.get("HypervisorPresent"),
        "dmi_vendor": system.get("Manufacturer", ""), "dmi_product": system.get("Model", ""),
        "topology_source": "Windows CIM; guest-visible where virtualised"
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="hardware-profile.json")
    ap.add_argument("--summarize")
    args = ap.parse_args()
    if args.summarize:
        profiles = []
        for path in sorted(Path(args.summarize).glob("*.json")):
            try:
                p = json.loads(path.read_text())
                if "probe_error" not in p: profiles.append(p)
            except (OSError, json.JSONDecodeError): pass
        groups = {}
        for p in profiles:
            key = f"{p.get('architecture')} | {p.get('cpu_model')} | {p.get('visible_socket_count','?')} socket(s) visible | {p.get('logical_cpus_visible')} threads"
            groups.setdefault(key, []).append(p)
        summary = {
            "profile_count": len(profiles),
            "groups": [{"profile": k, "samples": len(v), "sample_ids": [x.get("sample_id") for x in v]} for k,v in sorted(groups.items(), key=lambda kv:(-len(kv[1]),kv[0]))],
            "multi_socket_guest_visible_samples": [p.get("sample_id") for p in profiles if int(p.get("visible_socket_count") or 0)>1],
            "multi_numa_guest_visible_samples": [p.get("sample_id") for p in profiles if int(p.get("numa_node_count") or 0)>1],
            "important_limit": "Guest-visible topology only. One visible socket does not prove the physical host has one socket; a hypervisor may mask it."
        }
        print(json.dumps(summary, indent=2)); return 0
    try:
        data = linux_probe() if sys.platform.startswith("linux") else windows_probe() if sys.platform == "win32" else {
            "os": platform.platform(), "architecture": platform.machine(), "cpu_model": platform.processor(),
            "logical_cpus_visible": os.cpu_count() or 0, "topology_source": "limited platform fallback"
        }
        data.update({
            "sample_id": os.environ.get("MFHF_SAMPLE_ID", "local"),
            "runner_os": os.environ.get("RUNNER_OS", platform.system()),
            "runner_arch": os.environ.get("RUNNER_ARCH", platform.machine()),
            "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "measurement_scope": "OS-visible runner guest; not a claim about physical host topology"
        })
    except Exception as exc:
        data = {"sample_id": os.environ.get("MFHF_SAMPLE_ID", "local"), "probe_error": f"{type(exc).__name__}: {exc}"}
    Path(args.output).write_text(json.dumps(data, indent=2)+"\n")
    print(json.dumps(data, indent=2)); return 0

if __name__ == "__main__":
    raise SystemExit(main())
