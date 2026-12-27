#!/usr/bin/env python3
"""Inventory a single GitHub Actions runner and choose a safe CPU-only Ollama model."""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

def command(args):
    try:
        return subprocess.run(args, text=True, capture_output=True, timeout=15).stdout.strip()
    except Exception:
        return ""

def meminfo():
    values = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            values[key] = int(value.strip().split()[0]) * 1024
    except Exception:
        pass
    return values

def cpu_cache():
    found = {}
    root = Path("/sys/devices/system/cpu/cpu0/cache")
    if root.exists():
        for idx in sorted(root.glob("index*")):
            try:
                level = (idx / "level").read_text().strip()
                kind = (idx / "type").read_text().strip()
                size = (idx / "size").read_text().strip()
                shared = (idx / "shared_cpu_list").read_text().strip()
                found[f"L{level} {kind}"] = {"size": size, "shared_cpus": shared}
            except Exception:
                continue
    return found

def cpu_topology():
    text = command(["lscpu", "-p=CPU,CORE,SOCKET"])
    rows = [line for line in text.splitlines() if line and not line.startswith("#")]
    physical = set()
    for line in rows:
        parts = line.split(",")
        if len(parts) >= 3:
            physical.add((parts[2], parts[1]))
    return {"logical_cpus": os.cpu_count() or 1, "physical_cores_visible": len(physical) or None}

def choose_model(available_gb, override):
    if override and override != "auto":
        if not re.fullmatch(r"[A-Za-z0-9._:-]+", override):
            raise SystemExit("Invalid model name; use letters, digits, dot, underscore, colon or hyphen.")
        model = override
    elif available_gb >= 256:
        model = "qwen3.5:122b"
    elif available_gb >= 80:
        model = "qwen3.5:35b"
    elif available_gb >= 48:
        model = "qwen3.5:27b"
    elif available_gb >= 24:
        model = "qwen3.5:9b"
    else:
        model = "qwen3.5:4b"
    if available_gb >= 256:
        ctx = 65536
    elif available_gb >= 80:
        ctx = 32768
    elif available_gb >= 48:
        ctx = 32768
    elif available_gb >= 24:
        ctx = 16384
    else:
        ctx = 8192
    return model, ctx

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="auto")
    parser.add_argument("--output", default="runner-inventory")
    args = parser.parse_args()
    mem = meminfo()
    total_gb = round(mem.get("MemTotal", 0) / 1024**3, 2)
    avail_gb = round(mem.get("MemAvailable", mem.get("MemFree", 0)) / 1024**3, 2)
    topology = cpu_topology()
    threads = topology["logical_cpus"]
    model, context = choose_model(avail_gb, args.model)
    caches = cpu_cache()
    numa = sorted(p.name for p in Path("/sys/devices/system/node").glob("node[0-9]*"))
    flags = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags") or line.startswith("Features"):
                flags = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    disks = command(["lsblk", "-b", "-o", "NAME,SIZE,ROTA,TYPE,MOUNTPOINT"])
    data = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "cpu_model": platform.processor() or command(["bash", "-lc", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-"]).strip(),
        "cpu_topology": topology,
        "cpu_flags": flags,
        "cache": caches,
        "memory_total_gib": total_gb,
        "memory_available_gib_at_probe": avail_gb,
        "numa_nodes_visible": numa,
        "storage": disks,
        "selected_model": model,
        "ollama_num_threads": threads,
        "ollama_num_ctx": context,
        "gpu_visible": command(["bash", "-lc", "command -v nvidia-smi >/dev/null && nvidia-smi -L || true"]) or "none",
    }
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "inventory.json").write_text(json.dumps(data, indent=2) + "\n")
    lines = [
        "# MatrixFlow AI Resource Machine — Hardware Inventory", "",
        f"- CPU: {data['cpu_model'] or 'not reported'}",
        f"- Architecture: {data['architecture']}",
        f"- CPU topology: {threads} logical CPUs; {topology['physical_cores_visible'] or 'unknown'} physical cores visible",
        f"- RAM: {total_gb} GiB total; {avail_gb} GiB available at probe time",
        f"- NUMA nodes visible: {', '.join(numa) if numa else 'not exposed'}",
        f"- GPU: {data['gpu_visible']}",
        "", "## CPU cache visible to this VM", ""
    ]
    if caches:
        for name, item in caches.items():
            lines.append(f"- {name}: {item['size']} (shared CPUs: {item['shared_cpus']})")
    else:
        lines.append("- Cache topology was not exposed through sysfs.")
    lines += ["", "## Storage", "", "```text", disks or "not reported", "```",
              "", "## Automatic model selection", "",
              f"- Model: `{model}`",
              f"- Ollama threads: {threads}",
              f"- Context window setting: {context}",
              "", "Cache details are VM-visible topology, not proof of exclusive physical cache ownership.",
              "L1/L2/L3 are hardware-managed; the process benefits through normal CPU cache locality.",
              ""]
    (out / "inventory.md").write_text("\n".join(lines))
    env_file = os.environ.get("GITHUB_ENV")
    if env_file:
        with open(env_file, "a") as f:
            f.write(f"MODEL={model}\nOLLAMA_NUM_THREADS={threads}\nOLLAMA_NUM_CTX={context}\n")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("\n".join(lines) + "\n")
    print(json.dumps(data, indent=2))

if __name__ == "__main__":
    main()
