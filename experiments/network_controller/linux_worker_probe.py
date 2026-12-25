#!/usr/bin/env python3
"""Report and validate the Linux OS and resource envelope of an MF worker."""
import argparse, json, os, platform, shutil, subprocess
from pathlib import Path

def read(path):
    try: return Path(path).read_text(encoding="utf-8",errors="replace").strip()
    except OSError: return ""

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker-id",required=True)
    a=p.parse_args()
    if platform.system()!="Linux" or not Path("/proc/version").exists():
        raise SystemExit("MF_VNUMA_LINUX_OS_CHECK=FAIL")
    release={}
    for line in read("/etc/os-release").splitlines():
        if "=" in line:
            k,v=line.split("=",1); release[k]=v.strip().strip('"')
    cpu_lines=[x.split(":",1)[1].strip() for x in read("/proc/cpuinfo").splitlines()
               if x.lower().startswith("model name") and ":" in x]
    mem={}
    for line in read("/proc/meminfo").splitlines():
        parts=line.split()
        if len(parts)>=2 and parts[0].endswith(":"):
            try: mem[parts[0][:-1]]=int(parts[1])*1024
            except ValueError: pass
    cgroup=None
    for path in ("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        value=read(path)
        if value and value!="max":
            try:
                n=int(value)
                if n<2**60: cgroup=n; break
            except ValueError: pass
    disk=shutil.disk_usage("/")
    virt="unknown"
    try:
        r=subprocess.run(["systemd-detect-virt"],capture_output=True,text=True,timeout=3)
        virt=r.stdout.strip() or ("none" if r.returncode==1 else "unknown")
    except (OSError,subprocess.TimeoutExpired): pass
    report={
      "worker":a.worker_id,"os":"Linux","distribution":release.get("PRETTY_NAME","unknown"),
      "kernel":platform.release(),"architecture":platform.machine(),"virtualization":virt,
      "cpu_model":cpu_lines[0] if cpu_lines else platform.processor() or "unknown",
      "logical_processors":os.cpu_count() or 0,
      "ram_visible_bytes":mem.get("MemTotal"),"ram_available_bytes":mem.get("MemAvailable"),
      "cgroup_memory_limit_bytes":cgroup,"root_disk_total_bytes":disk.total,
      "root_disk_free_bytes":disk.free,"python":platform.python_version()
    }
    print("MF_VNUMA_LINUX_WORKER="+json.dumps(report,sort_keys=True))
    print("MF_VNUMA_LINUX_OS_CHECK=PASS")
    if report["architecture"] not in ("x86_64","amd64"):
        raise SystemExit("MF_VNUMA_X86_64_CHECK=FAIL")
    print("MF_VNUMA_X86_64_CHECK=PASS")

if __name__=="__main__": main()
