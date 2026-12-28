#!/usr/bin/env python3
"""Read-only Linux runner hardware inventory; records guest-visible capabilities."""
import argparse, json, os, platform, shutil, socket, subprocess
from pathlib import Path

def read(path):
    try: return Path(path).read_text().strip()
    except Exception: return ""

def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=5)
        return p.stdout.strip() if p.returncode == 0 else ""
    except Exception: return ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    cpuinfo = read("/proc/cpuinfo")
    model = next((line.split(":",1)[1].strip() for line in cpuinfo.splitlines()
                  if line.lower().startswith(("model name", "hardware"))), "unknown")
    lscpu_output = command(["lscpu"])
    if model == "unknown":
        model = next((line.split(":", 1)[1].strip() for line in lscpu_output.splitlines()
                      if line.lower().startswith(("model name:", "hardware:"))), "unknown")
    caches = []
    for d in sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index*")):
        caches.append({"level":read(d/"level"),"type":read(d/"type"),
                       "size":read(d/"size"),"shared_cpu_list":read(d/"shared_cpu_list")})
    mem = {}
    for line in read("/proc/meminfo").splitlines():
        p=line.split()
        if len(p)>1 and p[0] in ("MemTotal:","MemAvailable:","SwapTotal:"):
            mem[p[0][:-1].lower()+"_bytes"]=int(p[1])*1024
    try:
        disk=shutil.disk_usage("/")
        storage={"root_total_bytes":disk.total,"root_free_bytes":disk.free}
    except Exception: storage={}
    nets=[]
    for d in sorted(Path("/sys/class/net").glob("*")):
        if d.name=="lo": continue
        nets.append({"interface":d.name,"state":read(d/"operstate"),
                     "carrier":read(d/"carrier"),"speed_mbps":read(d/"speed")})
    temps=[]
    for d in Path("/sys/class/hwmon").glob("hwmon*"):
        for p in d.glob("temp*_input"):
            raw=read(p)
            if raw.isdigit():
                temps.append({"sensor":read(d/"name"),"channel":p.name,
                              "temperature_c":int(raw)/1000,
                              "label":read(p.with_name(p.name.replace("_input","_label")))})
    try: disk_info=storage
    except NameError: disk_info={}
    report={"schema_version":1,"hostname":socket.gethostname(),
      "platform":platform.platform(),"kernel":platform.release(),
      "python":platform.python_version(),
      "cpu":{"model":model,"architecture":platform.machine(),
             "logical_cpus":os.cpu_count(),"cache":caches,"lscpu":lscpu_output},
      "memory":mem,"storage":disk_info,"network_interfaces":nets,
      "temperature_sensors":temps,
      "tools":{"nvidia_smi":command(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"])},
      "limitations":["Guest-visible hardware may differ from physical host hardware.",
       "Cache and temperature data are included only when exposed by the runner.",
       "Interface speed is not a network throughput measurement."]}
    with open(args.output,"w",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
