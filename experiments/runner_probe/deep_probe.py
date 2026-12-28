#!/usr/bin/env python3
"""Read-only, bounded hardware and sensor probe for GitHub-hosted Linux runners."""
import argparse, json, os, platform, shutil, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

def cmd(args, timeout=5):
    try:
        p=subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return {"returncode":p.returncode,"stdout":(p.stdout or "")[:10000],"stderr":(p.stderr or "")[:2000]}
    except Exception as e:
        return {"unavailable":str(e)}

def read(path):
    try: return Path(path).read_text().strip()
    except Exception as e: return None

def snapshot():
    d={"utc":datetime.now(timezone.utc).isoformat(),"os":platform.platform(),
       "machine":platform.machine(),"processor":platform.processor(),"logical_cpus":os.cpu_count(),
       "cpu":{"lscpu":cmd(["lscpu"]),"cpuinfo_model":None,"frequency_khz":[]},
       "memory":{},"cache":[],"sensors":{"thermal_zones":[],"hwmon":[],"commands":{}},
       "gpu":{},"storage":{},"network":{},"virtualization":{}}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name","hardware","cpu implementer","cpu part")):
                d["cpu"]["cpuinfo_model"]=line.split(":",1)[-1].strip(); break
    except Exception: pass
    for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
        v=read(p)
        if v: d["cpu"]["frequency_khz"].append(v)
    for p in sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index*")):
        d["cache"].append({k:read(p/k) for k in ["level","type","size","coherency_line_size","ways_of_associativity","number_of_sets"]})
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if any(line.startswith(k+":") for k in ["MemTotal","MemAvailable","SwapTotal","SwapFree"]):
                d["memory"][line.split(":")[0]]=line.split(":",1)[1].strip()
    except Exception: pass
    for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        d["sensors"]["thermal_zones"].append({"zone":p.name,"type":read(p/"type"),"temp_millidegrees_c":read(p/"temp")})
    for p in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        h={"device":p.name,"name":read(p/"name"),"readings":[]}
        for f in sorted(p.glob("*_input")):
            stem=f.name[:-6]
            h["readings"].append({"channel":stem,"value":read(f),
                "label":read(p/(stem+"_label"))})
        d["sensors"]["hwmon"].append(h)
    d["sensors"]["commands"]["sensors"]=cmd(["sensors","-j"])
    d["sensors"]["commands"]["thermal_print"]=cmd(["sh","-c","for f in /sys/class/thermal/thermal_zone*/temp; do echo $f:$(cat $f 2>/dev/null); done"])
    d["gpu"]={"nvidia_smi":cmd(["nvidia-smi","-q"]),"rocm_smi":cmd(["rocm-smi"]),"pci_display":cmd(["sh","-c","lspci 2>/dev/null | grep -Ei 'vga|3d|display|ethernet|infiniband' || true"])}
    d["storage"]={"lsblk":cmd(["lsblk","-b","-o","NAME,TYPE,SIZE,ROTA,MODEL,TRAN,MOUNTPOINT"]),"df":cmd(["df","-hT"])}
    d["network"]={"interfaces":cmd(["sh","-c","ip -s -brief link 2>/dev/null || cat /proc/net/dev"]),
                  "routes":cmd(["ip","route"]),"ethtool":cmd(["sh","-c","for n in /sys/class/net/*; do echo $n; cat $n/speed 2>/dev/null; cat $n/duplex 2>/dev/null; done"])}
    d["virtualization"]={"detect":cmd(["systemd-detect-virt"]),"cpu_flags":cmd(["sh","-c","grep -m1 '^flags\|^Features' /proc/cpuinfo"])}
    return d

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--interval",type=float,default=5)
    a=ap.parse_args()
    repeats=max(1,min(5,a.repeats)); interval=max(1,min(15,a.interval))
    out=Path("hardware-probe-output"); out.mkdir(exist_ok=True)
    runs=[]
    for i in range(repeats):
        s=snapshot(); s["sample"]=i+1; runs.append(s)
        print(json.dumps({"sample":i+1,"machine":s["machine"],"logical_cpus":s["logical_cpus"],
                          "thermal_zones":len(s["sensors"]["thermal_zones"]),
                          "hwmon_devices":len(s["sensors"]["hwmon"])}),flush=True)
        if i+1<repeats: time.sleep(interval)
    result={"schema":"matrixflow.hardware-probe.v1","runner_env":{k:os.getenv(k) for k in
        ["RUNNER_NAME","RUNNER_OS","RUNNER_ARCH","ImageOS","ImageVersion","GITHUB_RUN_ID","GITHUB_JOB"]},
        "repeats":repeats,"interval_seconds":interval,"samples":runs}
    (out/"hardware-probe.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"event":"probe_complete","samples":repeats,"output":"hardware-probe-output/hardware-probe.json"}),flush=True)
if __name__=="__main__": main()
