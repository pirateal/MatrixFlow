#!/usr/bin/env python3
"""Read-only, bounded cross-platform hardware and sensor probe."""
import argparse, json, os, platform, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

def cmd(args, timeout=6):
    try:
        p=subprocess.run(args,capture_output=True,text=True,timeout=timeout)
        return {"returncode":p.returncode,"stdout":(p.stdout or "")[:12000],"stderr":(p.stderr or "")[:2000]}
    except Exception as e: return {"unavailable":str(e)}

def read(path):
    try: return Path(path).read_text().strip()
    except Exception: return None

def snapshot():
    system=platform.system()
    d={"utc":datetime.now(timezone.utc).isoformat(),"os":platform.platform(),
       "machine":platform.machine(),"processor":platform.processor(),"logical_cpus":os.cpu_count(),
       "cpu":{},"memory":{},"cache":[],"sensors":{"thermal_zones":[],"hwmon":[],"commands":{}},
       "gpu":{},"storage":{},"network":{},"virtualization":{}}
    if system=="Linux":
        d["cpu"]={"lscpu":cmd(["lscpu"]),"cpuinfo":cmd(["sh","-c","grep -m8 -E 'model name|Hardware|Features|flags' /proc/cpuinfo"]),
                  "frequency_khz":[read(p) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq") if read(p)]}
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.split(":")[0] in ["MemTotal","MemAvailable","SwapTotal","SwapFree"]: d["memory"][line.split(":")[0]]=line.split(":",1)[1].strip()
        except Exception: pass
        for p in sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index*")):
            d["cache"].append({k:read(p/k) for k in ["level","type","size","coherency_line_size","ways_of_associativity","number_of_sets"]})
        for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
            d["sensors"]["thermal_zones"].append({"zone":p.name,"type":read(p/"type"),"temp_millidegrees_c":read(p/"temp")})
        for p in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
            h={"device":p.name,"name":read(p/"name"),"readings":[]}
            for f in sorted(p.glob("*_input")):
                stem=f.name[:-6]; h["readings"].append({"channel":stem,"value":read(f),"label":read(p/(stem+"_label"))})
            d["sensors"]["hwmon"].append(h)
        d["sensors"]["commands"]={"sensors":cmd(["sensors","-j"])}
        d["gpu"]={"nvidia_smi":cmd(["nvidia-smi","-q"]),"rocm_smi":cmd(["rocm-smi"]),"pci":cmd(["lspci"])}
        d["storage"]={"block_devices":cmd(["lsblk","-b","-o","NAME,TYPE,SIZE,ROTA,MODEL,TRAN,MOUNTPOINT"]),"filesystem":cmd(["df","-hT"])}
        d["network"]={"interfaces":cmd(["ip","-s","-brief","link"]),"routes":cmd(["ip","route"])}
        d["virtualization"]={"detect":cmd(["systemd-detect-virt"])}
    elif system=="Darwin":
        d["cpu"]={"sysctl":cmd(["sysctl","-a"]),"features":cmd(["sysctl","machdep.cpu"])}
        d["memory"]={"vm_stat":cmd(["vm_stat"]),"physical_bytes":cmd(["sysctl","-n","hw.memsize"])}
        d["cache"]=[{"sysctl":cmd(["sysctl","-a"])}]
        d["sensors"]["commands"]={"thermal_ioreg":cmd(["ioreg","-r","-c","AppleSmartBattery"]),"powermetrics":cmd(["powermetrics","--samplers","smc","-n","1"],timeout=8)}
        d["gpu"]={"system_profiler":cmd(["system_profiler","SPDisplaysDataType"])}
        d["storage"]={"diskutil":cmd(["diskutil","list"]),"filesystem":cmd(["df","-h"])}
        d["network"]={"interfaces":cmd(["ifconfig"]),"routes":cmd(["netstat","-rn"])}
        d["virtualization"]={"sysctl":cmd(["sysctl","kern.hv_support"])}
    elif system=="Windows":
        ps="Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed; Get-CimInstance Win32_ComputerSystem | Format-List Manufacturer,Model,TotalPhysicalMemory; Get-CimInstance Win32_CacheMemory | Format-Table Level,InstalledSize,MaxCacheSize"
        d["cpu"]={"cim":cmd(["powershell","-NoProfile","-Command",ps])}
        d["memory"]={"cim":cmd(["powershell","-NoProfile","-Command","Get-CimInstance Win32_OperatingSystem | Format-List TotalVisibleMemorySize,FreePhysicalMemory"])}
        d["cache"]={"cim":cmd(["powershell","-NoProfile","-Command","Get-CimInstance Win32_CacheMemory | Format-List *"])}
        d["sensors"]["commands"]={"thermal_zone":cmd(["powershell","-NoProfile","-Command","Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature -ErrorAction SilentlyContinue | Format-List *"])}
        d["gpu"]={"video_controllers":cmd(["powershell","-NoProfile","-Command","Get-CimInstance Win32_VideoController | Format-List Name,AdapterRAM,DriverVersion"]),"nvidia_smi":cmd(["nvidia-smi","-q"])}
        d["storage"]={"disks":cmd(["powershell","-NoProfile","-Command","Get-PhysicalDisk | Format-Table FriendlyName,MediaType,Size,HealthStatus"]),"volumes":cmd(["powershell","-NoProfile","-Command","Get-Volume | Format-Table DriveLetter,FileSystem,Size,SizeRemaining"])}
        d["network"]={"adapters":cmd(["powershell","-NoProfile","-Command","Get-NetAdapter | Format-Table Name,InterfaceDescription,LinkSpeed,Status"]),"ip":cmd(["ipconfig","/all"])}
        d["virtualization"]={"computer":cmd(["powershell","-NoProfile","-Command","Get-CimInstance Win32_ComputerSystem | Format-List HypervisorPresent,Model,Manufacturer"])}
    return d

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--repeats",type=int,default=3); ap.add_argument("--interval",type=float,default=5); a=ap.parse_args()
    repeats=max(1,min(5,a.repeats)); interval=max(1,min(15,a.interval)); out=Path("hardware-probe-output"); out.mkdir(exist_ok=True)
    samples=[]
    for i in range(repeats):
        s=snapshot(); s["sample"]=i+1; samples.append(s)
        print(json.dumps({"sample":i+1,"os":platform.system(),"machine":s["machine"],"logical_cpus":s["logical_cpus"],"sensor_groups":len(s["sensors"]["commands"])}),flush=True)
        if i+1<repeats: time.sleep(interval)
    result={"schema":"matrixflow.hardware-probe.v2","runner_env":{k:os.getenv(k) for k in ["RUNNER_NAME","RUNNER_OS","RUNNER_ARCH","ImageOS","ImageVersion","GITHUB_RUN_ID","GITHUB_JOB"]},"repeats":repeats,"interval_seconds":interval,"samples":samples}
    (out/"hardware-probe.json").write_text(json.dumps(result,indent=2)); print("Probe complete",flush=True)
if __name__=="__main__": main()
