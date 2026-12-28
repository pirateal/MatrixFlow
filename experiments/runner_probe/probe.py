#!/usr/bin/env python3
"""Fast, read-only inventory of the GitHub-hosted runner assigned to this job."""
# Inventory revision: Windows source download bypasses repository colon-path checkout limitations.
import json, os, platform, shutil, subprocess
from pathlib import Path
def run(args):
    try:
        p=subprocess.run(args,capture_output=True,text=True,timeout=8)
        return (p.stdout or p.stderr).strip()[:12000]
    except Exception as e: return "unavailable: "+str(e)
def linux_cache():
    out=[]; root=Path("/sys/devices/system/cpu/cpu0/cache")
    if root.exists():
        for p in sorted(root.glob("index*")):
            try: out.append({k:(p/k).read_text().strip() for k in ("level","type","size","coherency_line_size","ways_of_associativity","number_of_sets") if (p/k).exists()})
            except Exception: pass
    return out
def linux_mem():
    try:
        m={}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k,v=line.split(":",1); m[k]=v.strip()
        return {"MemTotal":m.get("MemTotal"),"MemAvailable":m.get("MemAvailable"),"SwapTotal":m.get("SwapTotal")}
    except Exception: return {}
def win_cim():
    ps="Get-CimInstance Win32_Processor | Select Name,Manufacturer,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json -Compress; Get-CimInstance Win32_ComputerSystem | Select TotalPhysicalMemory,Model,Manufacturer | ConvertTo-Json -Compress; Get-CimInstance Win32_CacheMemory | Select Level,InstalledSize,MaxCacheSize | ConvertTo-Json -Compress; Get-CimInstance Win32_VideoController | Select Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress; Get-Volume | Select DriveLetter,FileSystemLabel,Size,SizeRemaining | ConvertTo-Json -Compress"
    return run(["powershell","-NoProfile","-Command",ps])
system=platform.system()
data={"runner":{k:os.environ.get(k) for k in ["RUNNER_NAME","RUNNER_OS","RUNNER_ARCH","ImageOS","ImageVersion","GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","GITHUB_WORKFLOW","GITHUB_JOB"]},
"os":{"system":system,"release":platform.release(),"version":platform.version(),"machine":platform.machine(),"platform":platform.platform()},
"cpu":{"logical_cpus":os.cpu_count(),"processor":platform.processor()},
"memory":{},"cache":[],"gpu":{},"storage":{},"network_interfaces":[],"virtualization":{},
"tools":{x:shutil.which(x) for x in ["cc","clang","gcc","cmake","ninja","docker","qemu-system-x86_64","qemu-system-aarch64","nvidia-smi","rocminfo","lspci","lsblk","sysctl","powershell"]}}
if system=="Linux":
    data["cpu"]["lscpu"]=run(["lscpu"]); data["memory"]=linux_mem(); data["cache"]=linux_cache()
    data["storage"]={"lsblk":run(["lsblk","-b","-o","NAME,TYPE,SIZE,ROTA,MODEL,MOUNTPOINT"])}
    data["gpu"]={"nvidia_smi":run(["nvidia-smi","-q"]),"pci_display":run(["sh","-c","lspci 2>/dev/null | grep -Ei 'vga|3d|display' || true"])}
    data["virtualization"]={"detect":run(["systemd-detect-virt"]),"cpu_flags":run(["sh","-c","grep -m1 '^flags' /proc/cpuinfo"])}
    data["network_interfaces"]=run(["sh","-c","ip -brief link 2>/dev/null || cat /proc/net/dev"])
elif system=="Darwin":
    keys=["machdep.cpu.brand_string","hw.ncpu","hw.physicalcpu","hw.logicalcpu","hw.memsize","hw.l1icachesize","hw.l1dcachesize","hw.l2cachesize","hw.l3cachesize","kern.osproductversion"]
    data["mac_sysctl"]={k:run(["sysctl","-n",k]) for k in keys}; data["cache"]=data["mac_sysctl"]
    data["memory"]={"vm_stat":run(["vm_stat"])}; data["gpu"]={"displays":run(["system_profiler","SPDisplaysDataType"])}
    data["storage"]={"diskutil":run(["diskutil","list"])}; data["network_interfaces"]=run(["ifconfig"])
    data["virtualization"]={"hypervisor_support":run(["sysctl","-n","kern.hv_support"])}
elif system=="Windows":
    data["windows_cim"]=win_cim(); data["memory"]={"systeminfo":run(["systeminfo"])}
    data["gpu"]={"controllers":run(["powershell","-NoProfile","-Command","Get-CimInstance Win32_VideoController | Select Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress"])}
    data["storage"]={"disks":run(["powershell","-NoProfile","-Command","Get-Disk | Select Number,FriendlyName,BusType,Size | ConvertTo-Json -Compress"])}
    data["network_interfaces"]=run(["powershell","-NoProfile","-Command","Get-NetAdapter | Select Name,InterfaceDescription,Status,LinkSpeed | ConvertTo-Json -Compress"])
print(json.dumps(data,indent=2))
