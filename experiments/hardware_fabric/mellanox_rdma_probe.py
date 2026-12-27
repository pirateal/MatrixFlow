#!/usr/bin/env python3
"""Read-only Mellanox/RDMA capability probe for GitHub-hosted Linux runners."""
import json, os, platform, shutil, subprocess, time
from pathlib import Path

def read(path):
    try: return Path(path).read_text().strip()
    except OSError: return ""

def cmd(args, timeout=12):
    if not shutil.which(args[0]):
        return {"available": False, "reason": "command_not_installed"}
    try:
        p = subprocess.run(args, text=True, capture_output=True, timeout=timeout)
        return {"available": True, "returncode": p.returncode,
                "stdout": p.stdout[:12000], "stderr": p.stderr[:4000]}
    except Exception as e:
        return {"available": True, "error": type(e).__name__ + ": " + str(e)}

def main():
    pci=[]
    root=Path("/sys/bus/pci/devices")
    if root.exists():
        for d in sorted(root.iterdir()):
            vendor=read(d/"vendor").lower()
            if vendor == "0x15b3":
                driver=""
                try: driver=(d/"driver").resolve().name
                except OSError: pass
                pci.append({"vendor":vendor,"device":read(d/"device"),
                    "class":read(d/"class"),"driver":driver,
                    "max_link_speed":read(d/"max_link_speed"),
                    "max_link_width":read(d/"max_link_width"),
                    "current_link_speed":read(d/"current_link_speed"),
                    "current_link_width":read(d/"current_link_width")})
    rdma=[]
    ibroot=Path("/sys/class/infiniband")
    if ibroot.exists():
        for d in sorted(ibroot.iterdir()):
            ports=[]
            for p in sorted((d/"ports").glob("*")):
                ports.append({"port":p.name,"state":read(p/"state"),
                    "phys_state":read(p/"phys_state"),"rate":read(p/"rate"),
                    "link_layer":read(p/"link_layer"),
                    "gid_indices":len(list((p/"gids").glob("*"))) if (p/"gids").exists() else 0})
            rdma.append({"device":d.name,"node_type":read(d/"node_type"),"ports":ports})
    nics=[]
    net=Path("/sys/class/net")
    if net.exists():
        for n in sorted(net.iterdir()):
            if n.name=="lo": continue
            driver=""
            try: driver=(n/"device"/"driver").resolve().name
            except OSError: pass
            nics.append({"interface":n.name,"driver":driver,
                "operstate":read(n/"operstate"),"speed_mbps":read(n/"speed")})
    report={
      "sample_id":os.getenv("MFHF_SAMPLE_ID","local"),
      "captured_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
      "os":platform.platform(),"architecture":platform.machine(),
      "cpu_model":next((x.split(":",1)[1].strip() for x in read("/proc/cpuinfo").splitlines() if x.lower().startswith("model name")),""),
      "hypervisor_flag": "hypervisor" in read("/proc/cpuinfo"),
      "mellanox_pci_devices":pci,"rdma_sysfs_devices":rdma,"network_interfaces":nics,
      "tools":{
        "rdma_link":cmd(["rdma","link","show"]),
        "ibv_devices":cmd(["ibv_devices"]),
        "ibv_devinfo":cmd(["ibv_devinfo","-v"]),
        "ib_write_bw_help":cmd(["ib_write_bw","--help"]),
      },
      "scope":"Read-only local capability discovery. No listener, tunnel, peer connection, RDMA transfer, or external service is started."
    }
    print(json.dumps(report,indent=2))
    Path("mellanox-rdma-report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__": main()
