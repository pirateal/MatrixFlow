#!/usr/bin/env python3
"""Privacy-minimised UCX and RDMA transport inventory; no peer connections."""
import json, os, platform, shutil, subprocess, time
from pathlib import Path

def run(args):
    if not shutil.which(args[0]):
        return {"available":False,"reason":"not_installed"}
    try:
        p=subprocess.run(args,capture_output=True,text=True,timeout=15)
        return {"available":True,"returncode":p.returncode,
                "stdout":p.stdout[:16000],"stderr":p.stderr[:4000]}
    except Exception as e:
        return {"available":True,"error":type(e).__name__+": "+str(e)}

def main():
    rdma=[]
    root=Path("/sys/class/infiniband")
    if root.exists():
        for d in sorted(root.iterdir()):
            ports=[]
            for p in sorted((d/"ports").glob("*")):
                ports.append({"port":p.name,"state":(p/"state").read_text().strip() if (p/"state").exists() else "",
                  "phys_state":(p/"phys_state").read_text().strip() if (p/"phys_state").exists() else "",
                  "rate":(p/"rate").read_text().strip() if (p/"rate").exists() else "",
                  "link_layer":(p/"link_layer").read_text().strip() if (p/"link_layer").exists() else "",
                  "gid_count":len(list((p/"gids").glob("*"))) if (p/"gids").exists() else 0,\n                  "gid_types":[x.read_text().strip() for x in sorted((p/"gid_attrs"/"types").glob("*"))] if (p/"gid_attrs"/"types").exists() else []})
            rdma.append({"device":d.name,"ports":ports})
    result={"sample_id":os.getenv("MFIF_SAMPLE_ID","local"),"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
      "platform":platform.platform(),"architecture":platform.machine(),
      "ucx_version":run(["ucx_info","-v"]),"ucx_devices":run(["ucx_info","-d"]),
      "rdma_devices":rdma,"rdma_link":run(["rdma","link","show"]),
      "ibv_devices":run(["ibv_devices"]),
      "scope":"Inventory only. No RDMA peer, listener, tunnel or transfer is started."}
    Path("ucx-probe.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
