#!/usr/bin/env python3
"""Local libibverbs capability probe; never connects to a peer."""
import json, os, platform, subprocess, time
from pathlib import Path
def run(args):
 try:
  p=subprocess.run(args,capture_output=True,text=True,timeout=20)
  return {"returncode":p.returncode,"stdout":p.stdout[:12000],"stderr":p.stderr[:4000]}
 except Exception as e:return {"error":type(e).__name__+": "+str(e)}
result={"sample_id":os.getenv("MFIF_SAMPLE_ID","local"),"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"architecture":platform.machine(),"ibv_devices":run(["ibv_devices"]),"ibv_devinfo":run(["ibv_devinfo","-v"]),"native_verbs":run(["./mfhf_verbs_probe"]),"local_rdma_selftest":run(["./mfhf_rdma_local_selftest"]),"scope":"Local device/PD/CQ/RC-QP creation only; no SRQ, listener, peer connection, or data transfer."}
Path("mfhf-verbs-probe.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
