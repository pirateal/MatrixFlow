#!/usr/bin/env python3
"""Capability-based scheduler and receipt verifier for the bounded GhostMesh pilot."""
import argparse, hashlib, json, pathlib, re, subprocess
WORKERS={"worker-x86-01":("ubuntu-latest","x86_64"),"worker-x86-02":("ubuntu-latest","x86_64"),"worker-arm-01":("ubuntu-24.04-arm","aarch64"),"worker-arm-02":("ubuntu-24.04-arm","aarch64")}
CHUNK=65536
def to_bytes(s):
 m=re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMG]?)\s*",str(s),re.I)
 return int(float(m.group(1))*{"":1,"K":1024,"M":1024**2,"G":1024**3}[m.group(2).upper()]) if m else 0
def facts(inv):
 arch=inv.get("os",{}).get("machine","").lower();arch={"amd64":"x86_64","x64":"x86_64","arm64":"aarch64"}.get(arch,arch)
 cpu=inv.get("cpu",{});lscpu=cpu.get("lscpu","")
 model=next((x.split(":",1)[1].strip() for x in lscpu.splitlines() if x.strip().startswith("Model name:")),cpu.get("processor") or "unknown")
 flags=(lscpu+" "+inv.get("virtualization",{}).get("cpu_flags","")).lower();cache={1:0,2:0,3:0}
 for item in inv.get("cache",[]):
  try: level=int(item.get("level",0))
  except (ValueError,TypeError): continue
  if level in cache:cache[level]=max(cache[level],to_bytes(item.get("size","")))
 return {"architecture":arch,"model":model,"l1_bytes":cache[1],"l2_bytes":cache[2],"l3_bytes":cache[3],
 "avx512":("avx512f" in flags and "avx512bw" in flags),"logical_cpus":cpu.get("logical_cpus"),"memory":inv.get("memory",{}).get("MemTotal")}
def discover(root):
 found={}
 for p in pathlib.Path(root).rglob("inventory.json"):
  name=p.parent.name
  if name.startswith("ghostmesh-discovery-"):
   wid=name.removeprefix("ghostmesh-discovery-")
   if wid in WORKERS:found[wid]=json.loads(p.read_text())
 if set(found)!=set(WORKERS):raise SystemExit(f"need {sorted(WORKERS)}, found {sorted(found)}")
 return found
def create_plan(invs):
 tasks=[]
 for n,(wid,(runner,expected)) in enumerate(WORKERS.items()):
  f=facts(invs[wid])
  if f["architecture"]!=expected:raise SystemExit(f"{wid}: expected {expected}, got {f['architecture']}")
  if expected=="x86_64" and f["avx512"] and f["l3_bytes"]>=32*1024**2:
   layout,cell,why="cell",16,"x86-64 AVX-512 plus >=32 MiB visible L3; 16x16 won the pilot sweep"
  else:layout,cell,why="flat",0,"conservative reference path; lattice gain not established for this profile"
  tasks.append({"worker_id":wid,"runner":runner,"expected_arch":expected,"task_id":f"tile-{n:03d}","start":n*CHUNK,
   "count":CHUNK,"layout":layout,"cell_side":cell,"selection_reason":why,"hardware":f})
 return {"schema":"matrixflow-ghostmesh-plan-v1","mode":"explicit-opt-in-github-runners","total_bytes":CHUNK*len(tasks),
 "chunk_bytes":CHUNK,"worker_count":len(tasks),"tasks":tasks}
def plan_cmd(a):
 plan=create_plan(discover(a.inventory_dir));out=pathlib.Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(plan,indent=2)+"\n")
 matrix={"include":[{k:t[k] for k in ("worker_id","runner","expected_arch","task_id","start","count","layout","cell_side")} for t in plan["tasks"]]}
 if a.github_output:
  with open(a.github_output,"a") as f:f.write("matrix="+json.dumps(matrix,separators=(",",":"))+"\n")
 print(json.dumps({"workers":len(plan["tasks"]),"total_bytes":plan["total_bytes"],"assignments":[
 {"worker":t["worker_id"],"layout":t["layout"],"cell_side":t["cell_side"],"reason":t["selection_reason"]} for t in plan["tasks"]]},indent=2))
def check_cmd(a):
 p=json.loads(pathlib.Path(a.plan).read_text());t=next((x for x in p["tasks"] if x["worker_id"]==a.worker_id),None)
 if not t:raise SystemExit("worker not enrolled")
 actual={"task_id":a.task_id,"start":a.start,"count":a.count,"layout":a.layout,"cell_side":a.cell_side,"expected_arch":a.expected_arch}
 for k,v in actual.items():
  if t["expected_arch" if k=="expected_arch" else k]!=v:raise SystemExit(f"plan mismatch at {k}")
 print("GHOSTMESH_ASSIGNMENT_AUTHORISED")
def verify_cmd(a):
 plan=json.loads(pathlib.Path(a.plan).read_text());receipts={}
 for p in pathlib.Path(a.results_dir).rglob("result.json"):
  item=json.loads(p.read_text())
  if item["worker_id"] in receipts:raise SystemExit("duplicate worker result")
  receipts[item["worker_id"]]=(item,p)
 if set(receipts)!={t["worker_id"] for t in plan["tasks"]}:raise SystemExit("missing or unexpected worker receipts")
 verified=[]
 for t in plan["tasks"]:
  item,path=receipts[t["worker_id"]]
  for k in ("task_id","start","count","layout","cell_side"):
   if item[k]!=t[k]:raise SystemExit(f"{t['worker_id']} receipt mismatch: {k}")
  if item["architecture"]!=t["expected_arch"] or not item["scalar_reference"]:raise SystemExit("worker reference/architecture failed")
  cmd=[a.worker_bin,"--worker-id","reference","--task-id",t["task_id"],"--start",str(t["start"]),"--count",str(t["count"]),"--cell-side","0","--repeats","1"]
  ref=json.loads(subprocess.check_output(cmd,text=True))
  if ref["checksum"]!=item["checksum"]:raise SystemExit(f"flat reference mismatch: {t['worker_id']}")
  invpath=path.parent/"inventory.json";inv=json.loads(invpath.read_text()) if invpath.exists() else {}
  verified.append({"worker":t["worker_id"],"cpu":facts(inv).get("model","unknown"),"arch":item["architecture"],"backend":item["backend"],
   "layout":item["layout"],"cell":item["cell_side"],"bytes":item["count"],"ms":item["median_ms"],"mib_s":item["bytes_per_second"]/1024**2,"checksum":item["checksum"]})
 cursor=0
 for start,count in sorted((t["start"],t["count"]) for t in plan["tasks"]):
  if start!=cursor:raise SystemExit(f"coverage gap/overlap at {cursor}")
  cursor+=count
 if cursor!=plan["total_bytes"]:raise SystemExit("incomplete global coverage")
 combined=hashlib.sha256("".join(x["checksum"] for x in sorted(verified,key=lambda x:x["worker"])).encode()).hexdigest()
 lines=["# MatrixFlow GhostMesh — bounded resource orchestration pilot","",f"- Enrolled workers: **{len(verified)}** (two x86-64 and two ARM64 allocations).",
 f"- Distributed input span: **{cursor:,} bytes** across disjoint worker slices.","- Every worker checked its outputs against the scalar FP4 reference.",
 "- The coordinator independently reran each slice in flat mode and matched all logical checksums.",
 "- Each worker received one bounded task; no arbitrary command execution is available.","- This first pilot used GitHub Actions artifacts as its message bus, not a live worker tunnel.","",
 "## Worker receipts","","| Worker | CPU | Backend | Layout | Bytes | Median ms | MiB/s |","|---|---|---|---|---:|---:|---:|"]
 ledger=[{"event":"DISCOVERED","workers":len(verified)},{"event":"SCHEDULED","tasks":len(plan["tasks"]),"total_bytes":cursor}]
 for x in sorted(verified,key=lambda x:x["worker"]):
  lines.append(f"| {x['worker']} | {x['cpu']} | {x['backend']} | {x['layout']} {x['cell'] or ''} | {x['bytes']:,} | {x['ms']:.3f} | {x['mib_s']:.2f} |")
  ledger.append({"event":"RECEIPT_VERIFIED","worker":x["worker"],"checksum":x["checksum"]})
 lines += ["",f"Combined receipt SHA-256: {combined}","",
 "## Adaptive selection","","The scheduler selects 16x16 cells only for x86-64 workers reporting AVX-512 and at least 32 MiB visible L3. "
 "Other profiles retain the flat reference strategy until a lattice gain is repeatable.",
 "This is a first bounded orchestration cycle, not a production cluster or a claim of autonomous intelligence."]
 ledger.append({"event":"GLOBAL_VERIFY_PASS","bytes":cursor,"sha256":combined})
 out=pathlib.Path(a.report);out.parent.mkdir(parents=True,exist_ok=True);out.write_text("\n".join(lines)+"\n")
 (out.parent/"ghost-ledger.jsonl").write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in ledger))
 print("\n".join(lines))
def self_test():
 fake={}
 for wid,(_,arch) in WORKERS.items():
  fake[wid]={"os":{"machine":arch},"cpu":{"lscpu":"Model name: Test CPU\nFlags: avx512f avx512bw","logical_cpus":4},
   "cache":[{"level":"3","size":"64M"}],"virtualization":{"cpu_flags":"avx512f avx512bw"},"memory":{}}
 p=create_plan(fake)
 assert len(p["tasks"])==4 and p["tasks"][0]["cell_side"]==16 and p["tasks"][2]["cell_side"]==0 and p["tasks"][3]["start"]==3*CHUNK
 print("GHOSTMESH_CONTROLLER_SELF_TEST_PASS")
def main():
 p=argparse.ArgumentParser();s=p.add_subparsers(dest="cmd",required=True);s.add_parser("self-test")
 x=s.add_parser("plan");x.add_argument("--inventory-dir",required=True);x.add_argument("--output",required=True);x.add_argument("--github-output")
 x=s.add_parser("check");x.add_argument("--plan",required=True);x.add_argument("--worker-id",required=True);x.add_argument("--task-id",required=True)
 for k in ("start","count","cell-side"):x.add_argument("--"+k,type=int,required=True)
 x.add_argument("--layout",choices=("flat","cell"),required=True);x.add_argument("--expected-arch",required=True)
 x=s.add_parser("verify");x.add_argument("--plan",required=True);x.add_argument("--results-dir",required=True);x.add_argument("--worker-bin",required=True);x.add_argument("--report",required=True)
 a=p.parse_args()
 if a.cmd=="self-test":self_test()
 elif a.cmd=="plan":plan_cmd(a)
 elif a.cmd=="check":check_cmd(a)
 else:verify_cmd(a)
if __name__=="__main__":main()
