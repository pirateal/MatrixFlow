import json
import statistics
from pathlib import Path

paths=sorted(Path("results").glob("*.json"))
if len(paths)!=8:
    raise SystemExit(f"Expected 8 worker results, found {len(paths)}")
rows=[json.loads(p.read_text()) for p in paths]
expected={(r,s) for r in (1,2,4,8) for s in (101,202)}
actual={(x["rank"],x["seed"]) for x in rows}
if actual!=expected or any(x["status"]!="pass" for x in rows):
    raise SystemExit(f"Invalid/incomplete sweep: {actual}")
summary={
 "status":"pass","worker_count":len(rows),
 "results":sorted(rows,key=lambda x:(x["rank"],x["seed"])),
 "by_rank":{}
}
for rank in (1,2,4,8):
 group=[x for x in rows if x["rank"]==rank]
 summary["by_rank"][str(rank)]={
  "median_seconds":statistics.median(x["train_seconds"] for x in group),
  "median_fp32_mse":statistics.median(x["test_mse_fp32"] for x in group),
  "median_lattice16_mse":statistics.median(x["test_mse_lattice16"] for x in group),
  "adapter_parameters":group[0]["adapter_parameters"]
 }
Path("lora_sweep_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
