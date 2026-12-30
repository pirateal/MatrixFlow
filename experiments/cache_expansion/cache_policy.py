#!/usr/bin/env python3
"""Choose a measured tile near one quarter of the guest-visible per-core L2."""
import json, re, sys
results_path, inventory_path = sys.argv[1:3]
rows=[json.loads(line) for line in open(results_path,encoding="utf-8") if line.strip()]
text=open(inventory_path,encoding="utf-8").read()
blocks=re.findall(r"\[/sys/devices/system/cpu/cpu0/cache/index\d+\]\n([^\[]+)",text)
l2=[]
for block in blocks:
    lines=[x.strip() for x in block.splitlines() if x.strip()]
    if len(lines)>=3 and lines[0]=="2":
        raw=lines[2].upper()
        m=re.fullmatch(r"(\d+)([KMG])",raw)
        if m:
            scale={"K":1024,"M":1024**2,"G":1024**3}[m.group(2)]
            l2.append(int(m.group(1))*scale)
if not l2:
    raise SystemExit("Could not identify guest-visible L2 size from sysfs inventory")
l2_bytes=min(l2)
target=max(4096,min(4*1024*1024,l2_bytes//4))
benches=[r for r in rows if r.get("type")=="bench"]
chosen=[]
for size in sorted({r["working_set_bytes"] for r in benches}):
    candidates=[r for r in benches if r["working_set_bytes"]==size]
    row=min(candidates,key=lambda x:abs(x["tile_bytes"]-target))
    chosen.append({"working_set_bytes":size,"target_tile_bytes":target,
                   "measured_tile_bytes":row["tile_bytes"],
                   "fused_speedup":row["fused_speedup"],
                   "blocked_speedup":row["blocked_speedup"],
                   "selection":"nearest swept tile to L2/4"})
out={"policy":"L2-quarter candidate; full sweep retained as control",
     "l2_bytes_per_visible_instance":l2_bytes,"target_tile_bytes":target,
     "selections":chosen}
print(json.dumps(out,indent=2))
with open("cache-policy.json","w",encoding="utf-8") as f: json.dump(out,f,indent=2)
