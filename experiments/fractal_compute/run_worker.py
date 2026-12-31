#!/usr/bin/env python3
import argparse,json,os,platform,subprocess
p=argparse.ArgumentParser()
for name,typ in [("binary",str),("width",int),("height",int),("iterations",int),("worker-id",int),("workers",int),("prefix",str)]:
 p.add_argument("--"+name,required=True,type=typ)
a=p.parse_args()
raw=a.prefix+".raw"; metrics=a.prefix+".json"
env=dict(os.environ); env.setdefault("OMP_NUM_THREADS",str(os.cpu_count() or 1))
subprocess.run([a.binary,str(a.width),str(a.height),str(a.iterations),str(a.worker_id),str(a.workers),raw,metrics],check=True,env=env)
with open(metrics,encoding="utf-8") as f: data=json.load(f)
data.update(architecture=platform.machine(),logical_cpus=os.cpu_count(),runner_os=platform.system())
with open(metrics,"w",encoding="utf-8") as f: json.dump(data,f,indent=2,sort_keys=True)
