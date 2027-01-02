"""Resource-, cache- and locality-aware worker placement."""
import math
def worker_score(worker,required_memory=0,model_id=None,required_cache_bytes=0):
    if worker.get("state")!="ready" or int(worker.get("free_memory_bytes",0))<int(required_memory): return math.inf
    if int(worker.get("active_tasks",0))>=int(worker.get("max_concurrency",1)): return math.inf
    load=int(worker.get("active_tasks",0))/max(1,int(worker.get("max_concurrency",1)))
    placement_load=5.0*int(worker.get("placement_load",0))
    latency=max(0.0,float(worker.get("rtt_ms",10.0)))
    cpu=max(0.0,min(100.0,float(worker.get("cpu_percent",0.0))))/100
    pressure=1-min(1,int(worker.get("free_memory_bytes",0))/max(1,int(worker.get("total_memory_bytes",1))))
    cache=-25.0 if model_id and model_id in worker.get("loaded_models",[]) else 0.0
    largest=int(worker.get("largest_cache_bytes",0))
    cache_fit=-8.0 if required_cache_bytes and largest>=required_cache_bytes else 0.0
    cache_miss=min(15.0,10.0*(required_cache_bytes-largest)/max(1,required_cache_bytes)) if required_cache_bytes>largest else 0.0
    return 100*load+placement_load+0.35*latency+20*cpu+15*pressure+cache+cache_fit+cache_miss
def choose_worker(workers,**kwargs):
    ranked=[(worker_score(w,**kwargs),w) for w in workers]
    ranked=[x for x in ranked if math.isfinite(x[0])]
    if not ranked: raise RuntimeError("no healthy worker has sufficient capacity")
    return dict(min(ranked,key=lambda x:(x[0],x[1].get("worker_id","")))[1])
def plan_model(manifest,workers):
    shards=manifest.get("shards")
    if not isinstance(shards,list) or not shards: raise ValueError("manifest.shards must be non-empty")
    states=[dict(w) for w in workers if w.get("state")=="ready"]
    remaining={w["worker_id"]:int(w.get("free_memory_bytes",0)) for w in states}
    assigned={w["worker_id"]:0 for w in states}; placements=[]
    for shard in sorted(shards,key=lambda s:int(s["size_bytes"]),reverse=True):
        size=int(shard["size_bytes"]); candidates=[]
        for worker in states:
            if remaining[worker["worker_id"]]>=size:
                candidate=dict(worker); candidate["placement_load"]=assigned[worker["worker_id"]]
                candidates.append(candidate)
        if not candidates: raise RuntimeError(f"insufficient distributed memory for shard {shard.get('shard_id')}")
        selected=choose_worker(candidates,required_memory=size,model_id=manifest.get("model_id"))
        worker_id=selected["worker_id"]; remaining[worker_id]-=size; assigned[worker_id]+=1
        placements.append({"shard_id":shard["shard_id"],"worker_id":worker_id,"size_bytes":size,"sha256":shard["sha256"]})
    return {"model_id":manifest["model_id"],"model_sha256":manifest["sha256"],"placements":placements,"total_weight_bytes":sum(x["size_bytes"] for x in placements)}
