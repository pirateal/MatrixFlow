"""In-process pool registry and capability-aware task dispatcher."""
from __future__ import annotations
from typing import Any
from worker import WorkerRuntime

def _l3_bytes(worker: WorkerRuntime) -> int:
    sizes=[int(c.get("size_bytes",0)) for c in worker.inventory["cpu"]["cache"] if c.get("level")==3]
    return max(sizes,default=0)

class HardwarePool:
    def __init__(self): self.workers: dict[str,WorkerRuntime]={}
    def register(self,worker:WorkerRuntime) -> None:
        if worker.worker_id in self.workers: raise ValueError("worker_id is already registered")
        if worker.status!="ready": raise ValueError("worker must be qualified and ready")
        self.workers[worker.worker_id]=worker
    def inventory(self) -> list[dict[str,Any]]:
        return [dict(w.inventory) for w in self.workers.values()]
    def select(self,capability:str,*,architecture:str|None=None,minimum_l3_bytes:int=0) -> WorkerRuntime:
        candidates=[]
        for worker in self.workers.values():
            if worker.status!="ready" or capability not in worker.capabilities: continue
            if architecture and worker.inventory["cpu"]["architecture"]!=architecture: continue
            l3=_l3_bytes(worker)
            if l3>=minimum_l3_bytes: candidates.append((l3,worker.worker_id,worker))
        if not candidates: raise LookupError("no ready worker satisfies requested capability constraints")
        return sorted(candidates,key=lambda x:(-x[0],x[1]))[0][2]
    def dispatch(self,task:dict[str,Any],**constraints:Any) -> dict[str,Any]:
        if not isinstance(task,dict) or not isinstance(task.get("capability"),str):
            raise ValueError("task capability is required")
        worker=self.select(task["capability"],**constraints)
        result=worker.execute(task); result["selected_worker"]=worker.worker_id
        return result
    def health(self) -> dict[str,Any]:
        return {"status":"ok","worker_count":len(self.workers),
          "workers":[w.heartbeat() for w in self.workers.values()]}
