"""End-to-end local HTTP qualification using two independent worker servers."""
import json,socket,threading,urllib.request,urllib.error
from .controller import ControllerServer
from .worker import WorkerServer
from .protocol import request_json
KEY="matrixflow-test-shared-key-000000000000000000000000"
def free_port():
    s=socket.socket(); s.bind(("127.0.0.1",0)); p=s.getsockname()[1]; s.close(); return p
def run():
    cp,p1,p2=free_port(),free_port(),free_port()
    c=ControllerServer(("127.0.0.1",cp),KEY)
    workers=[WorkerServer(("127.0.0.1",p1),KEY,"node-a"),WorkerServer(("127.0.0.1",p2),KEY,"node-b")]
    for server in [c]+workers: threading.Thread(target=server.serve_forever,daemon=True).start()
    base=f"http://127.0.0.1:{cp}"
    try:
        for w,p in zip(workers,[p1,p2]):
            info=w.info(); info["endpoint"]=f"http://127.0.0.1:{p}"; info["rtt_ms"]=1
            # Synthetic per-node capacity validates the placement algorithm only;
            # the two local test processes intentionally share one physical host.
            info["free_memory_bytes"]=8*1024**3; info["total_memory_bytes"]=16*1024**3
            request_json(base+"/v1/register",info,key=KEY)
        assert len(request_json(base+"/v1/workers")["workers"])==2
        r=request_json(base+"/v1/dispatch",{"task":{"op":"fp4_add","input":{"a":[15,1,7],"b":[1,2,10]}}},key=KEY)
        assert r["result"]["result"]["values"]==[0,3,1]
        p=request_json(base+"/v1/pipeline",{"values":[-2,1,3],"stages":[{"op":"scale","factor":2},{"op":"relu"},{"op":"bias","bias":1}]},key=KEY)
        assert p["values"]==[1,3,7]
        m=request_json(base+"/v1/moe",{"values":[-1,2],"experts":[{"expert_id":0,"scale":1},{"expert_id":1,"scale":2,"bias":1}]},key=KEY)
        assert len(m["results"])==2
        manifest={"model_id":"test-model","sha256":"a"*64,"shards":[{"shard_id":"a","size_bytes":5*1024**3,"sha256":"b"*64},{"shard_id":"b","size_bytes":5*1024**3,"sha256":"c"*64}]}
        plan=request_json(base+"/v1/models/plan",{"manifest":manifest},key=KEY)
        assert len(plan["placements"])==2 and len({x["worker_id"] for x in plan["placements"]})==2
        req=urllib.request.Request(base+"/v1/register",data=b"{}",headers={"Content-Type":"application/json"})
        try: urllib.request.urlopen(req,timeout=3); raise AssertionError("unsigned request accepted")
        except urllib.error.HTTPError as exc: assert exc.code==401
        print(json.dumps({"status":"PASS","workers":2,"checks":["registration","authenticated_dispatch","fp4_vector","pipeline","parallel_experts","distributed_weight_placement","unsigned_request_rejected"],"planned_weight_bytes":plan["total_weight_bytes"]},sort_keys=True))
    finally:
        for server in [c]+workers: server.shutdown(); server.server_close()
if __name__=="__main__": run()
