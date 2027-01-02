"""End-to-end local HTTP/HTTPS qualification using two independent worker servers."""
import json,socket,threading,urllib.request,urllib.error,tempfile,os,ssl
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .controller import ControllerServer
from .worker import WorkerServer
from .protocol import request_json,configure_server_tls
from .memory_fabric import build_manifest,transfer_plan,verify_remote_chunk
from .fp4_kernels import pack_nibbles,unpack_nibbles,add_packed,matmul as fp4_matmul
from .scheduler import choose_worker
from .adapters import llama_cpp_rpc_profile
KEY="matrixflow-test-shared-key-000000000000000000000000"
def free_port():
    s=socket.socket(); s.bind(("127.0.0.1",0)); p=s.getsockname()[1]; s.close(); return p
class MockOllama(ThreadingHTTPServer):
    daemon_threads=True
class MockHandler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        n=int(self.headers.get("Content-Length","0")); body=json.loads(self.rfile.read(n))
        out=json.dumps({"model":body["model"],"message":{"role":"assistant","content":"MatrixFlow replica route passed"},"done":True}).encode()
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(out))); self.end_headers(); self.wfile.write(out)
def run():
    cp,p1,p2,mp=free_port(),free_port(),free_port(),free_port()
    mock=MockOllama(("127.0.0.1",mp),MockHandler)
    tls=os.environ.get("MF_TEST_TLS")=="1"; scheme="https" if tls else "http"
    with tempfile.TemporaryDirectory() as storage:
        state_db=str(Path(storage)/"controller.sqlite3")
        c=ControllerServer(("127.0.0.1",cp),KEY,state_db=state_db)
        workers=[
            WorkerServer(("127.0.0.1",p1),KEY,"node-a",storage_dir=str(Path(storage)/"a")),
            WorkerServer(("127.0.0.1",p2),KEY,"node-b",inference_backend="ollama",
                         inference_endpoint=f"http://127.0.0.1:{mp}",models=["tiny-test"],
                         storage_dir=str(Path(storage)/"b"))
        ]
        if tls:
            cert=os.environ["MF_TLS_CERT"]; key=os.environ["MF_TLS_KEY"]; ca=os.environ["MF_TLS_CA"]
            for server in [c]+workers: configure_server_tls(server,cert,key,ca)
        for server in [c,mock]+workers:
            threading.Thread(target=server.serve_forever,daemon=True).start()
        base=f"{scheme}://127.0.0.1:{cp}"
        try:
            worker_records=[]
            for w,p in zip(workers,[p1,p2]):
                info=w.info(); info["endpoint"]=f"{scheme}://127.0.0.1:{p}"; info["rtt_ms"]=1
                info["free_memory_bytes"]=8*1024**3; info["total_memory_bytes"]=16*1024**3
                request_json(base+"/v1/register",info,key=KEY); worker_records.append(info)
            assert len(request_json(base+"/v1/workers")["workers"])==2
            restored=ControllerServer(("127.0.0.1",free_port()),KEY,state_db=state_db)
            assert len(restored.snapshot())==2
            restored.server_close()
            rpc_profile=llama_cpp_rpc_profile(["10.0.0.2:50052","10.0.0.3:50052"],"/models/test.gguf")
            assert rpc_profile["worker_command_template"][0]=="ggml-rpc-server"
            assert rpc_profile["client_command"][0]=="llama-cli" and "--rpc" in rpc_profile["client_command"]
            packed_a=pack_nibbles([15,1,7,8,2]); packed_b=pack_nibbles([1,2,10,9,14])
            assert unpack_nibbles(add_packed(packed_a,packed_b,5),5)==[0,3,1,1,0]
            assert fp4_matmul([[1,2],[3,4]],[[5,6],[7,8]])==[[19,22],[43,50]]
            fp4=request_json(base+"/v1/dispatch",{"task":{"op":"fp4_matmul","input":{"a":[[1,2],[3,4]],"b":[[5,6],[7,8]]}}},key=KEY)
            assert fp4["result"]["result"]["c"]==[[19,22],[43,50]]
            r=request_json(base+"/v1/dispatch",{"task":{"op":"fp4_add","input":{"a":[15,1,7],"b":[1,2,10]}}},key=KEY)
            assert r["result"]["result"]["values"]==[0,3,1]
            p=request_json(base+"/v1/pipeline",{"values":[-2,1,3],"stages":[{"op":"scale","factor":2},{"op":"relu"},{"op":"bias","bias":1}]},key=KEY)
            assert p["values"]==[1,3,7] and len({x["worker_id"] for x in p["trace"]})==2
            m=request_json(base+"/v1/moe",{"values":[-1,2],"top_k":2,"expert_scores":{"0":0.2,"1":0.9,"2":0.6},"experts":[{"expert_id":0,"scale":1},{"expert_id":1,"scale":2,"bias":1},{"expert_id":2,"scale":3}]},key=KEY)
            assert len(m["results"])==2 and m["selected_experts"]==[1,2] and len({x["worker_id"] for x in m["results"]})==2
            cache_choice=choose_worker([
                {"worker_id":"small-cache","state":"ready","free_memory_bytes":8,"total_memory_bytes":16,"max_concurrency":4,"active_tasks":0,"largest_cache_bytes":8*1024**2},
                {"worker_id":"large-cache","state":"ready","free_memory_bytes":8,"total_memory_bytes":16,"max_concurrency":4,"active_tasks":0,"largest_cache_bytes":64*1024**2}
            ],required_cache_bytes=32*1024**2)
            assert cache_choice["worker_id"]=="large-cache"
            infer=request_json(base+"/v1/infer",{"model":"tiny-test","messages":[{"role":"user","content":"hello"}]},key=KEY)
            assert infer["response"]["message"]["content"]=="MatrixFlow replica route passed"
            manifest={"model_id":"test-model","sha256":"a"*64,"shards":[{"shard_id":"a","size_bytes":5*1024**3,"sha256":"b"*64},{"shard_id":"b","size_bytes":5*1024**3,"sha256":"c"*64}]}
            plan=request_json(base+"/v1/models/plan",{"manifest":manifest},key=KEY)
            assert len(plan["placements"])==2 and len({x["worker_id"] for x in plan["placements"]})==2
            with tempfile.TemporaryDirectory() as source_dir:
                source=Path(source_dir)/"weights.bin"; source.write_bytes(b"matrixflow-distributed-weight-shard-test"*4)
                transfer_manifest=build_manifest("tiny-weight-test",[source],shard_bytes=8)
                transfer_placement=__import__("experiments.unified_distributed_ai.scheduler",fromlist=["plan_model"]).plan_model(transfer_manifest,request_json(base+"/v1/workers")["workers"])
                assert len({x["worker_id"] for x in transfer_placement["placements"]})==2
                by_id={x["worker_id"]:x for x in worker_records}
                moved=transfer_plan(transfer_manifest,transfer_placement,by_id,{source.name:source},KEY)
                assert moved["transferred_shards"]==len(transfer_manifest["shards"])
                resumed=transfer_plan(transfer_manifest,transfer_placement,by_id,{source.name:source},KEY)
                assert resumed["transferred_shards"]==0 and resumed["skipped_shards"]==len(transfer_manifest["shards"])
                for shard in transfer_manifest["shards"]:
                    place=next(x for x in transfer_placement["placements"] if x["shard_id"]==shard["shard_id"])
                    remote=verify_remote_chunk(by_id[place["worker_id"]],shard["sha256"],KEY)
                    assert remote==source.read_bytes()[shard["offset"]:shard["offset"]+shard["size_bytes"]]
            req=urllib.request.Request(base+"/v1/register",data=b"{}",headers={"Content-Type":"application/json"})
            context=None
            if tls:
                context=ssl.create_default_context(cafile=os.environ["MF_TLS_CA"])
                context.load_cert_chain(os.environ["MF_TLS_CERT"],os.environ["MF_TLS_KEY"])
            try:
                urllib.request.urlopen(req,timeout=3,context=context)
                raise AssertionError("unsigned request accepted")
            except urllib.error.HTTPError as exc:
                assert exc.code==401
            checks=["registration","durable_registry_restart","authenticated_dispatch","llama_cpp_rpc_adapter","fp4_vector","packed_fp4","fp4_matrix_kernel",
                    "cross_worker_pipeline","top_k_expert_routing","cache_aware_placement","replica_inference_route",
                    "distributed_weight_placement","content_addressed_shard_transfer","idempotent_resume","remote_sha256_verification",
                    "mutual_tls" if tls else "hmac_authentication","unsigned_request_rejected"]
            print(json.dumps({"status":"PASS","workers":2,"checks":checks,
                              "transferred_shards":moved["transferred_shards"],
                              "transferred_bytes":moved["transferred_bytes"],"resumed_skipped_shards":resumed["skipped_shards"]},sort_keys=True))
        finally:
            for server in [c,mock]+workers:
                server.shutdown(); server.server_close()
if __name__=="__main__": run()
