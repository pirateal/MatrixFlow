"""Distributed model-weight manifests, placement and verified shard transfer."""
import base64,hashlib,json,os,tempfile
from pathlib import Path
from .scheduler import plan_model
from .protocol import request_json,ProtocolError
def build_manifest(model_id,files,shard_bytes=4*1024*1024):
    if not model_id or shard_bytes<1 or shard_bytes>5*1024*1024: raise ValueError("invalid model_id or shard_bytes (maximum 5 MiB)")
    names=[Path(x).name for x in files]
    if len(set(names))!=len(names): raise ValueError("model files must have unique basenames")
    shards=[]; total=0; whole=hashlib.sha256()
    for filename in sorted(files):
        path=Path(filename); offset=0
        with path.open("rb") as stream:
            while True:
                data=stream.read(shard_bytes)
                if not data: break
                shards.append({"shard_id":f"{path.name}:{offset}","filename":path.name,"offset":offset,"size_bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()})
                whole.update(data); total+=len(data); offset+=len(data)
    return {"schema_version":1,"model_id":model_id,"sha256":whole.hexdigest(),"total_bytes":total,"shards":shards}
def persist_plan(path,manifest,workers):
    plan=plan_model(manifest,workers); target=Path(path); target.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=target.name+".",dir=target.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f: json.dump({"manifest":manifest,"plan":plan},f,sort_keys=True,indent=2); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,target)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return plan
def transfer_plan(manifest,plan,workers_by_id,files,key):
    """Idempotently send verified manifest shards to their assigned workers."""
    shard_by_id={s["shard_id"]:s for s in manifest["shards"]}; results=[]; skipped=0
    for placement in plan["placements"]:
        shard=shard_by_id[placement["shard_id"]]; worker=workers_by_id[placement["worker_id"]]
        try:
            verify_remote_chunk(worker,shard["sha256"],key)
            skipped+=1
            continue
        except ProtocolError as exc:
            if "HTTP 404" not in str(exc): raise
        source=Path(files[shard["filename"]])
        with source.open("rb") as stream:
            stream.seek(int(shard["offset"])); data=stream.read(int(shard["size_bytes"]))
        digest=hashlib.sha256(data).hexdigest()
        if digest!=shard["sha256"]: raise ValueError(f"source shard changed: {shard['shard_id']}")
        response=request_json(worker["endpoint"].rstrip("/")+"/v1/store/chunk",
                              {"sha256":digest,"data_base64":base64.b64encode(data).decode("ascii")},key=key,timeout=60)
        if not response.get("stored") or response.get("sha256")!=digest: raise RuntimeError("worker did not confirm shard storage")
        results.append({"shard_id":shard["shard_id"],"worker_id":worker["worker_id"],"sha256":digest,"size_bytes":len(data)})
    return {"transferred_shards":len(results),"skipped_shards":skipped,
            "transferred_bytes":sum(x["size_bytes"] for x in results),"results":results}
def verify_remote_chunk(worker,digest,key):
    response=request_json(worker["endpoint"].rstrip("/")+"/v1/store/chunk/"+digest,key=key,timeout=30)
    data=base64.b64decode(response["data_base64"],validate=True)
    if hashlib.sha256(data).hexdigest()!=digest: raise ValueError("remote chunk integrity check failed")
    return data
