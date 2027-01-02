"""Distributed model-weight manifests and explicit placement plans."""
import hashlib,json,os,tempfile
from pathlib import Path
from .scheduler import plan_model
def build_manifest(model_id,files,shard_bytes=256*1024*1024):
    if not model_id or shard_bytes<1: raise ValueError("invalid model_id or shard_bytes")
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
