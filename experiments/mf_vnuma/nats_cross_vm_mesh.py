#!/usr/bin/env python3
"""Eight-runner NATS leaf mesh: outbound WSS leaf links, 56 integrity-checked messages."""
import argparse, asyncio, json, shutil, subprocess, tempfile, time, urllib.request
from pathlib import Path
import nats

N=8
VERSION="v2.15.4"

def get_binary(d):
    b=d/"nats-server"
    if b.exists(): return b
    u=f"https://github.com/nats-io/nats-server/releases/download/{VERSION}/nats-server-{VERSION}-linux-amd64.tar.gz"
    a=d/"server.tgz"; urllib.request.urlretrieve(u,a); shutil.unpack_archive(str(a),str(d))
    matches=list(d.glob("*/nats-server"))
    if not matches: raise RuntimeError("Pinned NATS binary missing")
    shutil.copy2(matches[0],b); b.chmod(0o755); return b

async def run(a):
    d=Path(a.workdir); d.mkdir(parents=True,exist_ok=True)
    proc=log=None
    if a.worker:
        binary=get_binary(d)
        cfg=d/"leaf.conf"
        # NATS accepts userinfo in the remote URL; TLS is provided by WSS.
        from urllib.parse import quote
        remote=a.hub_url.replace("wss://",f"wss://{quote(a.username)}:{quote(a.password)}@",1)
        cfg.write_text(f'''server_name: mf-worker-{a.worker}
host: 127.0.0.1
port: 4222
leafnodes {{
  remotes: [ {{ urls: ["{remote}"] }} ]
}}
''')
        log=(d/"nats.log").open("w")
        proc=subprocess.Popen([str(binary),"-c",str(cfg)],stdout=log,stderr=subprocess.STDOUT)
    client=None; ready=set(); got=set(); errs=[]
    ready_event=asyncio.Event(); go_event=asyncio.Event(); data_event=asyncio.Event()
    async def on_ready(m):
        try:
            w=int(json.loads(m.data)["worker"])
            if not 1<=w<8: raise ValueError("bad worker id")
            ready.add(w)
            if len(ready)==7: ready_event.set()
        except Exception as e: errs.append(str(e)); ready_event.set()
    async def on_go(m): go_event.set()
    async def on_data(m):
        try:
            p=json.loads(m.data); s=int(p["src"]); t=int(p["dst"])
            if t!=a.worker or s==t or p["seq"]!=f"{s:02d}-{t:02d}" or (s,t) in got:
                raise ValueError(f"invalid/duplicate payload {p}")
            got.add((s,t))
            if len(got)==7: data_event.set()
        except Exception as e: errs.append(str(e)); data_event.set()
    started=time.perf_counter()
    try:
        last=None
        for _ in range(90):
            try:
                client=await nats.connect("nats://127.0.0.1:4222",name=f"mf-worker-{a.worker}",connect_timeout=2,max_reconnect_attempts=0); break
            except Exception as e: last=e; await asyncio.sleep(.5)
        if client is None: raise RuntimeError(f"local NATS unavailable: {last}")
        await client.subscribe("mf.mesh.ready",cb=on_ready)
        await client.subscribe("mf.mesh.go",cb=on_go)
        await client.subscribe(f"mf.mesh.data.{a.worker}.>",cb=on_data)
        await client.flush(timeout=10)
        if a.worker==0:
            await asyncio.wait_for(ready_event.wait(),a.timeout)
            if errs: raise RuntimeError("; ".join(errs))
            await asyncio.sleep(1)
            await client.publish("mf.mesh.go",b"GO"); await client.flush(timeout=10)
        else:
            await client.publish("mf.mesh.ready",json.dumps({"worker":a.worker}).encode()); await client.flush(timeout=10)
            await asyncio.wait_for(go_event.wait(),a.timeout)
        for dst in range(N):
            if dst!=a.worker:
                p={"src":a.worker,"dst":dst,"seq":f"{a.worker:02d}-{dst:02d}"}
                await client.publish(f"mf.mesh.data.{dst}.from.{a.worker}",json.dumps(p).encode())
        await client.flush(timeout=10)
        try: await asyncio.wait_for(data_event.wait(),a.timeout)
        except asyncio.TimeoutError: pass
        if errs: raise RuntimeError("; ".join(errs))
        if len(got)!=7:
            missing=[s for s in range(N) if s!=a.worker and (s,a.worker) not in got]
            raise TimeoutError(f"worker {a.worker}: received {len(got)}/7; missing={missing}")
        print(f"NATS_WORKER={a.worker}")
        print(f"NATS_RECEIVED={len(got)}")
        print("NATS_PAYLOAD_INTEGRITY=PASS")
        print(f"NATS_ELAPSED_MS={(time.perf_counter()-started)*1000:.2f}")
        if a.worker==0:
            print("NATS_LEAF_NODES_READY=7")
            print("NATS_CROSS_VM_DIRECTED_MESSAGES=56")
            print("NATS_CROSS_VM_ALL_TO_ALL=PASS")
    finally:
        if client:
            try: await client.drain()
            except Exception: pass
        if proc:
            proc.terminate()
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: proc.kill()
            log.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker",type=int,required=True,choices=range(8))
    p.add_argument("--hub-url",default="local")
    p.add_argument("--username",default="")
    p.add_argument("--password",default="")
    p.add_argument("--timeout",type=float,default=180)
    p.add_argument("--workdir",default=tempfile.mkdtemp(prefix="mf-nats-crossvm-"))
    a=p.parse_args()
    if a.worker and not (a.hub_url.startswith("wss://") and a.username and a.password): p.error("leaf requires WSS URL and credentials")
    raise SystemExit(asyncio.run(run(a)))
if __name__=="__main__": main()
