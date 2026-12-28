#!/usr/bin/env python3
"""Five-node MatrixFlow Z16 tile compute over live MFC1/Pinggy TCP.

Workflow expression and endpoint orchestration validated for the five-runner job matrix.

Node a schedules work and gathers results. Nodes b-e receive operands and
row assignments, calculate their own tiles, and return results over TCP.
Only deterministic synthetic test matrices are transmitted.
"""
import argparse, hashlib, json, os, pathlib, re, socket, struct, subprocess, sys, time
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"experiments"/"network_controller"))
from protocol import encode_frame, decode_frame
ROLES=("a","b","c","d","e"); N=20; MOD=16; ROWS=4; PORT=43880
ENDPOINT_RE=re.compile(r"tcp://([A-Za-z0-9.-]+):(\d+)")

def matrices():
    a=[[(r*7+c*3+(r^c))%MOD for c in range(N)] for r in range(N)]
    b=[[(r*5+c*11+r*c)%MOD for c in range(N)] for r in range(N)]
    return a,b

def multiply(a,b,start,stop):
    return [[sum(a[r][k]*b[k][c] for k in range(N))%MOD for c in range(N)] for r in range(start,stop)]

def multiply_repeated(a,b,start,stop,repeats):
    tile=None
    for _ in range(repeats): tile=multiply(a,b,start,stop)
    return tile

def digest(data): return hashlib.sha256(data).hexdigest()
def tile_digest(tile): return digest(json.dumps(tile,separators=(",",":")).encode())

def recv_exact(sock,n):
    out=bytearray()
    while len(out)<n:
        part=sock.recv(min(8192,n-len(out)))
        if not part: raise ConnectionError("peer closed before complete MFC1 frame")
        out.extend(part)
    return bytes(out)

def recv_frame(sock):
    fixed=recv_exact(sock,8)
    if fixed[:4]!=b"MFC1": raise ValueError("invalid MFC1 magic")
    hlen=struct.unpack("!I",fixed[4:8])[0]
    if hlen<2 or hlen>4096: raise ValueError("invalid MFC1 header length")
    header=recv_exact(sock,hlen); meta=json.loads(header.decode())
    size=int(meta.get("payload_bytes",-1))
    if size<0 or size>262144: raise ValueError("payload outside test bounds")
    payload=recv_exact(sock,size)
    return decode_frame(fixed+header+payload)

def start_endpoint(out_dir,role):
    out=pathlib.Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    log=open(out/"pinggy.log","w")
    proc=subprocess.Popen(["ssh","-p","443","-o","BatchMode=yes",
      "-o","StrictHostKeyChecking=accept-new","-o","ServerAliveInterval=20",
      "-o","ExitOnForwardFailure=yes","-R",f"0:127.0.0.1:{PORT}","tcp@free.pinggy.io"],
      stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    deadline=time.monotonic()+35; endpoint=None
    while time.monotonic()<deadline and proc.poll() is None:
        try:
            matches=ENDPOINT_RE.findall((out/"pinggy.log").read_text(errors="replace"))
            if matches:
                host,port=matches[-1]; endpoint={"host":host,"port":int(port),"role":role}; break
        except OSError: pass
        time.sleep(.5)
    if not endpoint:
        proc.terminate(); raise RuntimeError("Pinggy endpoint discovery failed")
    (out/"endpoint.json").write_text(json.dumps(endpoint,indent=2))
    pathlib.Path(out/"ssh.pid").write_text(str(proc.pid))
    print(f"TCP_ENDPOINT_READY role={role} host={endpoint['host']} port={endpoint['port']}",flush=True)

def worker_service(role,run_id,duration):
    srv=socket.socket(); srv.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    srv.bind(("127.0.0.1",PORT)); srv.listen(4); srv.settimeout(1)
    deadline=time.monotonic()+duration
    print(f"WORKER_SERVICE_READY role={role}",flush=True)
    while time.monotonic()<deadline:
        try: conn,_=srv.accept()
        except socket.timeout: continue
        with conn:
            conn.settimeout(25)
            meta,raw=recv_frame(conn)
            if meta.get("kind")!="TILE_TASK" or meta.get("run_id")!=run_id or meta.get("source")!="a" or meta.get("target")!=role:
                raise ValueError("invalid task identity")
            task=json.loads(raw.decode())
            idx=ROLES.index(role); start,stop=idx*ROWS,(idx+1)*ROWS
            if task.get("row_start")!=start or task.get("row_stop")!=stop or task.get("matrix_size")!=N or task.get("modulus")!=MOD:
                raise ValueError("invalid task assignment")
            a,b=task["a"],task["b"]
            if len(a)!=N or len(b)!=N or any(len(row)!=N for row in a+b):
                raise ValueError("invalid matrix dimensions")
            repeats=int(task.get("repeats",1))
            if repeats<1 or repeats>250: raise ValueError("repeat count outside safe benchmark limit")
            compute_start=time.perf_counter()
            tile=multiply_repeated(a,b,start,stop,repeats)
            compute_seconds=time.perf_counter()-compute_start
            result={"schema":"matrixflow.mfc1.tile-result.v1","role":role,"compute_seconds":compute_seconds,"repeats":repeats,
                    "row_start":start,"row_stop":stop,"tile":tile,"tile_sha256":tile_digest(tile)}
            payload=json.dumps(result,separators=(",",":")).encode()
            conn.sendall(encode_frame({"kind":"TILE_RESULT","run_id":run_id,
                "source":role,"target":"a","message_id":meta.get("message_id")},payload))
            print(f"WORKER_COMPUTED_AND_RETURNED role={role} rows={start}:{stop} bytes={len(payload)} sha256={result['tile_sha256']}",flush=True)
    srv.close()

def remote_tile_task(role, endpoint_dir, run_id, a, b, repeats):
    ep_path=pathlib.Path(endpoint_dir)/("mf-tcp-"+role)/"endpoint.json"
    ep=json.loads(ep_path.read_text())
    if ep.get("role")!=role: raise ValueError("peer endpoint role mismatch")
    start=ROLES.index(role)*ROWS; stop=start+ROWS
    task={"matrix_size":N,"modulus":MOD,"repeats":repeats,
          "row_start":start,"row_stop":stop,"a":a,"b":b}
    payload=json.dumps(task,separators=(",",":")).encode()
    mid=digest(f"{run_id}:a:{role}:tile".encode())[:24]
    last=None
    for attempt in range(12):
        try:
            network_start=time.perf_counter()
            with socket.create_connection((ep["host"],ep["port"]),timeout=12) as sock:
                sock.settimeout(25)
                sock.sendall(encode_frame({"kind":"TILE_TASK","run_id":run_id,
                    "source":"a","target":role,"message_id":mid},payload))
                meta,raw=recv_frame(sock)
            round_trip_seconds=time.perf_counter()-network_start
            if meta.get("kind")!="TILE_RESULT" or meta.get("run_id")!=run_id or meta.get("source")!=role or meta.get("target")!="a" or meta.get("message_id")!=mid:
                raise ValueError("invalid tile response identity")
            rec=json.loads(raw.decode())
            if rec.get("role")!=role or rec.get("row_start")!=start or rec.get("row_stop")!=stop:
                raise ValueError("worker returned wrong tile range")
            if rec.get("tile_sha256")!=tile_digest(rec["tile"]) or len(rec["tile"])!=ROWS or any(len(row)!=N for row in rec["tile"]):
                raise ValueError("worker tile integrity or shape failure")
            rec["round_trip_seconds"]=round_trip_seconds
            rec["connection_attempts"]=attempt+1
            rec["request_payload_bytes"]=len(payload)
            rec["response_payload_bytes"]=len(raw)
            print(f"LIVE_MFC1_TILE_PASS {role} rows={start}:{stop} request={len(payload)}B response={len(raw)}B compute={rec['compute_seconds']:.6f}s round_trip={round_trip_seconds:.3f}s",flush=True)
            return rec
        except Exception as exc:
            last=f"{type(exc).__name__}:{exc}"
            if attempt<11: time.sleep(0.5)
    raise RuntimeError(f"worker {role} failed after retries: {last}")

def controller(endpoint_dir,run_id,report_path):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    a,b=matrices()
    repeats=100
    baseline_start=time.perf_counter()
    baseline=multiply_repeated(a,b,0,N,repeats)
    baseline_seconds=time.perf_counter()-baseline_start

    distributed_start=time.perf_counter()
    # Fan out all remote tasks first. The controller computes its own tile
    # while the remote CPUs work, then gathers results as they complete.
    tiles={}
    with ThreadPoolExecutor(max_workers=len(ROLES)-1) as pool:
        futures={pool.submit(remote_tile_task,role,endpoint_dir,run_id,a,b,repeats):role
                 for role in ROLES[1:]}
        local_start=time.perf_counter()
        local_tile=multiply_repeated(a,b,0,ROWS,repeats)
        local_compute_seconds=time.perf_counter()-local_start
        tiles["a"]={"row_start":0,"row_stop":ROWS,"tile":local_tile,
                    "compute_seconds":local_compute_seconds}
        for future in as_completed(futures):
            role=futures[future]
            tiles[role]=future.result()

    result=[[None]*N for _ in range(N)]
    for role in ROLES:
        rec=tiles[role]
        for offset,row in enumerate(rec["tile"]):
            result[rec["row_start"]+offset]=row
    distributed_seconds=time.perf_counter()-distributed_start
    mismatches=[(r,c) for r in range(N) for c in range(N) if result[r][c]!=baseline[r][c]]
    if mismatches: raise AssertionError(f"reference mismatch count={len(mismatches)} first={mismatches[0]}")
    request_bytes=sum(tiles[r]["request_payload_bytes"] for r in ROLES[1:])
    response_bytes=sum(tiles[r]["response_payload_bytes"] for r in ROLES[1:])
    report={"schema":"matrixflow.distributed-tile-tcp-result.v1",
      "transport":"MFC1 over live Pinggy TCP tunnels",
      "scheduling":"concurrent remote fan-out/fan-in; controller local tile overlaps remote work",
      "nodes":list(ROLES),"matrix_size":N,"modulus":MOD,
      "operation":"C=A*B over Z16","output_elements":N*N,
      "verified_elements":N*N,"reference_mismatches":0,
      "benchmark":{"repeats":repeats,
        "single_node_baseline_seconds":baseline_seconds,
        "distributed_wall_seconds":distributed_seconds,
        "controller_local_tile_compute_seconds":local_compute_seconds,
        "remote_worker_compute_seconds":{r:tiles[r].get("compute_seconds",0.0) for r in ROLES[1:]},
        "remote_round_trip_seconds":{r:tiles[r].get("round_trip_seconds",0.0) for r in ROLES[1:]},
        "remote_connection_attempts":{r:tiles[r].get("connection_attempts",0) for r in ROLES[1:]},
        "remote_request_payload_bytes":request_bytes,
        "remote_response_payload_bytes":response_bytes,
        "remote_application_payload_bytes":request_bytes+response_bytes,
        "speedup_vs_single_node":baseline_seconds/distributed_seconds if distributed_seconds else None},
      "worker_tile_sha256":{r:tiles[r].get("tile_sha256",tile_digest(tiles[r]["tile"])) for r in ROLES},
      "result_sha256":tile_digest(result),"result":result}
    path=pathlib.Path(report_path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(f"DISTRIBUTED_LIVE_TCP_PASS nodes=5 scheduling=concurrent elements=400 mismatches=0 wall={distributed_seconds:.6f}s baseline={baseline_seconds:.6f}s sha256={report['result_sha256']}",flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument("mode",choices=("endpoint","worker","controller"))
    p.add_argument("--role",choices=ROLES,required=True); p.add_argument("--out",default="tcp-endpoint")
    p.add_argument("--endpoint-dir",default="tcp-peers"); p.add_argument("--run-id",default=os.environ.get("GITHUB_RUN_ID","local"))
    p.add_argument("--duration",type=int,default=150); p.add_argument("--report",default="tcp-result/report.json")
    x=p.parse_args()
    if x.mode=="endpoint": start_endpoint(x.out,x.role)
    elif x.mode=="worker":
        if x.role=="a": raise SystemExit("controller cannot run as worker")
        worker_service(x.role,x.run_id,x.duration)
    else:
        if x.role!="a": raise SystemExit("only node a is controller")
        controller(x.endpoint_dir,x.run_id,x.report)

if __name__=="__main__": main()
