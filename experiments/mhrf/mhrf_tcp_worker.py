#!/usr/bin/env python3
"""Direct TCP latency and throughput qualification for MatrixFlow MHRF."""
import argparse, hashlib, json, math, platform, socket, struct, threading, time, urllib.request, statistics
from concurrent.futures import ThreadPoolExecutor, as_completed

MAX_FRAME=2*1024*1024
def recv_exact(sock,n):
    chunks=[]; left=n
    while left:
        b=sock.recv(left)
        if not b: raise ConnectionError("peer closed before frame completed")
        chunks.append(b); left-=len(b)
    return b"".join(chunks)
def recv_frame(sock):
    n=struct.unpack("!I",recv_exact(sock,4))[0]
    if n>MAX_FRAME: raise ValueError("frame exceeds limit")
    return recv_exact(sock,n)
def send_frame(sock,data):
    if len(data)>MAX_FRAME: raise ValueError("frame exceeds limit")
    sock.sendall(struct.pack("!I",len(data))+data)
def echo_client(conn):
    with conn:
        conn.settimeout(60)
        while True:
            try: data=recv_frame(conn)
            except (ConnectionError, OSError): return
            send_frame(conn,data)
def run_server(bind,port):
    srv=socket.socket(); srv.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); srv.bind((bind,port)); srv.listen(128); srv.settimeout(1)
    stop=threading.Event()
    def accept():
        while not stop.is_set():
            try: c,_=srv.accept()
            except socket.timeout: continue
            except OSError: break
            threading.Thread(target=echo_client,args=(c,),daemon=True).start()
    threading.Thread(target=accept,daemon=True).start()
    return srv,stop
def auth_get(url,secret):
    req=urllib.request.Request(url,headers={"Authorization":"Bearer "+secret,"Cache-Control":"no-store"})
    with urllib.request.urlopen(req,timeout=10) as r: return json.loads(r.read())
def auth_post(url,secret,obj):
    b=json.dumps(obj).encode(); req=urllib.request.Request(url,data=b,method="POST",headers={"Authorization":"Bearer "+secret,"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=10) as r: return json.loads(r.read())
def pct(xs,p):
    ys=sorted(xs); return round(ys[min(len(ys)-1,max(0,math.ceil(p*len(ys))-1))]*1000,3)
def socket_snapshot(sock):
    try:
        congestion=sock.getsockopt(socket.IPPROTO_TCP,getattr(socket,"TCP_CONGESTION",13),16).split(bytes([0]),1)[0].decode(errors="replace")
    except OSError:
        congestion="unavailable"
    return {"send_buffer_bytes":sock.getsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF),"receive_buffer_bytes":sock.getsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF),"congestion_control":congestion}
def latency(peer,port,nodelay,count=200):
    samples=[]; payload=b"MHRF-PING"
    with socket.create_connection((peer,port),timeout=5) as s:
        s.settimeout(10); s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,int(nodelay))
        for _ in range(count):
            t=time.perf_counter(); send_frame(s,payload); got=recv_frame(s)
            if got!=payload: raise RuntimeError("latency echo mismatch")
            samples.append(time.perf_counter()-t)
        info={"tcp_nodelay":nodelay,"samples":count,"median_ms":pct(samples,.5),"p95_ms":pct(samples,.95),"p99_ms":pct(samples,.99),"min_ms":round(min(samples)*1000,3),"max_ms":round(max(samples)*1000,3),"jitter_mean_abs_delta_ms":round(statistics.mean(abs(b-a) for a,b in zip(samples,samples[1:]))*1000,4),**socket_snapshot(s)}
    return info
def bulk_stream(peer,port,stream_mib,nodelay,seed):
    payload=bytes(((i*29+seed*13)&255) for i in range(1024*1024))
    digest=hashlib.sha256(payload).digest()
    with socket.create_connection((peer,port),timeout=8) as s:
        s.settimeout(60); s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,int(nodelay))
        start=time.perf_counter()
        for _ in range(stream_mib):
            send_frame(s,payload); got=recv_frame(s)
            if len(got)!=len(payload) or hashlib.sha256(got).digest()!=digest: raise RuntimeError("bulk echo integrity failure")
        elapsed=time.perf_counter()-start
    return stream_mib,elapsed
def benchmark(peer,port):
    report={"peer_architecture":None,"latency":[],"bulk":[]}
    for nodelay in (False,True): report["latency"].append(latency(peer,port,nodelay))
    # Keep total payload fixed at 16 MiB each way per concurrency level.
    for concurrency in (1,2,4,8):
        each=max(1,16//concurrency); start=time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures=[pool.submit(bulk_stream,peer,port,each,True,i) for i in range(concurrency)]
            results=[f.result() for f in as_completed(futures)]
        elapsed=time.perf_counter()-start; verified=sum(x[0] for x in results)
        if verified!=16: raise RuntimeError("unexpected total bulk payload")
        report["bulk"].append({"concurrency":concurrency,"mib_each_direction":16,"roundtrip_seconds":round(elapsed,4),"aggregate_mib_s":round(32/elapsed,3),"directional_mib_s":round(16/elapsed,3),"tcp_nodelay":True,"sha256_verified":True})
    return report
def main():
    p=argparse.ArgumentParser(); p.add_argument("--role",choices=("server","client"),required=True); p.add_argument("--broker-url",required=True); p.add_argument("--secret",required=True); p.add_argument("--worker-id",required=True); p.add_argument("--port",type=int,default=18516); p.add_argument("--output",default="tcp-result.json"); a=p.parse_args()
    srv,stop=run_server("0.0.0.0",a.port) if a.role=="server" else (None,None)
    try:
        if a.role=="server":
            import subprocess
            out=subprocess.run(["ip","-j","-4","addr"],capture_output=True,text=True,check=False).stdout
            rows=json.loads(out or "[]")
            # Select the address on the interface used by the default outbound route.
            # Blindly taking the first RFC1918 address can select docker0/bridge IPs
            # that are private but unreachable from another runner.
            route=subprocess.run(["ip","-j","route","get","1.1.1.1"],capture_output=True,text=True,check=False).stdout
            route_rows=json.loads(route or "[]")
            route_src=(route_rows[0].get("prefsrc") or route_rows[0].get("src")) if route_rows else None
            route_dev=route_rows[0].get("dev") if route_rows else None
            candidates=[]
            for row in rows:
                for x in row.get("addr_info",[]):
                    try:
                        import ipaddress
                        ip=ipaddress.ip_address(x.get("local",""))
                        if ip.version==4 and ip.is_private and not ip.is_loopback and not ip.is_link_local:
                            candidates.append({"ip":str(ip),"dev":row.get("ifname"),"scope":x.get("scope")})
                    except ValueError: pass
            selected=next((x for x in candidates if x["ip"]==route_src),None)
            if selected is None and route_dev:
                selected=next((x for x in candidates if x["dev"]==route_dev),None)
            if selected is None and candidates:
                selected=candidates[0]
            if selected is None: raise RuntimeError("no RFC1918 worker address")
            print("MHRF_TCP_SERVER_ROUTE dev="+str(route_dev)+" src="+str(bool(route_src))+" candidates="+str(len(candidates))+" selected_dev="+str(selected["dev"]),flush=True)
            auth_post(a.broker_url+"/register",a.secret,{"worker_id":a.worker_id,"architecture":platform.machine(),"private_ip":selected["ip"],"port":a.port})
            print("MHRF_TCP_SERVER_READY architecture="+platform.machine()+" bind=0.0.0.0 port="+str(a.port),flush=True)
            time.sleep(360)
            return 0
        else:
            deadline=time.monotonic()+180; peer=None
            while time.monotonic()<deadline:
                state=auth_get(a.broker_url+"/peer",a.secret); peer=state.get("peer")
                if peer: break
                time.sleep(2)
            if not peer: raise RuntimeError("TCP server registration timed out")
            print("MHRF_TCP_PEER_SELECTED architecture="+peer.get("architecture","unknown"),flush=True)
            try:
                report=benchmark(peer["private_ip"],int(peer["port"]))
                report.update({"status":"TCP_DIRECT_PASS","role":"client","worker_id":a.worker_id,"server_worker_id":peer["worker_id"],"transport":"direct_tcp","peer_private_ip_redacted":True})
            except Exception as exc:
                report={"status":"TCP_DIRECT_FAILED","role":"client","worker_id":a.worker_id,"server_worker_id":peer.get("worker_id"),"transport":"direct_tcp","peer_private_ip_redacted":True,"error":str(exc).replace(peer["private_ip"],"[private-ip-redacted]")[:400]}
            open(a.output,"w").write(json.dumps(report,indent=2)+"\n")
            for row in report.get("latency",[]): print("MHRF_TCP_LATENCY "+json.dumps(row,sort_keys=True),flush=True)
            for row in report.get("bulk",[]): print("MHRF_TCP_BULK "+json.dumps(row,sort_keys=True),flush=True)
            if report["status"]=="TCP_DIRECT_PASS":
                print("MHRF_TCP_PASS",flush=True)
            else:
                print("MHRF_TCP_FAIL "+report.get("error","unknown"),flush=True)
                return 2
            return 0
    finally:
        if srv: srv.close()
if __name__=="__main__": raise SystemExit(main())
