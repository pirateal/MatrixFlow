#!/usr/bin/env python3
"""Two-node MatrixFlow live TCP test over temporary Pinggy reverse tunnels.

Only run-scoped diagnostic handshakes are exchanged. Do not send secrets or
production data through this prototype. Pinggy endpoints are public and dynamic.
"""
import argparse, hashlib, json, os, pathlib, re, socket, subprocess, sys, time, urllib.request

ROLES = ("a", "b", "c", "d", "e")
PORTS = {role: 43210 + index for index, role in enumerate(ROLES)}
PROTO = "matrixflow.pinggy-probe.v1"
ENDPOINT_RE = re.compile(r"tcp://([A-Za-z0-9.-]+):(\d+)")

def listener(role, run_id, duration):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", PORTS[role]))
    srv.listen(16)
    srv.settimeout(1)
    print(f"PINGGY_LOCAL_LISTENER_READY role={role} port={PORTS[role]}", flush=True)
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        try: conn, addr = srv.accept()
        except socket.timeout: continue
        with conn:
            conn.settimeout(5)
            try:
                header = bytearray()
                while not header.endswith(b"\n") and len(header) < 4096:
                    part = conn.recv(1)
                    if not part: break
                    header.extend(part)
                msg = json.loads(header.decode())
                size = int(msg.get("payload_bytes", -1))
                if size < 0 or size > 65536:
                    raise ValueError("payload size outside test bounds")
                payload = bytearray()
                while len(payload) < size:
                    part = conn.recv(min(8192, size - len(payload)))
                    if not part: break
                    payload.extend(part)
                digest = hashlib.sha256(payload).hexdigest()
                valid = (msg.get("protocol") == PROTO and msg.get("run_id") == run_id
                         and msg.get("target") == role and msg.get("source") in ROLES
                         and len(payload) == size and digest == msg.get("sha256"))
                reply = {"ok": bool(valid), "role": role, "nonce": msg.get("nonce"),
                         "payload_bytes": len(payload), "sha256": digest}
                conn.sendall((json.dumps(reply) + "\n").encode())
                print(f"PINGGY_INBOUND_{'PASS' if valid else 'REJECT'} role={role} bytes={len(payload)} sha256={digest}", flush=True)
            except Exception as exc:
                print(f"PINGGY_INBOUND_ERROR role={role} error={type(exc).__name__}:{exc}", flush=True)
    srv.close()

def artifact_names():
    repo, run, token = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_TOKEN"]
    url = f"https://api.github.com/repos/{repo}/actions/runs/{run}/artifacts?per_page=100"
    req = urllib.request.Request(url, headers={"Authorization":"Bearer "+token,
        "Accept":"application/vnd.github+json", "X-GitHub-Api-Version":"2022-11-28"})
    with urllib.request.urlopen(req, timeout=12) as r:
        return {x["name"] for x in json.load(r).get("artifacts", []) if not x.get("expired")}

def read_line(sock):
    data = b""
    while not data.endswith(b"\n") and len(data) < 4096:
        part = sock.recv(1024)
        if not part: break
        data += part
    return json.loads(data.decode())

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q=sub.add_parser("serve"); q.add_argument("--role",choices=ROLES,required=True); q.add_argument("--out",default="pinggy-endpoint")
    q=sub.add_parser("wait"); q.add_argument("--timeout",type=int,default=90)
    q=sub.add_parser("probe"); q.add_argument("--peers",default="pinggy-peers"); q.add_argument("--result",default="pinggy-result/result.json")
    q=sub.add_parser("wait-results"); q.add_argument("--timeout",type=int,default=90)
    q=sub.add_parser("cleanup"); q.add_argument("--state",default="pinggy-endpoint")
    q=sub.add_parser("_listen"); q.add_argument("--role",choices=ROLES,required=True); q.add_argument("--duration",type=int,default=180)
    a=p.parse_args(); run_id=os.environ["GITHUB_RUN_ID"]

    if a.cmd == "serve":
        root=pathlib.Path(a.out); root.mkdir(parents=True,exist_ok=True)
        role=a.role; local_port=PORTS[role]
        listener_log=open(root/"listener.log","w")
        lp=subprocess.Popen([sys.executable,str(pathlib.Path(__file__).resolve()),"_listen",
            "--role",role,"--duration","180"],stdin=subprocess.DEVNULL,stdout=listener_log,
            stderr=subprocess.STDOUT,start_new_session=True)
        ready=False
        for _ in range(30):
            if lp.poll() is not None: raise SystemExit("Local listener exited")
            try:
                with socket.create_connection(("127.0.0.1",local_port),timeout=.3): ready=True
                break
            except OSError: time.sleep(.2)
        if not ready: lp.terminate(); raise SystemExit("Local listener loopback check failed")
        sshlog=open(root/"pinggy-ssh.log","w")
        cmd=["ssh","-p","443","-o","BatchMode=yes","-o","StrictHostKeyChecking=accept-new",
             "-o","ServerAliveInterval=20","-o","ExitOnForwardFailure=yes",
             "-R",f"0:127.0.0.1:{local_port}","tcp@free.pinggy.io"]
        sp=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=sshlog,stderr=subprocess.STDOUT,
                            start_new_session=True)
        endpoint=None; deadline=time.monotonic()+35
        while time.monotonic()<deadline:
            if sp.poll() is not None: break
            try:
                content=(root/"pinggy-ssh.log").read_text(errors="replace")
                matches=ENDPOINT_RE.findall(content)
                if matches:
                    host,port=matches[-1]; endpoint={"host":host,"port":int(port)}; break
            except OSError: pass
            time.sleep(.5)
        if not endpoint:
            sp.terminate()
            lp.terminate()
            tail=(root/"pinggy-ssh.log").read_text(errors="replace")[-3000:]
            raise SystemExit("Pinggy endpoint not detected. SSH output:\n"+tail)
        data={"protocol":PROTO,"role":role,**endpoint,"listener_pid":lp.pid,"tunnel_pid":sp.pid}
        (root/"endpoint.json").write_text(json.dumps(data,indent=2))
        print(f"PINGGY_ENDPOINT_READY role={role} host={endpoint['host']} port={endpoint['port']}")
        return

    if a.cmd == "_listen":
        listener(a.role,run_id,a.duration); return

    if a.cmd == "wait-results":
        expected={"mf-pinggy-result-"+r for r in ROLES}; deadline=time.monotonic()+a.timeout
        while time.monotonic()<deadline:
            if expected <= artifact_names():
                print("PINGGY_BOTH_DIRECTIONS_ATTEMPTED=TRUE"); return
            time.sleep(3)
        raise SystemExit("PINGGY_RESULT_TIMEOUT missing="+repr(sorted(expected-artifact_names())))

    if a.cmd == "wait":
        expected={"mf-pinggy-"+r for r in ROLES}; deadline=time.monotonic()+a.timeout
        while time.monotonic()<deadline:
            if expected <= artifact_names():
                print(f"PINGGY_ENDPOINTS_READY count={len(ROLES)}"); return
            time.sleep(3)
        raise SystemExit("PINGGY_ENDPOINT_TIMEOUT missing="+repr(sorted(expected-artifact_names())))

    if a.cmd == "probe":
        role=os.environ["MATRIXFLOW_ROLE"]; results=[]; records=[]
        for peer in ROLES:
            if peer==role: continue
            ep=json.loads((pathlib.Path(a.peers)/("mf-pinggy-"+peer)/"endpoint.json").read_text())
            if ep.get("protocol")!=PROTO or ep.get("role")!=peer: raise SystemExit("Invalid peer endpoint")
            nonce=hashlib.sha256(f"{run_id}:{role}:{peer}".encode()).hexdigest()[:24]
            payload=bytes((i*17 + ROLES.index(role)*31) & 255 for i in range(16384))
            digest=hashlib.sha256(payload).hexdigest()
            msg={"protocol":PROTO,"run_id":run_id,"source":role,"target":peer,"nonce":nonce,
                 "payload_bytes":len(payload),"sha256":digest}
            start=time.perf_counter(); status="FAIL"; detail=""
            try:
                addresses=socket.getaddrinfo(ep["host"],ep["port"],family=socket.AF_INET,type=socket.SOCK_STREAM)
                if not addresses: raise OSError("no IPv4 address for Pinggy endpoint")
                family,socktype,proto,_,sockaddr=addresses[0]
                with socket.socket(family,socktype,proto) as sock:
                    sock.settimeout(12); sock.connect(sockaddr)
                    sock.settimeout(8); sock.sendall((json.dumps(msg)+"\n").encode()+payload); reply=read_line(sock)
                elapsed=(time.perf_counter()-start)*1000
                if (reply.get("ok") and reply.get("role")==peer and reply.get("nonce")==nonce
                    and reply.get("payload_bytes")==len(payload) and reply.get("sha256")==digest): status="PASS"
                else: detail="invalid_binary_ack"
            except Exception as exc:
                elapsed=None; detail=type(exc).__name__+":"+str(exc)
            print(f"PINGGY_EDGE_{status} {role}->{peer} latency_ms={elapsed if elapsed is not None else 'NA'} detail={detail}")
            records.append({"source":role,"target":peer,"status":status,"latency_ms":elapsed,"payload_bytes":len(payload),"sha256":digest,"detail":detail})
            results.append(status)
        result_path=pathlib.Path(a.result); result_path.parent.mkdir(parents=True,exist_ok=True)
        result_path.write_text(json.dumps({"role":role,"records":records},indent=2))
        print(f"PINGGY_NODE_SUMMARY role={role} outbound_pass={results.count('PASS')}/{len(results)}")
        return

    if a.cmd == "cleanup":
        root=pathlib.Path(a.state); f=root/"endpoint.json"
        if f.exists():
            ep=json.loads(f.read_text())
            for key in ("tunnel_pid","listener_pid"):
                try: os.kill(int(ep[key]),15)
                except (OSError,KeyError,ValueError): pass
        return

if __name__=="__main__":
    main()
