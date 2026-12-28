#!/usr/bin/env python3
"""Five-node MatrixFlow MFC1 binary mesh over temporary Pinggy TCP tunnels.

Run-scoped 16 KiB binary frames are sent and SHA-256 checked. Do not send
secrets or production data; Pinggy endpoints are public and dynamic.
"""
import argparse, hashlib, json, os, pathlib, re, socket, struct, subprocess, sys, time, urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "experiments" / "network_controller"))
from protocol import encode_frame, decode_frame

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
            while True:
                try:
                    msg, payload = recv_mfc1(conn)
                except ConnectionError:
                    break
                try:
                    digest = hashlib.sha256(payload).hexdigest()
                    valid = (msg.get("protocol") == "MFC1" and msg.get("run_id") == run_id
                             and msg.get("target") == role and msg.get("source") in ROLES
                             and msg.get("kind") == "DATA" and len(payload) == msg.get("payload_bytes"))
                    ack = encode_frame({
                        "kind": "ACK", "run_id": run_id, "source": role,
                        "target": msg.get("source"), "message_id": msg.get("message_id"),
                        "nonce": msg.get("nonce"), "accepted_bytes": len(payload),
                        "payload_sha256": digest, "accepted": bool(valid)
                    }, b"")
                    conn.sendall(ack)
                    print(f"PINGGY_INBOUND_{'PASS' if valid else 'REJECT'} role={role} bytes={len(payload)} sha256={digest}", flush=True)
                    if not valid:
                        break
                except Exception as exc:
                    print(f"PINGGY_INBOUND_ERROR role={role} error={type(exc).__name__}:{exc}", flush=True)
                    break
    srv.close()

def artifact_names():
    repo, run, token = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_TOKEN"]
    url = f"https://api.github.com/repos/{repo}/actions/runs/{run}/artifacts?per_page=100"
    req = urllib.request.Request(url, headers={"Authorization":"Bearer "+token,
        "Accept":"application/vnd.github+json", "X-GitHub-Api-Version":"2022-11-28"})
    with urllib.request.urlopen(req, timeout=12) as r:
        return {x["name"] for x in json.load(r).get("artifacts", []) if not x.get("expired")}

def recv_exact(sock, size):
    data = bytearray()
    while len(data) < size:
        part = sock.recv(min(8192, size - len(data)))
        if not part:
            raise ConnectionError("peer closed before complete MFC1 frame")
        data.extend(part)
    return bytes(data)

def recv_mfc1(sock):
    fixed = recv_exact(sock, 8)
    if fixed[:4] != b"MFC1":
        raise ValueError("invalid MFC1 magic")
    header_size = struct.unpack("!I", fixed[4:8])[0]
    if header_size < 2 or header_size > 4096:
        raise ValueError("invalid MFC1 header size")
    header = recv_exact(sock, header_size)
    metadata = json.loads(header.decode("utf-8"))
    payload_size = int(metadata.get("payload_bytes", -1))
    if payload_size < 0 or payload_size > 65536:
        raise ValueError("MFC1 payload outside test bounds")
    payload = recv_exact(sock, payload_size)
    return decode_frame(fixed + header + payload)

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
            base_nonce=hashlib.sha256(f"{run_id}:{role}:{peer}".encode()).hexdigest()[:20]
            start=time.perf_counter(); status="FAIL"; detail=""; digests=[]
            try:
                addresses=socket.getaddrinfo(ep["host"],ep["port"],family=socket.AF_INET,type=socket.SOCK_STREAM)
                if not addresses: raise OSError("no IPv4 address for Pinggy endpoint")
                family,socktype,proto,_,sockaddr=addresses[0]
                with socket.socket(family,socktype,proto) as sock:
                    sock.settimeout(12); sock.connect(sockaddr); sock.settimeout(8)
                    for sequence in range(4):
                        nonce=f"{base_nonce}-{sequence}"
                        payload_path=pathlib.Path("node-payload.bin")
                        if not payload_path.is_file():
                            raise FileNotFoundError("cache_virtual_logic_node did not create node-payload.bin")
                        payload=payload_path.read_bytes()
                        if len(payload)!=16384:
                            raise ValueError(f"expected 16384-byte computed payload, got {len(payload)}")
                        digest=hashlib.sha256(payload).hexdigest(); digests.append(digest)
                        frame=encode_frame({
                            "kind":"DATA","run_id":run_id,"source":role,"target":peer,
                            "message_id":nonce,"nonce":nonce,"sequence":sequence,
                            "content_type":"application/octet-stream"
                        },payload)
                        sock.sendall(frame); reply,ack_payload=recv_mfc1(sock)
                        valid=(reply.get("protocol")=="MFC1" and reply.get("kind")=="ACK"
                            and reply.get("accepted") is True and reply.get("source")==peer
                            and reply.get("target")==role and reply.get("message_id")==nonce
                            and reply.get("nonce")==nonce and reply.get("accepted_bytes")==len(payload)
                            and reply.get("payload_sha256")==digest and ack_payload==b"")
                        if not valid: raise ValueError(f"invalid MFC1 ACK for message {sequence}")
                elapsed=(time.perf_counter()-start)*1000; status="PASS"
            except Exception as exc:
                elapsed=None; detail=type(exc).__name__+":"+str(exc)
            print(f"PINGGY_EDGE_{status} {role}->{peer} latency_ms={elapsed if elapsed is not None else 'NA'} detail={detail}")
            records.append({"source":role,"target":peer,"status":status,"latency_ms":elapsed,"messages":4,"payload_bytes":65536,"payload_source":"cache-resident MatrixFlow virtual logic output","sha256s":digests,"detail":detail})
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
