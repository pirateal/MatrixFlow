#!/usr/bin/env python3
"""Local hub-router and transport benchmark; never presents loopback as WAN data."""
import argparse, hashlib, json, os, socket, socketserver, ssl, subprocess, sys
import tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

class EchoHandler(socketserver.BaseRequestHandler):
    def handle(self):
        # Buffer until FIN, then echo. This avoids a full-duplex benchmark
        # deadlock when the client sends a payload larger than its receive
        # window before it starts reading the echo response.
        chunks=[]
        while True:
            data=self.request.recv(256*1024)
            if not data: break
            chunks.append(data)
        for data in chunks:
            self.request.sendall(data)

class EchoServer(socketserver.ThreadingTCPServer):
    allow_reuse_address=True
    daemon_threads=True

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        return s.getsockname()[1]

def wait_listener(port, timeout=15):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        try:
            with socket.create_connection(("127.0.0.1",port),timeout=.2): return
        except OSError: time.sleep(.05)
    raise TimeoutError(f"listener {port} unavailable")

def transfer(port, payload):
    start=time.perf_counter()
    with socket.create_connection(("127.0.0.1",port),timeout=30) as s:
        s.settimeout(60)
        s.sendall(payload)
        s.shutdown(socket.SHUT_WR)
        chunks=[]; total=0
        while total<len(payload):
            part=s.recv(min(256*1024,len(payload)-total))
            if not part: break
            chunks.append(part); total+=len(part)
    actual=b"".join(chunks)
    if actual!=payload: raise RuntimeError("echo payload mismatch")
    return time.perf_counter()-start, hashlib.sha256(actual).hexdigest()

def batch(port, size, concurrency, seed):
    payload=bytes((i*31+seed)&255 for i in range(size))
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results=list(pool.map(lambda _:transfer(port,payload),range(concurrency)))
    elapsed=time.perf_counter()-start
    total=size*concurrency
    return {"bytes_each":size,"concurrency":concurrency,"total_bytes":total,
            "elapsed_seconds":round(elapsed,6),
            "aggregate_mbps":round(total*8/max(elapsed,1e-9)/1e6,3),
            "rtt_seconds_each":[round(x[0],6) for x in results],
            "sha256_unique":len({x[1] for x in results})==1}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--network-source",required=True)
    p.add_argument("--output",default="router-benchmark.json")
    a=p.parse_args()
    sys.path.insert(0,str(Path(a.network_source).resolve()))
    from tcp_mux_fabric import FabricController
    import direct_quic_transport as quic

    report={"schema":"matrixflow.router-benchmark.v1",
            "scope":"single GitHub runner, local loopback only; not a WAN/network qualification",
            "tcp_mux_hub":[],"direct_tcp_loopback":[],"quic_loopback":{}}
    def checkpoint():
        Path(a.output).write_text(json.dumps(report,indent=2)+"\\n")
    echo_a=EchoServer(("127.0.0.1",0),EchoHandler)
    echo_b=EchoServer(("127.0.0.1",0),EchoHandler)
    for server in (echo_a,echo_b):
        threading.Thread(target=server.serve_forever,daemon=True).start()
    ep_a=("127.0.0.1",echo_a.server_address[1])
    ep_b=("127.0.0.1",echo_b.server_address[1])
    sizes=[64*1024,1024*1024,8*1024*1024]
    try:
        for size in sizes:
            print(f"BENCH_STAGE=direct_tcp size={size} concurrency=1",flush=True)
            item=batch(ep_b[1],size,1,7); report["direct_tcp_loopback"].append(item); checkpoint()
            print("BENCH_RESULT=direct_tcp "+json.dumps(item,sort_keys=True),flush=True)
            print(f"BENCH_STAGE=direct_tcp size={size} concurrency=4",flush=True)
            item=batch(ep_b[1],size,4,7); report["direct_tcp_loopback"].append(item); checkpoint()
            print("BENCH_RESULT=direct_tcp "+json.dumps(item,sort_keys=True),flush=True)
        with tempfile.TemporaryDirectory(prefix="mf-router-bench-") as td:
            cert=Path(td)/"cert.pem"; key=Path(td)/"key.pem"
            subprocess.run(["openssl","req","-x509","-newkey","rsa:2048",
                "-keyout",str(key),"-out",str(cert),"-days","1","-nodes",
                "-subj","/CN=localhost","-addext",
                "subjectAltName=DNS:localhost,IP:127.0.0.1"],
                check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            token="router-bench-"+os.urandom(32).hex()
            proxy_a,proxy_b=free_port(),free_port()
            while proxy_a==proxy_b: proxy_b=free_port()
            fabric=FabricController("127.0.0.1",0,token,str(cert),str(key),{
                ("worker-a","worker-b"):{ep_b},
                ("worker-b","worker-a"):{ep_a},
            }).start()
            workers=[]
            try:
                common=[sys.executable,str(Path(a.network_source)/"tcp_mux_fabric.py"),
                    "worker","--controller","127.0.0.1","--port",str(fabric.address[1]),
                    "--token",token,"--ca",str(cert),"--server-name","localhost"]
                workers.append(subprocess.Popen(common+[
                    "--node-id","worker-a","--allow-destination",f"{ep_a[0]}:{ep_a[1]}",
                    "--listen-port",str(proxy_a),"--target-node","worker-b",
                    "--target-host",ep_b[0],"--target-port",str(ep_b[1])],
                    stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT))
                workers.append(subprocess.Popen(common+[
                    "--node-id","worker-b","--allow-destination",f"{ep_b[0]}:{ep_b[1]}",
                    "--listen-port",str(proxy_b),"--target-node","worker-a",
                    "--target-host",ep_a[0],"--target-port",str(ep_a[1])],
                    stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT))
                if not fabric.wait_for_workers({"worker-a","worker-b"},timeout=20):
                    raise TimeoutError("both outbound authenticated worker links did not register")
                wait_listener(proxy_a); wait_listener(proxy_b)
                for direction,port in (("a_to_b",proxy_a),("b_to_a",proxy_b)):
                    for size in sizes:
                        for concurrency in (1,4):
                            print(f"BENCH_STAGE=tls_mux_hub direction={direction} size={size} concurrency={concurrency}",flush=True)
                            item=batch(port,size,concurrency,11)
                            item["direction"]=direction
                            report["tcp_mux_hub"].append(item); checkpoint()
                            print("BENCH_RESULT=tls_mux_hub "+json.dumps(item,sort_keys=True),flush=True)
            finally:
                for proc in workers:
                    proc.terminate()
                for proc in workers:
                    try: proc.wait(timeout=3)
                    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                fabric.close()
        # QUIC stream baseline: authenticated TLS 1.3 QUIC, four parallel streams.
        identity=quic.create_server_identity("matrixflow-router-bench",tempfile.mkdtemp(prefix="mf-quic-"))
        server_sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); server_sock.bind(("127.0.0.1",0))
        client_sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); client_sock.bind(("127.0.0.1",0))
        quic.STREAM_COUNT=4; quic.BYTES_PER_STREAM=256*1024
        print("BENCH_STAGE=quic_loopback streams=4 bytes_per_stream=262144",flush=True)
        server_result={}; server_errors=[]
        def server():
            try:
                server_result.update(quic.run_quic_transport(server_sock,role="server",
                    session="router-benchmark",auth_key=b"r"*32,server_name="matrixflow-router-bench",
                    certfile=identity["certfile"],keyfile=identity["keyfile"]))
            except Exception as exc: server_errors.append(f"{type(exc).__name__}: {exc}")
        thread=threading.Thread(target=server,daemon=True); thread.start()
        client_result=quic.run_quic_transport(client_sock,role="client",
            session="router-benchmark",auth_key=b"r"*32,
            peer_endpoint=server_sock.getsockname(),server_name="matrixflow-router-bench",
            ca_pem=identity["ca_pem"])
        thread.join(30)
        client_sock.close(); server_sock.close()
        if thread.is_alive() or server_errors: raise RuntimeError(f"QUIC server failed: {server_errors}")
        report["quic_loopback"]={"scope":"direct QUIC loopback, not hub forwarding",
            "streams":client_result["streams"],"bytes":client_result["bytes_echoed"],
            "elapsed_seconds":client_result["elapsed_seconds"],
            "throughput_mbps":client_result["throughput_mbps"],
            "handshake_ms":client_result["handshake_ms"],
            "ping_rtt_ms_p50":client_result["ping_rtt_ms_p50"],
            "sha256_verified":client_result["sha256_verified"],
            "server_bytes":server_result["bytes_received"]}
        checkpoint()
    finally:
        for server in (echo_a,echo_b):
            server.shutdown(); server.server_close()
    Path(a.output).write_text(json.dumps(report,indent=2)+"\n")
    print("MATRIXFLOW_ROUTER_BENCHMARK="+json.dumps(report,sort_keys=True),flush=True)
    print("MATRIXFLOW_ROUTER_BENCHMARK_PASS",flush=True)

if __name__=="__main__": main()
