"""Authenticated localhost TCP relay proof for MFNF tile frames.

Two independent worker socket sessions connect outbound to a coordinator.
The coordinator authenticates a signed tile packet and forwards it to its
destination. This is a localhost transport test, not a WAN/NAT test.
"""
from __future__ import annotations
import base64, hashlib, hmac, json, os, socket, ssl, struct, threading, time
from mfnf_tile_envelope import TileEnvelope, to_mf4_frame, from_mf4_frame
from mf_tcp_protocol import encode_frame, recv_frame

TOKEN = b"ephemeral-test-token-generated-per-run"

def tls_contexts():
    """Build verified TLS contexts from ephemeral CI-generated test material."""
    cert = os.environ["MFNF_TLS_CERT"]
    key = os.environ["MFNF_TLS_KEY"]
    ca = os.environ["MFNF_TLS_CA"]
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.minimum_version = ssl.TLSVersion.TLSv1_2
    server.load_cert_chain(certfile=cert, keyfile=key)
    client = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=ca)
    client.minimum_version = ssl.TLSVersion.TLSv1_2
    client.check_hostname = True
    client.verify_mode = ssl.CERT_REQUIRED
    return server, client
A=(1,2,3,4); B=(5,6,7,7)

def send_record(sock, record):
    raw=json.dumps(record,separators=(",",":")).encode()
    sock.sendall(struct.pack("!I",len(raw))+raw)

def recv_exact(sock,n):
    out=bytearray()
    while len(out)<n:
        part=sock.recv(n-len(out))
        if not part: raise EOFError("peer closed connection")
        out.extend(part)
    return bytes(out)

def recv_record(sock):
    n=struct.unpack("!I",recv_exact(sock,4))[0]
    if n>2*1024*1024: raise ValueError("relay record too large")
    return json.loads(recv_exact(sock,n))

def signature(frame_bytes):
    return hmac.new(TOKEN,frame_bytes,hashlib.sha256).hexdigest()

class Relay:
    def __init__(self, tls_server_context):
        self.tls_server_context = tls_server_context
        self.server=socket.socket()
        self.server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        self.server.bind(("127.0.0.1",0)); self.server.listen()
        self.port=self.server.getsockname()[1]
        self.peers={}; self.lock=threading.Lock(); self.registered=threading.Event()
        self.errors=[]; self.thread=threading.Thread(target=self.run,daemon=True)
    def start(self): self.thread.start()
    def run(self):
        try:
            for _ in range(2):
                conn,_=self.server.accept()
                threading.Thread(target=self.handle,args=(conn,),daemon=True).start()
        except Exception as e: self.errors.append(str(e))
    def handle(self,conn):
        try:
            conn = self.tls_server_context.wrap_socket(conn, server_side=True)
            hello=recv_record(conn)
            worker=hello["worker"]
            expected=hmac.new(TOKEN,("register:"+worker).encode(),hashlib.sha256).hexdigest()
            if not hmac.compare_digest(hello.get("auth",""),expected):
                raise PermissionError("worker authentication failed")
            with self.lock:
                self.peers[worker]=conn
                if len(self.peers)==2: self.registered.set()
            while True:
                msg=recv_record(conn)
                if msg["kind"]=="tile":
                    raw=base64.b64decode(msg["frame"],validate=True)
                    if not hmac.compare_digest(msg["auth"],signature(raw)):
                        raise PermissionError("tile authentication failed")
                    with self.lock: target=self.peers[msg["to"]]
                    send_record(target,{"kind":"tile","frame":msg["frame"]})
                elif msg["kind"]=="result":
                    with self.lock: target=self.peers[msg["to"]]
                    send_record(target,msg)
                elif msg["kind"]=="stop":
                    break
        except EOFError:
            pass
        except Exception as e:
            self.errors.append(str(e))
        finally:
            try: conn.close()
            except OSError: pass
    def close(self):
        try: self.server.close()
        except OSError: pass

def worker(worker_id, port, output, ready, start_event, tls_client_context):
    raw = socket.create_connection(("127.0.0.1",port),timeout=5)
    s = tls_client_context.wrap_socket(raw, server_hostname="localhost")
    auth=hmac.new(TOKEN,("register:"+worker_id).encode(),hashlib.sha256).hexdigest()
    send_record(s,{"worker":worker_id,"auth":auth})
    ready.set(); start_event.wait(5)
    if worker_id=="worker-a":
        env=TileEnvelope("loopback","int4-matmul","worker-a","worker-b",1,
            "tensor-0",(0,0,0),"int4",(2,2,2),bytes.fromhex("12 34 56 77"))
        frame=encode_frame(to_mf4_frame(env,peer_id=1))
        send_record(s,{"kind":"tile","to":"worker-b",
            "frame":base64.b64encode(frame).decode(),"auth":signature(frame)})
        result=recv_record(s)
        output["result"]=result["result"]
    else:
        msg=recv_record(s)
        frame=base64.b64decode(msg["frame"],validate=True)
        # Parse MF4 through the existing protocol reader over a socketpair.
        left,right=socket.socketpair()
        try:
            left.sendall(frame); parsed=recv_frame(right)
        finally:
            left.close(); right.close()
        env=from_mf4_frame(parsed,expected_peer_id=1)
        vals=[]
        for b in env.payload:
            for n in (b>>4,b&15): vals.append(n-16 if n&8 else n)
        lhs,rhs=vals[:4],vals[4:]
        result=[sum(lhs[r*2+k]*rhs[k*2+c] for k in range(2))
                for r in range(2) for c in range(2)]
        send_record(s,{"kind":"result","to":"worker-a","result":result})
    s.close()

def run():
    tls_server_context, tls_client_context = tls_contexts()
    relay=Relay(tls_server_context); relay.start()
    ready_a=threading.Event(); ready_b=threading.Event(); go=threading.Event()
    output={}
    a=threading.Thread(target=worker,args=("worker-a",relay.port,output,ready_a,go,tls_client_context))
    b=threading.Thread(target=worker,args=("worker-b",relay.port,output,ready_b,go,tls_client_context))
    started=time.perf_counter(); a.start(); b.start()
    if not ready_a.wait(5) or not ready_b.wait(5): raise RuntimeError("workers did not connect")
    if not relay.registered.wait(5): raise RuntimeError("relay did not authenticate both workers")
    go.set(); a.join(5); b.join(5)
    elapsed=(time.perf_counter()-started)*1000
    relay.close()
    expected=[19,20,43,46]
    if output.get("result")!=expected: raise AssertionError(f"{output.get('result')} != {expected}")
    if relay.errors: raise RuntimeError("; ".join(relay.errors))
    print(json.dumps({"passed":True,"transport":"TLS 1.2+ live TCP loopback via authenticated relay",
        "workers":2,"result":output["result"],"elapsed_ms":elapsed,
        "payload_bytes":4,"tls_verified":True,"hmac_sha256":True},sort_keys=True))

if __name__=="__main__": run()
