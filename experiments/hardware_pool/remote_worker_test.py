#!/usr/bin/env python3
"""Local two-worker integration test for remote hardware-pool task execution."""
import os, subprocess, tempfile, threading
from pathlib import Path
from remote_worker import WORKERS, run_peer
from reverse_tcp_bridge import BridgeController
from secure_tls_stream import certificate_sha256
from virtual_port_map import VirtualPortRegistry

def main():
    with tempfile.TemporaryDirectory() as td:
        cert,key=Path(td)/"controller.crt",Path(td)/"controller.key"
        subprocess.run(["openssl","req","-x509","-newkey","rsa:2048","-sha256",
          "-nodes","-days","1","-keyout",str(key),"-out",str(cert),
          "-subj","/CN=matrixflow-local-hardware-pool",
          "-addext","subjectAltName=IP:127.0.0.1"],check=True,
          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        os.chmod(key,0o600)
        fingerprint=certificate_sha256(cert)
        registry=VirtualPortRegistry(WORKERS,port_services={19392:"fp4-worker"})
        routes={WORKERS[0]:WORKERS[1],WORKERS[1]:WORKERS[0]}
        controller=BridgeController(list(WORKERS),"local/matrixflow","local-run",
          "local","local-sha",certfile=str(cert),keyfile=str(key),
          source_workers=list(WORKERS),routes=routes,expected_reports=2,
          auth_validator=lambda *args:None,port=0,virtual_ports=registry)
        port=controller.start()
        url=f"ws://127.0.0.1:{port}/mfrpc"
        results,errors={},[]
        def run(node,target):
            try:
                token="local-test-token-"+node+"-"+"x"*48
                results[node]=run_peer(url,token,"local/matrixflow","local-run",
                  node,target,registry.address_for(target),fingerprint,timeout=30)
            except Exception as exc: errors.append((node,repr(exc)))
        threads=[
          threading.Thread(target=run,args=(WORKERS[0],WORKERS[1]),daemon=True),
          threading.Thread(target=run,args=(WORKERS[1],WORKERS[0]),daemon=True)]
        try:
            for thread in threads: thread.start()
            assert controller.ready.wait(15),"both local worker sessions did not authenticate"
            assert controller.result.wait(30),"both remote task reports did not arrive"
            # BridgeController signals the report before MuxTunnel sends its OPEN acknowledgement.
            # Let both acknowledgements flush before graceful session teardown.
            import time; time.sleep(1.5)
            controller.close()
            for thread in threads: thread.join(8)
            assert not any(t.is_alive() for t in threads),"worker session did not stop"
            assert not errors,errors
            assert set(results)==set(WORKERS),results
            assert all(item["task_pass"] for item in results.values()),results
            assert len(controller.result_record)==2,controller.result_record
            print("LOCAL_HARDWARE_POOL_REMOTE_TASKS_PASS",results)
            print("LOCAL_HARDWARE_POOL_BIDIRECTIONAL_PASS",controller.result_record)
        finally:
            controller.close()
            for thread in threads: thread.join(2)
if __name__=="__main__": main()
