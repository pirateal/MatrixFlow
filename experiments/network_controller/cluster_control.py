#!/usr/bin/env python3
"""Collect and validate the eight worker registrations on the ninth control node."""
from __future__ import annotations
import argparse, json, os, time
from agent import NetworkAgent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",required=True)
    parser.add_argument("--expected-workers",type=int,default=8)
    parser.add_argument("--timeout",type=int,default=240)
    parser.add_argument("--token-env",default="MFC_TOKEN")
    args=parser.parse_args()
    token=os.environ.get(args.token_env,"")
    if len(token)<100: raise SystemExit("missing or invalid short-lived GitHub OIDC token")
    client=NetworkAgent(args.url,"control",token,timeout=30)
    reports={}
    try:
        client.connect("matrixflow-control-node")
        deadline=time.monotonic()+args.timeout
        while len(reports)<args.expected_workers and time.monotonic()<deadline:
            item=client.receive(min(15,max(0,deadline-time.monotonic())))
            if item is None: continue
            metadata,payload=item
            try:
                report=json.loads(payload.decode("utf-8"))
                worker=report.get("worker_id")
                if metadata.get("from") != worker or not isinstance(worker,str) or not worker.startswith("worker-"):
                    raise ValueError("sender identity does not match worker report")
                if worker in reports: raise ValueError("duplicate worker report: "+worker)
                reports[worker]=report
                print("MFC_CONTROL_RECEIVED_WORKER="+worker,flush=True)
                print("MFC_CONTROL_WORKER_EXTERNAL_IPV4="+str(report.get("external_ipv4")),flush=True)
            finally:
                client.acknowledge(metadata["message_id"])
        expected={f"worker-{i}" for i in range(args.expected_workers)}
        if set(reports)!=expected:
            raise TimeoutError("missing worker registrations: "+repr(sorted(expected-set(reports))))
        missing_ip=[w for w,r in reports.items() if not r.get("external_ipv4")]
        summary={
            "workers_registered":len(reports),
            "expected_workers":args.expected_workers,
            "external_ipv4_discovered":args.expected_workers-len(missing_ip),
            "workers":reports,
        }
        print("MFC_NINE_NODE_CONTROL_PLANE_SUMMARY="+json.dumps(summary,sort_keys=True),flush=True)
        if missing_ip: raise RuntimeError("external IPv4 unavailable for: "+", ".join(missing_ip))
        print("MFC_NINE_NODE_CONTROL_PLANE=PASS",flush=True)
    finally: client.close()
if __name__=="__main__": main()
