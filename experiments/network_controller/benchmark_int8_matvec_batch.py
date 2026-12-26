#!/usr/bin/env python3
"""Compare Python reference and native C for one shared matrix and many vectors."""
import argparse,json,statistics,time
from compute_queue_batch_worker import make_payload,python_batch,native_batch,load_kernel

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--library",required=True); p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--iterations",type=int,default=3); p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--output"); a=p.parse_args()
    if a.repeats<3 or a.iterations<1: raise ValueError("repeats >=3 and iterations >=1 required")
    fn,lib=load_kernel(a.library); payload=make_payload(20261226,batch=a.batch_size)
    expected=python_batch(payload); actual=native_batch(payload,fn)
    if expected!=actual: raise RuntimeError("native batch result differs from Python reference")
    py=[]; cc=[]
    def measure(fn):
        start=time.perf_counter_ns()
        for _ in range(a.iterations): fn(payload)
        return (time.perf_counter_ns()-start)/a.iterations
    for i in range(a.repeats):
        if i%2: cc.append(measure(lambda x:native_batch(x,fn))); py.append(measure(python_batch))
        else: py.append(measure(python_batch)); cc.append(measure(lambda x:native_batch(x,fn)))
    pm,cm=statistics.median(py),statistics.median(cc)
    result={"batch_size":a.batch_size,"rows":128,"columns":128,"vectors":a.batch_size,
      "macs_per_batch":a.batch_size*128*128,"input_bytes":len(payload),"output_bytes":len(actual),
      "python_ms":pm/1e6,"native_ms":cm/1e6,"speedup":pm/cm,
      "python_vectors_per_second":a.batch_size*1e9/pm,"native_vectors_per_second":a.batch_size*1e9/cm,
      "native_matches_python":True,"python_samples_ns":py,"native_samples_ns":cc}
    print("MFC_INT8_BATCH_BENCHMARK="+json.dumps(result,sort_keys=True),flush=True)
    if a.output:
        with open(a.output,"w",encoding="utf-8") as f: json.dump(result,f,indent=2)
    print("MFC_INT8_BATCH_BENCHMARK=PASS",flush=True)
if __name__=="__main__": main()
