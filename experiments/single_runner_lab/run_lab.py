#!/usr/bin/env python3
"""MatrixFlow single-runner compute lab: reproducible CPU, FP4 and lattice probes."""
from __future__ import annotations
import json, os, platform, shutil, subprocess, sys, time
from pathlib import Path
OUT = Path("matrixflow-lab-results")
OUT.mkdir(exist_ok=True)

def command(args):
    try: return subprocess.run(args, text=True, capture_output=True, timeout=15).stdout.strip()
    except Exception as exc: return f"unavailable: {exc}"

def timed(fn, repeats=5):
    samples=[]; result=None
    for _ in range(repeats):
        t=time.perf_counter(); result=fn(); samples.append(time.perf_counter()-t)
    samples.sort()
    return {"median_seconds":samples[len(samples)//2],"min_seconds":samples[0],"repeats":repeats},result

def cpu_summary():
    info={}
    for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
        if line.startswith(("model name","vendor_id","cpu family","cache size")):
            k,v=line.split(":",1); info.setdefault(k.strip(),v.strip())
    mem={}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemTotal:","MemAvailable:","SwapTotal:")):
            k,v=line.split(":",1); mem[k]=v.strip()
    return {"platform":platform.platform(),"machine":platform.machine(),"logical_cpus":os.cpu_count(),
            "cpu":info,"memory":mem,"lscpu":command(["lscpu"]),
            "cache_topology":command(["lscpu","-C"]),"disk":shutil.disk_usage(".")._asdict()}

def fp4_roundtrip():
    import numpy as np
    x=np.arange(1_000_000,dtype=np.uint8)%16
    packed=(x[0::2] | (x[1::2]<<4)).astype(np.uint8)
    decoded=np.empty(x.size,dtype=np.uint8)
    decoded[0::2]=packed&15; decoded[1::2]=(packed>>4)&15
    assert np.array_equal(x,decoded)
    h=__import__("hashlib").sha256
    return {"symbols":int(x.size),"packed_bytes":int(packed.nbytes),
            "bytes_per_symbol":packed.nbytes/x.size,"exact":True,
            "sha256_input":h(x.tobytes()).hexdigest(),"sha256_rebuilt":h(decoded.tobytes()).hexdigest()}

def lattice_probe():
    import numpy as np
    rng=np.random.default_rng(20261227)
    a=rng.integers(0,16,(256,256),dtype=np.uint8); b=rng.integers(0,16,(256,256),dtype=np.uint8)
    ref=(a.astype(np.uint16)@b.astype(np.uint16))%16
    def tiled():
        out=np.zeros((256,256),dtype=np.uint32)
        for k in range(0,256,32): out+=a[:,k:k+32].astype(np.uint32)@b[k:k+32,:].astype(np.uint32)
        return (out%16).astype(np.uint8)
    metrics,got=timed(tiled,7); assert np.array_equal(ref.astype(np.uint8),got)
    x=np.arange(1<<20,dtype=np.uint8); y=np.bitwise_xor(x,0xA5)
    return {"shape":[256,256],"tile":32,"ring":"Z/16Z",
            "tiled_median_seconds":metrics["median_seconds"],
            "tiled_gops_per_second":(2*256**3/metrics["median_seconds"])/1e9,
            "exact_vs_reference":True,"gf2_xor_bytes":int(y.nbytes)}

def main():
    report={"schema":"matrixflow.single-runner-lab.v1","runner":cpu_summary(),"python":sys.version,"experiments":{}}
    import numpy as np
    report["numpy"]=np.__version__
    report["experiments"]["fp4"]=fp4_roundtrip()
    report["experiments"]["z16_lattice"]=lattice_probe()
    try:
        from threadpoolctl import threadpool_info
        report["threadpools"]=threadpool_info()
    except Exception: pass
    a=np.random.default_rng(7).random((768,768),dtype=np.float32)
    b=np.random.default_rng(8).random((768,768),dtype=np.float32)
    m,_=timed(lambda:a@b,5); m["gflop_per_second"]=(2*768**3/m["median_seconds"])/1e9
    report["experiments"]["dense_fp32_matmul"]=m
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    lines=["# MatrixFlow Single-Runner Lab","",f"- Platform: {report['runner']['platform']}",
           f"- Logical CPUs: {report['runner']['logical_cpus']}",f"- Python: {sys.version.split()[0]}",
           f"- NumPy: {report['numpy']}","","## Verified experiments",""]
    for name,values in report["experiments"].items():
        lines += [f"### {name}","","    "+json.dumps(values,indent=2).replace("\n","\n    " ),""]
    lines += ["## Interpretation","",
      "FP4 is tested as exact nibble packing, not as lossless compression of arbitrary floating-point values.",
      "The Z16 lattice result is checked against a direct reference implementation.",
      "Performance numbers describe this runner instance and are not portable hardware guarantees.",""]
    (OUT/"report.md").write_text("\n".join(lines))
    print(json.dumps({"status":"PASS","results":str(OUT),"experiments":list(report["experiments"])},indent=2))
if __name__=="__main__": main()
