from __future__ import annotations
import hashlib,json,platform,time
from pathlib import Path
import numpy as np
from .codec import bytes_to_dna,dna_to_bytes,pack_nibbles,unpack_nibbles,xor_parity_encode,xor_parity_recover
def result(name,start,**metrics):
    return {"experiment":name,"status":"passed","elapsed_seconds":round(time.perf_counter()-start,6),
            "python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform(),**metrics}
def run_lattice():
    start=time.perf_counter(); rng=np.random.default_rng(64064)
    cube=rng.integers(0,16,(64,64,64),dtype=np.uint8); packed=pack_nibbles(cube)
    restored=unpack_nibbles(packed,cube.size).reshape(cube.shape)
    if not np.array_equal(cube,restored): raise AssertionError("FP4 cube round-trip failed")
    return result("lattice",start,dimensions=[64,64,64],cells=int(cube.size),bits_per_cell=4,
                  raw_bytes=len(packed),unpacked_bytes=int(cube.nbytes),exact=True,sha256=hashlib.sha256(packed).hexdigest())
def run_holographic():
    start=time.perf_counter(); rng=np.random.default_rng(1103)
    payload=rng.integers(0,256,1024*1024,dtype=np.uint8).tobytes()
    shards,length=xor_parity_encode(payload,3); damaged=list(shards); damaged[1]=None
    recovered=xor_parity_recover(damaged,length)
    if recovered!=payload: raise AssertionError("single-erasure reconstruction failed")
    physical=sum(map(len,shards))
    return result("holographic_xor",start,payload_bytes=len(payload),physical_bytes=physical,
                  redundancy_ratio=round(physical/len(payload),4),erased_shard=1,recovered_exactly=True,
                  sha256=hashlib.sha256(recovered).hexdigest())
def run_dna():
    start=time.perf_counter(); rng=np.random.default_rng(4404)
    payload=rng.integers(0,256,256*1024,dtype=np.uint8).tobytes()
    sequence=bytes_to_dna(payload); recovered=dna_to_bytes(sequence)
    if recovered!=payload: raise AssertionError("DNA-inspired round-trip failed")
    return result("dna_four_state",start,payload_bytes=len(payload),symbols=len(sequence),
                  symbols_per_byte=4,information_bits_per_symbol=2,exact=True,sha256=hashlib.sha256(recovered).hexdigest())
def run_logic():
    start=time.perf_counter(); v=np.arange(16,dtype=np.uint8); a,b=np.meshgrid(v,v,indexing="ij")
    ops={"AND":np.bitwise_and(a,b),"OR":np.bitwise_or(a,b),"XOR":np.bitwise_xor(a,b)}
    sums=a.astype(np.uint16)+b.astype(np.uint16); low=sums&15; carry=sums>>4
    for x in range(16):
        for y in range(16):
            assert ops["AND"][x,y]==(x&y) and ops["OR"][x,y]==(x|y) and ops["XOR"][x,y]==(x^y)
            assert low[x,y]==((x+y)&15) and carry[x,y]==((x+y)>>4)
    return result("fp4_logic",start,input_combinations=256,operations_checked=list(ops)+["4-bit addition","carry"],exact=True)
def run_controller():
    start=time.perf_counter()
    from MatrixLTO.lto_controller import MatrixLTOTape
    tape=MatrixLTOTape(rows=64,columns=64,block_size=256); payload=bytes(range(256))*8
    tape.load(); written=tape.write(payload); tape.rewind(); recovered=tape.read(len(payload))
    if recovered!=payload or written!=len(payload): raise AssertionError("MatrixLTO integration failed")
    return result("controller_integration",start,geometry=[64,64],payload_bytes=len(payload),exact=True)
RUNNERS={"lattice":run_lattice,"holographic":run_holographic,"dna":run_dna,"logic":run_logic,"controller":run_controller}
def run_and_write(name,output_dir="results"):
    if name not in RUNNERS: raise ValueError(f"unknown experiment {name!r}")
    report=RUNNERS[name](); folder=Path(output_dir); folder.mkdir(parents=True,exist_ok=True)
    (folder/f"{name}.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report
