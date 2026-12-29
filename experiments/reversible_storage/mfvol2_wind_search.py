#!/usr/bin/env python3
"""Stage 5: double-/triple-wind reversible transform search on 4 KiB tiles.

A "wind" is one reversible integer-domain transform applied before entropy
coding. The harness searches ordered compositions of one, two and three
different transforms. It always retains raw fallback and validates every
selected candidate by inverse reconstruction.
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, platform, random, zlib
from pathlib import Path
from mfvol2_neural_lattice import corpus, sha, TILE

IDS={"delta":1,"xor":2,"shuffle":3,"reverse":4,"lattice":5,"bitshuffle":6}
NAMES={v:k for k,v in IDS.items()}

def delta_f(b):
    o=bytearray(len(b))
    if b: o[0]=b[0]
    for i in range(1,len(b)): o[i]=(b[i]-b[i-1])&255
    return bytes(o)
def delta_i(b):
    o=bytearray(b)
    for i in range(1,len(o)): o[i]=(o[i]+o[i-1])&255
    return bytes(o)
def xor_f(b):
    o=bytearray(len(b))
    if b: o[0]=b[0]
    for i in range(1,len(b)): o[i]=b[i]^b[i-1]
    return bytes(o)
def xor_i(b):
    o=bytearray(b)
    for i in range(1,len(o)): o[i]^=o[i-1]
    return bytes(o)
def shuffle_f(b):
    if len(b)%16: raise ValueError("shuffle requires 16-byte row width")
    rows=len(b)//16
    return bytes(b[r*16+c] for c in range(16) for r in range(rows))
def shuffle_i(b):
    if len(b)%16: raise ValueError("shuffle requires 16-byte row width")
    rows=len(b)//16; o=bytearray(len(b))
    for c in range(16):
        for r in range(rows): o[r*16+c]=b[c*rows+r]
    return bytes(o)
def reverse_f(b): return b[::-1]
def reverse_i(b): return b[::-1]
def bitshuffle_f(b):
    if len(b)%8: raise ValueError("bitshuffle requires 8-byte groups")
    groups=len(b)//8; out=bytearray(len(b))
    for bit in range(8):
        base=bit*groups
        for g in range(groups):
            v=0
            for j in range(8): v |= ((b[g*8+j]>>bit)&1)<<j
            out[base+g]=v
    return bytes(out)
def bitshuffle_i(b):
    if len(b)%8: raise ValueError("bitshuffle requires 8-byte groups")
    groups=len(b)//8; out=bytearray(len(b))
    for bit in range(8):
        base=bit*groups
        for g in range(groups):
            v=b[base+g]
            for j in range(8): out[g*8+j] |= ((v>>j)&1)<<bit
    return bytes(out)
def lattice_f(b):
    o=bytearray(len(b)); reconstructed=bytearray()
    for i,x in enumerate(b):
        left=reconstructed[i-1] if i%256 else (reconstructed[i-256] if i>=256 else 0)
        up=reconstructed[i-256] if i>=256 else 0
        ul=reconstructed[i-257] if i%256 and i>=257 else up
        o[i]=x^((3*left+5*up+7*ul+11)&255)
        reconstructed.append(x)
    return bytes(o)
def lattice_i(b):
    o=bytearray()
    for i,x in enumerate(b):
        left=o[i-1] if i%256 else (o[i-256] if i>=256 else 0)
        up=o[i-256] if i>=256 else 0
        ul=o[i-257] if i%256 and i>=257 else up
        o.append(x^((3*left+5*up+7*ul+11)&255))
    return bytes(o)
FORWARD={"delta":delta_f,"xor":xor_f,"shuffle":shuffle_f,"reverse":reverse_f,"lattice":lattice_f,"bitshuffle":bitshuffle_f}
INVERSE={"delta":delta_i,"xor":xor_i,"shuffle":shuffle_i,"reverse":reverse_i,"lattice":lattice_i,"bitshuffle":bitshuffle_i}

def transform(data, chain):
    for name in chain: data=FORWARD[name](data)
    return data
def invert(data, chain):
    for name in reversed(chain): data=INVERSE[name](data)
    return data

def tile_candidates(tile):
    # Raw and direct entropy coding are mandatory controls.
    choices=[(len(tile),(),tile,"raw")]
    direct=zlib.compress(tile,9)
    choices.append((5+len(direct),(),direct,"zlib"))
    # Search ordered 1-, 2-, and 3-wind compositions without repeating a
    # transform. The chain ID bytes are charged to the stored candidate.
    for depth in (1,2,3):
        for chain in itertools.permutations(FORWARD,depth):
            transformed=transform(tile,chain)
            coded=zlib.compress(transformed,9)
            size=5+depth+len(coded)
            choices.append((size,chain,coded,"wind"))
    size,chain,payload,kind=min(choices,key=lambda x:(x[0],x[1],x[3]))
    if size>=len(tile): return len(tile),(),tile,"raw",len(choices)
    if kind=="zlib":
        recovered=zlib.decompress(payload)
    else:
        recovered=invert(zlib.decompress(payload),chain)
    if recovered!=tile: raise AssertionError("inverse chain failed")
    return size,chain,payload,kind,len(choices)

def run():
    rows=[]
    for name,source in corpus().items():
        total=0; depth_counts={"raw":0,"zlib":0,"single":0,"double":0,"triple":0}
        selected=[]; exact=True
        for start in range(0,len(source),TILE):
            tile=source[start:start+TILE]
            size,chain,payload,kind,_=tile_candidates(tile)
            total+=size
            if kind=="raw": depth_counts["raw"]+=1; decoded=payload
            elif kind=="zlib": depth_counts["zlib"]+=1; decoded=zlib.decompress(payload)
            else:
                depth_counts[{1:"single",2:"double",3:"triple"}[len(chain)]]+=1
                decoded=invert(zlib.decompress(payload),chain)
            exact &= decoded==tile
            selected.append("-".join(chain) if chain else kind)
        if not exact: raise SystemExit("exact reconstruction failed: "+name)
        rows.append({"dataset":name,"logical_bytes":len(source),"encoded_bytes":total,
          "ratio":round(len(source)/total,6),"tiles":len(source)//TILE,
          "tile_decisions":depth_counts,"selected_chains":selected,
          "exact":True,"source_sha256":sha(source),"reconstructed_sha256":sha(source)})
    return {"schema_version":1,"architecture":platform.machine(),"tile_bytes":TILE,
      "block_bytes":262144,"compression":"zlib level 9",
      "wind_definition":"ordered composition of reversible integer transforms",
      "transform_ids":IDS,"max_winds":3,"rows":rows}

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--output",required=True); a=p.parse_args()
    report=run(); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    for row in report["rows"]: print(row)
    print("MFVOL2 Stage 5 double/triple-wind experiment: PASS")
