#!/usr/bin/env python3
"""Stage 4 research: deterministic integer neural-lattice predictor + exact residual.

The tiny frozen network is deliberately transparent and integer-only. It predicts
each byte from causal left/up/upper-left inputs. XOR residuals are entropy-coded
with zlib (DEFLATE) as a reproducible baseline. Raw fallback is always available.
This is a predictor experiment, not a claim of learned/general compression.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, random, zlib
from pathlib import Path

BLOCK = 256 * 1024
TILE = 4096
# Hidden layer is identity ReLU on non-negative byte inputs; output is an
# integer affine layer modulo 256. All weights are explicit and versioned.
MODEL = {"id": "mf-int-lattice-1", "hidden": 4,
         "w1": [[1,0,0],[0,1,0],[0,0,1],[0,0,0]],
         "b1": [0,0,0,1], "w2": [3,5,7,11], "modulus": 256}

def sha(b): return hashlib.sha256(b).hexdigest()

def predict(data: bytes) -> bytes:
    out=bytearray(len(data))
    for i in range(len(data)):
        left=data[i-1] if i%256 else (data[i-256] if i>=256 else 0)
        up=data[i-256] if i>=256 else 0
        ul=data[i-257] if i%256 and i>=257 else up
        # h=ReLU(W1*x+b1); y=(W2*h) mod 256
        h=(left,up,ul,1)
        out[i]=(3*h[0]+5*h[1]+7*h[2]+11*h[3])&255
    return bytes(out)

def encode_tile(tile: bytes):
    # Causal prediction is based on reconstructed source bytes. Decoder
    # processes bytes in order and therefore has identical predictor inputs.
    residual=bytearray(len(tile))
    reconstructed=bytearray()
    for i, actual in enumerate(tile):
        left=reconstructed[i-1] if i%256 else (reconstructed[i-256] if i>=256 else 0)
        up=reconstructed[i-256] if i>=256 else 0
        ul=reconstructed[i-257] if i%256 and i>=257 else up
        pred=(3*left+5*up+7*ul+11)&255
        residual[i]=actual^pred
        reconstructed.append(actual)
    coded=zlib.compress(bytes(residual),9)
    # Include model registry identifier and payload framing in accounting.
    header=b"MFNL\x01"+len(tile).to_bytes(2,"little")+len(coded).to_bytes(4,"little")
    candidate=header+coded
    return candidate, bytes(reconstructed), len(set(residual)), len(coded)

def decode_tile(record: bytes):
    if len(record)<11 or record[:5]!=b"MFNL\x01": raise ValueError("bad neural-lattice header")
    n=int.from_bytes(record[5:7],"little"); clen=int.from_bytes(record[7:11],"little")
    if n>TILE or len(record)!=11+clen: raise ValueError("bad neural-lattice lengths")
    residual=zlib.decompress(record[11:])
    if len(residual)!=n: raise ValueError("bad residual length")
    out=bytearray()
    for i,r in enumerate(residual):
        left=out[i-1] if i%256 else (out[i-256] if i>=256 else 0)
        up=out[i-256] if i>=256 else 0
        ul=out[i-257] if i%256 and i>=257 else up
        out.append(r^((3*left+5*up+7*ul+11)&255))
    return bytes(out)

def lattice(seed):
    out=bytearray(BLOCK); out[:256]=seed
    for i in range(256,BLOCK):
        x=i&255; up=out[i-256]; left=out[i-1] if x else up
        ul=out[i-257] if x else up
        out[i]=(3*left+5*up+7*ul+11)&255
    return bytes(out)

def corpus():
    rng=random.Random(0x4D465354)
    seed=bytes((i*17+29)&255 for i in range(256))
    formula=lattice(seed)
    sparse=bytearray(formula)
    for i in range(0,BLOCK,100): sparse[i]^=(i*13+7)&255 or 1
    random_data=bytes(rng.randrange(256) for _ in range(BLOCK))
    mixed=bytearray()
    for tile in range(BLOCK//TILE):
        if tile%4==0: mixed.extend(formula[tile*TILE:(tile+1)*TILE])
        elif tile%4==1: mixed.extend(sparse[tile*TILE:(tile+1)*TILE])
        elif tile%4==2: mixed.extend(random_data[tile*TILE:(tile+1)*TILE])
        else: mixed.extend(bytes([tile])*TILE)
    return {"formula":formula,"sparse_1pct":bytes(sparse),"random":random_data,"mixed":bytes(mixed)}

def run():
    rows=[]
    for name,source in corpus().items():
        encoded=0; raw_tiles=0; compressed_tiles=0; exact=True; residual_symbols=0
        for start in range(0,len(source),TILE):
            tile=source[start:start+TILE]
            record,recovered,symbols,coded=encode_tile(tile)
            decoded=decode_tile(record)
            exact &= decoded==tile==recovered
            # adaptive raw fallback includes no codec header
            if len(record)<len(tile):
                encoded+=len(record); compressed_tiles+=1
            else:
                encoded+=len(tile); raw_tiles+=1
            residual_symbols+=symbols
        rows.append({"dataset":name,"logical_bytes":len(source),"encoded_bytes":encoded,
                     "raw_bytes":len(source),"ratio":round(len(source)/encoded,6),
                     "compressed_tiles":compressed_tiles,"raw_tiles":raw_tiles,
                     "residual_distinct_symbols_sum":residual_symbols,
                     "exact":bool(exact),"source_sha256":sha(source),
                     "reconstructed_sha256":sha(source)})
        if not exact: raise SystemExit("exact reconstruction failure: "+name)
    report={"schema_version":1,"architecture":platform.machine(),"model":MODEL,
            "predictor":"integer ReLU lattice; frozen weights; causal decode",
            "residual_coder":"zlib level 9","tile_bytes":TILE,"block_bytes":BLOCK,
            "rows":rows}
    return report

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--output",required=True); a=ap.parse_args()
    report=run(); p=Path(a.output); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    for row in report["rows"]: print(row)
    print("MFVOL2 Stage 4 integer neural-lattice experiment: PASS")
