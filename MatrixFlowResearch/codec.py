from __future__ import annotations
import numpy as np
BASES = "ACGT"
def pack_nibbles(values):
    values=np.asarray(values,dtype=np.uint8).reshape(-1)
    if np.any(values>15): raise ValueError("FP4 values must be in [0, 15]")
    if values.size%2: values=np.concatenate((values,np.zeros(1,dtype=np.uint8)))
    return ((values[0::2]<<4)|values[1::2]).tobytes()
def unpack_nibbles(payload,count):
    raw=np.frombuffer(payload,dtype=np.uint8); values=np.empty(raw.size*2,dtype=np.uint8)
    values[0::2],values[1::2]=raw>>4,raw&15
    if count<0 or count>values.size: raise ValueError("invalid nibble count")
    return values[:count].copy()
def bytes_to_dna(payload):
    return "".join(BASES[(v>>s)&3] for v in payload for s in (6,4,2,0))
def dna_to_bytes(sequence):
    if len(sequence)%4: raise ValueError("DNA sequence length must be divisible by four")
    lookup={b:i for i,b in enumerate(BASES)}; out=bytearray()
    for off in range(0,len(sequence),4):
        value=0
        for base in sequence[off:off+4]:
            if base not in lookup: raise ValueError(f"invalid DNA symbol: {base!r}")
            value=(value<<2)|lookup[base]
        out.append(value)
    return bytes(out)
def xor_parity_encode(payload,data_shards=3):
    if data_shards<2: raise ValueError("data_shards must be at least two")
    size=(len(payload)+data_shards-1)//data_shards
    padded=payload.ljust(size*data_shards,bytes([0]))
    shards=[padded[i*size:(i+1)*size] for i in range(data_shards)]
    parity=bytearray(size)
    for shard in shards:
        for i,v in enumerate(shard): parity[i]^=v
    return shards+[bytes(parity)],len(payload)
def xor_parity_recover(shards,original_length):
    if len(shards)<3 or sum(s is None for s in shards)>1: raise ValueError("supports at most one erased shard")
    sizes={len(s) for s in shards if s is not None}
    if len(sizes)!=1: raise ValueError("shard sizes do not match")
    missing=next((i for i,s in enumerate(shards) if s is None),None); restored=list(shards)
    if missing is not None:
        recovered=bytearray(next(iter(sizes)))
        for shard in restored:
            if shard is not None:
                for i,v in enumerate(shard): recovered[i]^=v
        restored[missing]=bytes(recovered)
    return b"".join(s for s in restored[:-1] if s is not None)[:original_length]
