#!/usr/bin/env python3
"""MFVOL2 Stage 3B: canonical serialized adaptive-tile record prototype.

This module defines a bounded, self-describing payload. It is not enabled as a
new controller record kind yet; the outer MFVOL2 record framing remains owned
by mfvol2_controller.py.
"""
from __future__ import annotations
import hashlib, struct
from mfvol2_computational_codec import BLOCK_BYTES, decode_candidate, encode_candidate

MAGIC=b"MFT3"
VERSION=1
TILE_BYTES=4096
MAX_TILES=BLOCK_BYTES//TILE_BYTES
HEADER=struct.Struct("<4sBHI")
ENTRY=struct.Struct("<IBII32s")
RAW=0
COMPUTED=1

def _sha(data: bytes)->bytes:
    return hashlib.sha256(data).digest()

def encode_tiled_record(source: bytes)->bytes:
    if not isinstance(source,bytes) or not 0<len(source)<=BLOCK_BYTES or len(source)%TILE_BYTES:
        raise ValueError("source must contain whole 4 KiB tiles up to 256 KiB")
    count=len(source)//TILE_BYTES
    entries=[]
    payloads=[]
    for index in range(count):
        tile=source[index*TILE_BYTES:(index+1)*TILE_BYTES]
        candidate=encode_candidate(tile,tile[:256])
        if len(candidate["payload"])<len(tile):
            kind,payload=COMPUTED,candidate["payload"]
        else:
            kind,payload=RAW,tile
        entries.append(ENTRY.pack(index,kind,len(tile),len(payload),_sha(tile)))
        payloads.append(payload)
    directory=b"".join(entries)
    header=HEADER.pack(MAGIC,VERSION,count,len(source))
    body=directory+b"".join(payloads)
    return header+body+_sha(header+body)

def decode_tiled_record(record: bytes)->bytes:
    if not isinstance(record,bytes) or len(record)<HEADER.size+32:
        raise ValueError("truncated tiled record")
    magic,version,count,logical_total=HEADER.unpack_from(record)
    if magic!=MAGIC or version!=VERSION:
        raise ValueError("unsupported tiled record header")
    if not 1<=count<=MAX_TILES or logical_total!=count*TILE_BYTES:
        raise ValueError("invalid tile count or logical length")
    directory_end=HEADER.size+count*ENTRY.size
    if directory_end+32>len(record):
        raise ValueError("truncated tile directory")
    expected_digest=record[-32:]
    if _sha(record[:-32])!=expected_digest:
        raise ValueError("tiled record checksum mismatch")
    payload_offset=directory_end
    output=bytearray()
    for expected_index in range(count):
        start=HEADER.size+expected_index*ENTRY.size
        index,kind,logical_len,payload_len,digest=ENTRY.unpack_from(record,start)
        if index!=expected_index or logical_len!=TILE_BYTES:
            raise ValueError("noncanonical tile ordering or length")
        end=payload_offset+payload_len
        if end>len(record)-32:
            raise ValueError("truncated tile payload")
        payload=record[payload_offset:end]
        payload_offset=end
        if kind==RAW:
            if payload_len!=logical_len:
                raise ValueError("raw tile payload length mismatch")
            tile=payload
        elif kind==COMPUTED:
            tile=decode_candidate(payload,logical_len)
        else:
            raise ValueError("unknown tile representation")
        if len(tile)!=logical_len or _sha(tile)!=digest:
            raise ValueError("tile reconstruction digest mismatch")
        output.extend(tile)
    if payload_offset!=len(record)-32 or len(output)!=logical_total:
        raise ValueError("trailing bytes or logical length mismatch")
    return bytes(output)
