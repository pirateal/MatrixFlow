#!/usr/bin/env python3
"""Bounded control-plane protocol for MatrixFlow real-time A/V sessions.

Only SDP/ICE signalling and small session events belong here. Media travels via
WebRTC DTLS-SRTP (direct where possible, TURN relay otherwise), never this queue.
"""
from __future__ import annotations
import hashlib,hmac,json,secrets,time
from dataclasses import dataclass,field
MAX_SIGNAL_BYTES=16*1024
MAX_QUEUE=128
ALLOWED_EVENTS={"offer","answer","ice","hangup","mute","avatar_state"}
@dataclass
class Session:
    session_id:str
    owner:str
    peer:str
    expires_at:float
    events:dict[str,list]=field(default_factory=lambda:{"owner":[],"peer":[]})
    closed:bool=False
class RealtimeSessions:
    """In-memory short-lived session authority; media and session history are not stored."""
    def __init__(self,secret:bytes,ttl_seconds:int=900):
        if not isinstance(secret,bytes) or len(secret)<32: raise ValueError("session secret must contain at least 32 bytes")
        if type(ttl_seconds) is not int or not 30<=ttl_seconds<=3600: raise ValueError("session TTL must be in [30, 3600]")
        self._secret=secret; self.ttl_seconds=ttl_seconds; self._sessions={}
    def create(self,owner:str,peer:str):
        if not owner or not peer or owner==peer or len(owner)>96 or len(peer)>96:
            raise ValueError("invalid session participants")
        sid=secrets.token_urlsafe(18); expires=time.time()+self.ttl_seconds
        self._sessions[sid]=Session(sid,owner,peer,expires)
        def ticket(actor,other):
            return hmac.new(self._secret,f"{sid}:{actor}:{other}:{int(expires)}".encode(),hashlib.sha256).hexdigest()
        return {"session_id":sid,"expires_at":expires,"owner_ticket":ticket(owner,peer),"peer_ticket":ticket(peer,owner)}
    def _authorize(self,sid,actor,ticket):
        s=self._sessions.get(sid)
        if s is None or s.closed or s.expires_at<=time.time(): raise PermissionError("session is unavailable or expired")
        if actor==s.owner: other=s.peer
        elif actor==s.peer: other=s.owner
        else: raise PermissionError("actor is not a session participant")
        expected=hmac.new(self._secret,f"{sid}:{actor}:{other}:{int(s.expires_at)}".encode(),hashlib.sha256).hexdigest()
        if not isinstance(ticket,str) or not hmac.compare_digest(expected,ticket): raise PermissionError("invalid session ticket")
        return s,"owner" if actor==s.owner else "peer"
    def send(self,sid,actor,ticket,event):
        s,side=self._authorize(sid,actor,ticket)
        if not isinstance(event,dict) or event.get("type") not in ALLOWED_EVENTS: raise ValueError("unsupported signalling event")
        if len(json.dumps(event,separators=(",",":")).encode())>MAX_SIGNAL_BYTES: raise ValueError("signalling event exceeds 16 KiB")
        if event["type"] in ("offer","answer"):
            if not isinstance(event.get("sdp"),str) or not event["sdp"] or len(event["sdp"])>12000: raise ValueError("invalid SDP")
        if event["type"]=="ice":
            c=event.get("candidate")
            if not isinstance(c,dict) or len(json.dumps(c))>4000: raise ValueError("invalid ICE candidate")
        target="peer" if side=="owner" else "owner"; q=s.events[target]
        if len(q)>=MAX_QUEUE: raise BufferError("signalling queue is full")
        q.append({"from":actor,"event":event,"created":time.time()})
        return {"queued":True,"recipient":s.peer if target=="peer" else s.owner}
    def receive(self,sid,actor,ticket,limit=32):
        s,side=self._authorize(sid,actor,ticket)
        if type(limit) is not int or not 1<=limit<=64: raise ValueError("receive limit must be in [1, 64]")
        q=s.events[side]; items=q[:limit]; del q[:limit]; return items
    def close(self,sid,actor,ticket):
        s,_=self._authorize(sid,actor,ticket); s.closed=True
        s.events["owner"].clear(); s.events["peer"].clear(); return {"closed":True}
