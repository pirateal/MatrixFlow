"""Authenticated, bounded JSON transport for the unified AI fabric."""
from __future__ import annotations
import hashlib, hmac, json, time, uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
MAX_BODY=8*1024*1024
class ProtocolError(RuntimeError): pass
def canonical(value): return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
def signed_headers(body,key):
    ts=str(int(time.time())); nonce=uuid.uuid4().hex; digest=hashlib.sha256(body).hexdigest()
    msg=b"\n".join((ts.encode(),nonce.encode(),digest.encode()))
    sig=hmac.new(key.encode(),msg,hashlib.sha256).hexdigest()
    return {"Content-Type":"application/json","X-MF-Timestamp":ts,"X-MF-Nonce":nonce,"X-MF-Signature":sig}
class Authenticator:
    def __init__(self,key,skew_seconds=300):
        if len(key)<24: raise ValueError("MF_SHARED_KEY must contain at least 24 characters")
        self.key=key.encode(); self.skew=skew_seconds; self.seen={}
    def verify(self,headers,body):
        try: ts=int(headers.get("X-MF-Timestamp","")); nonce=headers.get("X-MF-Nonce",""); sig=headers.get("X-MF-Signature","")
        except (TypeError,ValueError): return False
        now=int(time.time())
        if abs(now-ts)>self.skew or not nonce or len(nonce)>80: return False
        for old,expiry in list(self.seen.items()):
            if expiry<now: self.seen.pop(old,None)
        if nonce in self.seen: return False
        digest=hashlib.sha256(body).hexdigest()
        msg=b"\n".join((str(ts).encode(),nonce.encode(),digest.encode()))
        expected=hmac.new(self.key,msg,hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected,sig): return False
        self.seen[nonce]=now+self.skew
        return True
def request_json(url,payload=None,key=None,timeout=30,method=None):
    body=b"" if payload is None else canonical(payload); headers=signed_headers(body,key) if key else {}
    req=Request(url,data=body if payload is not None else None,headers=headers,method=method or ("POST" if payload is not None else "GET"))
    try:
        with urlopen(req,timeout=timeout) as response:
            raw=response.read(MAX_BODY+1)
            if len(raw)>MAX_BODY: raise ProtocolError("response exceeds limit")
            return json.loads(raw.decode()) if raw else {}
    except HTTPError as exc: raise ProtocolError(f"HTTP {exc.code}: {exc.read(4096).decode('utf-8','replace')}") from exc
    except (URLError,TimeoutError,OSError,ValueError) as exc: raise ProtocolError(str(exc)) from exc
