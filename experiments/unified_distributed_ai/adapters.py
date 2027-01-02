"""Adapters to existing inference engines; MatrixFlow owns placement, not model semantics."""
from urllib.parse import urlsplit
from .protocol import request_json
class BackendError(RuntimeError): pass
def _check(endpoint):
    u=urlsplit(endpoint)
    if u.scheme not in ("http","https") or not u.hostname or u.username or u.password: raise ValueError("backend endpoint must be absolute HTTP(S) without credentials")
    return endpoint.rstrip("/")
def ollama_chat(endpoint,model,messages,timeout=180,options=None):
    try: return request_json(_check(endpoint)+"/api/chat",{"model":model,"messages":messages,"stream":False,"options":options or {}},timeout=timeout)
    except Exception as exc: raise BackendError(str(exc)) from exc
def openai_chat(endpoint,model,messages,timeout=180):
    try: return request_json(_check(endpoint)+"/v1/chat/completions",{"model":model,"messages":messages,"stream":False},timeout=timeout)
    except Exception as exc: raise BackendError(str(exc)) from exc
def llama_cpp_rpc_profile(rpc_servers,model_path,threads=4,host="0.0.0.0",port=8080):
    if not rpc_servers or any(not isinstance(x,str) or ":" not in x for x in rpc_servers): raise ValueError("RPC servers must be host:port")
    if not 1<=threads<=256: raise ValueError("threads must be 1..256")
    return {"server_command":["llama-server","-m",model_path,"--host",host,"--port",str(port),"--threads",str(threads),"--rpc","--rpc-server",",".join(rpc_servers)],
            "rpc_servers":list(rpc_servers),"note":"Validate flags against the pinned llama.cpp build; keep experimental RPC on a trusted private network."}
