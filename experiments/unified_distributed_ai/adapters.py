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
def llama_cpp_rpc_profile(rpc_servers,model_path,threads=4,context=512,tokens=48,overlay_host="<worker-overlay-ip>",rpc_port=50052):
    """Return the llama.cpp RPC worker and client commands used by MatrixFlow's existing CPU overlay."""
    if not rpc_servers or any(not isinstance(x,str) or ":" not in x for x in rpc_servers): raise ValueError("RPC servers must be host:port")
    if not 1<=threads<=256 or not 128<=context<=8192 or not 8<=tokens<=256: raise ValueError("threads/context/tokens outside supported bounds")
    worker_command=["ggml-rpc-server","-H",overlay_host,"-p",str(rpc_port)]
    client_command=["llama-cli","-m",model_path,"-ngl","99","--rpc",",".join(rpc_servers),
                    "-t",str(threads),"-c",str(context),"-n",str(tokens)]
    return {"worker_command_template":worker_command,"client_command":client_command,
            "rpc_servers":list(rpc_servers),
            "note":"Start ggml-rpc-server on each remote worker over the authenticated private overlay, then run llama-cli with the comma-separated --rpc endpoints. Match these flags to the pinned llama.cpp build."}
