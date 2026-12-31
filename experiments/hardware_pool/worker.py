#!/usr/bin/env python3
"""Small, default-deny MatrixFlow worker runtime for Linux x86-64 and ARM64."""
from __future__ import annotations
import argparse, ctypes, hashlib, ipaddress, json, os, platform, shutil, socket, time
import urllib.error, urllib.parse, urllib.request
from pathlib import Path
from typing import Any

def read(path: Path) -> str:
    try: return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError): return ""

def cache_bytes(value: str) -> int:
    value=value.lower().replace(" ","")
    try:
        unit=value[-1]
        return int(value[:-1]) * (1024 ** {"k":1,"m":2,"g":3}.get(unit,0)) if unit.isalpha() else int(value)
    except (ValueError, IndexError): return 0

def hardware_inventory() -> dict[str, Any]:
    """Read guest-visible CPU, cache, memory, storage and network metadata."""
    caches=[]
    for entry in sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index*")):
        level=read(entry/"level")
        caches.append({"level":int(level) if level.isdigit() else None,
          "type":read(entry/"type") or "unknown","size":read(entry/"size") or "unknown",
          "size_bytes":cache_bytes(read(entry/"size")),
          "shared_cpu_list":read(entry/"shared_cpu_list") or None,
          "coherency_line_size":read(entry/"coherency_line_size") or None})
    model="unknown"; flags=[]
    for line in read(Path("/proc/cpuinfo")).splitlines():
        key,sep,value=line.partition(":")
        if not sep: continue
        if key.strip().lower() in {"model name","hardware","processor"} and model=="unknown":
            model=value.strip()
        if key.strip().lower() in {"flags","features"}:
            flags=sorted(set(value.split()))
            if flags: break
    memory={}
    for line in read(Path("/proc/meminfo")).splitlines():
        key,sep,value=line.partition(":")
        if sep and key in {"MemTotal","MemAvailable","SwapTotal"}:
            try: memory[key.lower()+"_bytes"]=int(value.split()[0])*1024
            except (ValueError,IndexError): pass
    try:
        disk=shutil.disk_usage("/")
        storage={"root_total_bytes":disk.total,"root_free_bytes":disk.free}
    except OSError: storage={}
    interfaces=[]
    for interface in sorted(Path("/sys/class/net").glob("*")):
        if interface.name!="lo":
            interfaces.append({"name":interface.name,"state":read(interface/"operstate") or "unknown",
              "speed_mbps":read(interface/"speed") or None})
    return {"schema_version":1,"worker_id":os.environ.get("MATRIXFLOW_WORKER_ID") or socket.gethostname(),
      "hostname":socket.gethostname(),"observed_unix_time":time.time(),
      "os":{"system":platform.system(),"release":platform.release(),"platform":platform.platform()},
      "runtime":{"python":platform.python_version(),"implementation":platform.python_implementation()},
      "cpu":{"model":model,"architecture":platform.machine(),"logical_cpus":os.cpu_count(),
             "flags":flags,"cache":caches},
      "memory":memory,"storage":storage,"network_interfaces":interfaces,
      "accelerators":{"nvidia_smi_available":shutil.which("nvidia-smi") is not None},
      "limitations":["Guest-visible inventory may differ from bare-metal hardware.",
        "Cache inventory reads CPU 0 and is not a complete NUMA topology map.",
        "GPU tool presence is not proof of usable acceleration.",
        "Interface speed is not measured network throughput."]}

def _local_ollama_url() -> str | None:
    """Accept only loopback HTTP endpoints; AI task prompts must never become SSRF."""
    raw=os.environ.get("MATRIXFLOW_OLLAMA_URL","http://127.0.0.1:11434").strip()
    try:
        parsed=urllib.parse.urlsplit(raw)
        host=parsed.hostname or ""
        loopback=(host.lower()=="localhost" or ipaddress.ip_address(host).is_loopback)
        if parsed.scheme!="http" or not loopback or parsed.username or parsed.password:
            return None
        if parsed.path not in ("","/") or parsed.query or parsed.fragment:
            return None
        return f"http://{host}:{parsed.port or 11434}"
    except (ValueError,TypeError):
        return None


def _ollama_json(base_url: str, path: str, body: dict | None=None, timeout: float=3.0) -> dict:
    data=None if body is None else json.dumps(body,separators=(",",":")).encode()
    request=urllib.request.Request(base_url+path,data=data,
        headers={"Content-Type":"application/json"} if data is not None else {},
        method="POST" if data is not None else "GET")
    with urllib.request.urlopen(request,timeout=timeout) as response:
        if response.status!=200:
            raise RuntimeError(f"Ollama returned HTTP {response.status}")
        value=json.loads(response.read(2*1024*1024))
    if not isinstance(value,dict):
        raise ValueError("Ollama response must be a JSON object")
    return value


def validate_task(task: Any) -> dict[str, Any]:
    if not isinstance(task,dict): raise ValueError("task must be a JSON object")
    if task.get("protocol_version",1)!=1: raise ValueError("unsupported protocol_version")
    task_id=task.get("task_id")
    if not isinstance(task_id,str) or not task_id or len(task_id)>128: raise ValueError("invalid task_id")
    capability=task.get("capability")
    if capability not in {"system.inspect","fp4.vector_add","ai.chat"}:
        raise PermissionError("capability is not enabled on this worker")
    payload=task.get("payload",{})
    if not isinstance(payload,dict): raise ValueError("payload must be an object")
    if len(json.dumps(payload,separators=(",",":")).encode())>65536:
        raise ValueError("task payload exceeds 64 KiB")
    if capability=="ai.chat":
        if set(payload)-{"prompt","system","max_tokens"}:
            raise ValueError("ai.chat accepts only prompt, system and max_tokens")
        prompt=payload.get("prompt")
        system=payload.get("system","You are a concise MatrixFlow compute worker.")
        max_tokens=payload.get("max_tokens",96)
        if not isinstance(prompt,str) or not prompt.strip() or len(prompt.encode())>8192:
            raise ValueError("ai.chat prompt must contain 1..8192 UTF-8 bytes")
        if not isinstance(system,str) or len(system.encode())>2048:
            raise ValueError("ai.chat system message must be at most 2048 UTF-8 bytes")
        if type(max_tokens) is not int or not 1<=max_tokens<=128:
            raise ValueError("ai.chat max_tokens must be an integer in 1..128")
        payload={"prompt":prompt,"system":system,"max_tokens":max_tokens}
    return {"task_id":task_id,"capability":capability,"payload":payload}


class WorkerRuntime:
    """Default-deny worker with optional local-only Ollama inference capability."""
    def __init__(self,worker_id: str|None=None):
        self.worker_id=worker_id or os.environ.get("MATRIXFLOW_WORKER_ID") or socket.gethostname()
        if not self.worker_id or len(self.worker_id)>128: raise ValueError("worker_id must contain 1..128 characters")
        self.inventory=hardware_inventory()
        self.inventory["worker_id"]=self.worker_id
        self.capabilities=["system.inspect","fp4.vector_add"]
        self.fp4_library=None
        self.fp4_kernel=None
        self.fp4_kernel_load_error=None
        fp4_library_path=os.environ.get("MATRIXFLOW_FP4_LIBRARY","").strip()
        if fp4_library_path:
            try:
                self.fp4_library=ctypes.CDLL(fp4_library_path)
                self.fp4_kernel=self.fp4_library.matrixflow_fp4_add_mod16
                byte_pointer=ctypes.POINTER(ctypes.c_uint8)
                self.fp4_kernel.argtypes=[byte_pointer,byte_pointer,byte_pointer,ctypes.c_size_t]
                self.fp4_kernel.restype=ctypes.c_int
            except (OSError,AttributeError,TypeError) as exc:
                self.fp4_kernel=None
                self.fp4_library=None
                self.fp4_kernel_load_error=(type(exc).__name__+": "+str(exc))[:512]
        self.inventory["fp4_logic"]={
            "engine":"c-lut2-bitsliced64" if self.fp4_kernel else "python-reference",
            "compiled_kernel_available":self.fp4_kernel is not None,
            "library_path":fp4_library_path or None,
            "load_error":self.fp4_kernel_load_error,
            "lane_width":64 if self.fp4_kernel else None,
        }
        self.ollama_url=_local_ollama_url()
        self.ollama_model=os.environ.get("MATRIXFLOW_OLLAMA_MODEL","").strip()
        self.ollama_model_digest=None
        self.ollama_available=False
        if self.ollama_url and self.ollama_model:
            try:
                tags=_ollama_json(self.ollama_url,"/api/tags",timeout=2.0)
                models=tags.get("models",[])
                selected=next((item for item in models
                    if isinstance(item,dict) and str(item.get("name",""))==self.ollama_model),None)
                if selected:
                    self.ollama_model_digest=str(selected.get("digest") or "") or None
                    self.ollama_available=True
                    self.capabilities.append("ai.chat")
            except (OSError,ValueError,RuntimeError,urllib.error.URLError):
                pass
        self.inventory["ai_inference"]={
            "provider":"ollama" if self.ollama_url and self.ollama_model else None,
            "model":self.ollama_model or None,
            "model_digest":self.ollama_model_digest,
            "available":self.ollama_available,
            "endpoint":"loopback" if self.ollama_url else None,
            "capability":"ai.chat" if self.ollama_available else None,
            "limits":{"prompt_bytes":8192,"system_bytes":2048,"max_tokens":128},
        }
        self.status="ready"; self.registered_at=time.time()

    def heartbeat(self) -> dict[str,Any]:
        return {"worker_id":self.worker_id,"status":self.status,
          "capabilities":list(self.capabilities),"timestamp":time.time()}

    def _execute_fp4_vector_add(self,left: list[int],right: list[int]) -> tuple[list[int],str]:
        if self.fp4_kernel is None:
            return [(a+b)&15 for a,b in zip(left,right)],"python-reference"
        count=len(left)
        if count==0:
            return [],"c-lut2-bitsliced64"
        a_buf=(ctypes.c_uint8*count)(*left)
        b_buf=(ctypes.c_uint8*count)(*right)
        out_buf=(ctypes.c_uint8*count)()
        status=self.fp4_kernel(a_buf,b_buf,out_buf,count)
        if status!=0:
            raise RuntimeError("compiled MatrixFlow FP4 kernel returned status "+str(status))
        return list(out_buf),"c-lut2-bitsliced64"

    def _execute_ai_chat(self,payload: dict) -> dict:
        if not self.ollama_available or not self.ollama_url or not self.ollama_model:
            raise RuntimeError("local Ollama model is not available")
        body={
            "model":self.ollama_model,
            "messages":[
                {"role":"system","content":payload["system"]},
                {"role":"user","content":payload["prompt"]},
            ],
            "stream":False,
            "think":False,
            "keep_alive":"2m",
            "options":{"temperature":0,"num_predict":payload["max_tokens"]},
        }
        started_ns=time.perf_counter_ns()
        response=_ollama_json(self.ollama_url,"/api/chat",body,timeout=180.0)
        wall_ns=time.perf_counter_ns()-started_ns
        message=response.get("message",{})
        text=message.get("content") if isinstance(message,dict) else None
        if not isinstance(text,str) or not text.strip():
            raise RuntimeError("Ollama returned no assistant text")
        if len(text.encode())>32768:
            raise ValueError("Ollama response exceeded 32 KiB")
        eval_count=int(response.get("eval_count",0) or 0)
        eval_duration_ns=int(response.get("eval_duration",0) or 0)
        tokens_per_second=(eval_count/(eval_duration_ns/1e9)
                           if eval_count>0 and eval_duration_ns>0 else None)
        return {
            "provider":"ollama",
            "model":str(response.get("model",self.ollama_model)),
            "response":text,
            "response_sha256":hashlib.sha256(text.encode()).hexdigest(),
            "prompt_tokens":int(response.get("prompt_eval_count",0) or 0),
            "generated_tokens":eval_count,
            "eval_duration_ns":eval_duration_ns,
            "tokens_per_second":tokens_per_second,
            "wall_duration_ms":round(wall_ns/1e6,3),
        }

    def execute(self,raw_task: Any) -> dict[str,Any]:
        started=time.time()
        try:
            task=validate_task(raw_task)
            if task["capability"]=="system.inspect":
                output={"inventory":self.inventory}
            elif task["capability"]=="ai.chat":
                output=self._execute_ai_chat(task["payload"])
            else:
                left=task["payload"].get("a"); right=task["payload"].get("b")
                if not isinstance(left,list) or not isinstance(right,list):
                    raise ValueError("a and b must be arrays")
                if len(left)!=len(right) or len(left)>65536:
                    raise ValueError("FP4 vectors must have equal lengths up to 65536")
                if any(type(x) is not int or not 0<=x<=15 for x in left+right):
                    raise ValueError("FP4 cells must be integers in 0..15")
                values,engine=self._execute_fp4_vector_add(left,right)
                packed=bytes((values[i]<<4)|(values[i+1] if i+1<len(values) else 0)
                             for i in range(0,len(values),2))
                output={"cells":len(values),"values":values,"packed_hex":packed.hex(),
                  "sha256":hashlib.sha256(packed).hexdigest(),
                  "carry_count":sum(a+b>15 for a,b in zip(left,right)),
                  "engine":engine}
            return {"task_id":task["task_id"],"worker_id":self.worker_id,"status":"success",
                    "output":output,"started_at":started,"finished_at":time.time()}
        except Exception as exc:
            task_id=raw_task.get("task_id","invalid-task") if isinstance(raw_task,dict) else "invalid-task"
            return {"task_id":task_id,"worker_id":self.worker_id,"status":"failed",
              "error":(type(exc).__name__+": "+str(exc))[:2048],
              "started_at":started,"finished_at":time.time()}

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id"); parser.add_argument("--inventory-only",action="store_true")
    args=parser.parse_args(); worker=WorkerRuntime(args.worker_id)
    if args.inventory_only: print(json.dumps(worker.inventory,indent=2,sort_keys=True))
    else: print(json.dumps({"worker":worker.heartbeat(),"inventory":worker.inventory},indent=2,sort_keys=True))
    return 0
if __name__=="__main__": raise SystemExit(main())
