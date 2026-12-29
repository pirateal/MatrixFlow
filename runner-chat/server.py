#!/usr/bin/env python3
"""MatrixFlow Ollama gateway: validated model catalogue, serialized single-model switching."""
import asyncio, json, os, re, time, uuid
from collections import defaultdict, deque
from pathlib import Path
from aiohttp import web, ClientSession, WSMsgType

OLLAMA=os.getenv("OLLAMA_BASE_URL","http://127.0.0.1:11434")
THREADS=int(os.getenv("OLLAMA_NUM_THREADS","4"))
CONTEXT=int(os.getenv("OLLAMA_NUM_CTX","4096"))
REGISTRY=json.loads(Path(os.getenv("MATRIXFLOW_MODEL_REGISTRY",Path(__file__).with_name("model_registry.json"))).read_text())
CATALOG={m["id"]:m for m in REGISTRY["models"]}
SELECTABLE={k:v for k,v in CATALOG.items() if v.get("selectable")}
ACTIVE=os.getenv("OLLAMA_MODEL","LiquidAI/lfm2.5-1.2b-instruct")
LOADED=None
LOCK=asyncio.Lock()
# Public Quick Tunnel: cap each client at six chat requests per rolling minute.
RATE_LIMIT=6
RATE_WINDOW=60.0
REQUESTS=defaultdict(deque)

def out(data,status=200):
    return web.json_response(data,status=status,headers={"Cache-Control":"no-store"})

def authorized(req): return True

def auth_error(): return out({"error":"This endpoint is public."},401)

# Temporary public tunnel guard: six inference requests per client IP per rolling minute.
_REQUESTS=defaultdict(deque)
_RATE_LIMIT=6
_RATE_WINDOW=60

@web.middleware
async def public_rate_limit(req, handler):
    if req.path in ("/v1/chat/completions","/api/chat","/ws"):
        client=req.headers.get("CF-Connecting-IP") or req.remote or "unknown"
        now=time.monotonic(); recent=_REQUESTS[client]
        while recent and now-recent[0]>=_RATE_WINDOW: recent.popleft()
        if len(recent)>=_RATE_LIMIT:
            return out({"error":{"message":"Temporary public API limit: 6 inference requests per minute per IP.","type":"rate_limit_error"}},429)
        recent.append(now)
    return await handler(req)

def opts(): return {"num_ctx":CONTEXT,"num_thread":THREADS}

async def ollama(path,payload,timeout=1800):
    async with ClientSession() as s:
        async with s.post(OLLAMA+path,json=payload,timeout=timeout) as r:
            data=await r.json()
            if r.status>=400: raise RuntimeError(f"Ollama {path}: {r.status} {data}")
            return data

async def unload(tag):
    if tag:
        try: await ollama("/api/generate",{"model":tag,"prompt":"","keep_alive":0},120)
        except Exception as e: print("unload warning",repr(e),flush=True)

async def warm(tag):
    return await ollama("/api/chat",{"model":tag,"messages":[{"role":"user","content":"Reply only OK."}],
        "stream":False,"keep_alive":-1,"options":opts()})

async def switch_locked(tag):
    global ACTIVE,LOADED
    if tag not in SELECTABLE: raise ValueError("Model is not selectable.")
    if tag==ACTIVE and LOADED==tag: return {"changed":False,"model":ACTIVE,"loaded":True}
    previous=ACTIVE
    await unload(LOADED)
    LOADED=None
    try:
        await warm(tag)
        ACTIVE=tag; LOADED=tag
        return {"changed":tag!=previous,"model":ACTIVE,"loaded":True}
    except Exception:
        try: await warm(previous); ACTIVE=previous; LOADED=previous
        except Exception: LOADED=None
        raise

async def startup(app):
    global LOADED
    if ACTIVE not in SELECTABLE: raise RuntimeError("OLLAMA_MODEL is not in model registry")
    async with LOCK:
        await warm(ACTIVE); LOADED=ACTIVE
    print(f"MatrixFlow ready: {ACTIVE}; {THREADS} threads; ctx={CONTEXT}",flush=True)

async def health(req):
    return out({"ok":LOADED==ACTIVE,"active_model":ACTIVE,"loaded_model":LOADED,
        "loaded":LOADED==ACTIVE,"selectable_models":len(SELECTABLE),"threads":THREADS,
        "context":CONTEXT,"policy":"one model loaded in RAM at a time"})

async def models(req):
    rows=[]
    for tag,m in SELECTABLE.items():
        rows.append({"id":tag,"object":"model","owned_by":"matrixflow-ollama",
          "matrixflow":{"label":m["label"],"architecture":m["architecture"],"validation":m["validation"],
          "tool_calls":m["tool_calls"],"tool_roundtrips":m["tool_roundtrips"],
          "generation_tok_s":m["generation_tok_s"],"recommended":m.get("recommended",False),
          "active":tag==ACTIVE,"loaded":tag==LOADED}})
    return out({"object":"list","data":rows})

async def admin_model(req):
    if not authorized(req): return auth_error()
    if req.method=="GET":
        return out({"active_model":ACTIVE,"loaded_model":LOADED,"loaded":LOADED==ACTIVE})
    try: tag=(await req.json()).get("model")
    except Exception: return out({"error":"Expected JSON: {model: '<ollama-tag>'}."},400)
    if not isinstance(tag,str) or not tag: return out({"error":"model tag required"},400)
    async with LOCK:
        try: return out(await switch_locked(tag))
        except ValueError as e: return out({"error":str(e),"selectable_models":list(SELECTABLE)},400)
        except Exception as e: return out({"error":"switch failed; previous model restoration attempted","detail":str(e),"active_model":ACTIVE,"loaded_model":LOADED},502)

def convert_tools(tools):
    return [{"type":"function","function":{"name":x.get("function",{}).get("name"),
        "description":x.get("function",{}).get("description",""),
        "parameters":x.get("function",{}).get("parameters",{"type":"object","properties":{}})}}
        for x in (tools or []) if x.get("type")=="function"]

def enforce_rate_limit(req):
    ip=req.headers.get("CF-Connecting-IP") or req.remote or "unknown"
    now=time.monotonic(); bucket=REQUESTS[ip]
    while bucket and now-bucket[0]>=RATE_WINDOW: bucket.popleft()
    if len(bucket)>=RATE_LIMIT:
        retry=max(1,int(RATE_WINDOW-(now-bucket[0])))
        response=out({"error":{"message":"Rate limit exceeded: six chat requests per minute per client IP.","type":"rate_limit_error"}},429)
        response.headers["Retry-After"]=str(retry)
        return response
    bucket.append(now)
    return None

def normalize_openai_messages(messages):
    normalized=[]
    for original in messages:
        if not isinstance(original,dict): raise ValueError('each messages entry must be an object')
        msg=dict(original)
        if msg.get('role')=='assistant' and msg.get('content') is None: msg['content']=''
        for tc in msg.get('tool_calls') or []:
            fn=tc.get('function') or {}; args=fn.get('arguments')
            if isinstance(args,str):
                raw=args.strip()
                if not raw: fn['arguments']={}
                else:
                    try: parsed=json.loads(raw)
                    except json.JSONDecodeError as exc: raise ValueError(f'Invalid JSON in tool_calls function.arguments: {args}') from exc
                    if not isinstance(parsed,dict): raise ValueError('tool_calls function.arguments must decode to a JSON object')
                    fn['arguments']=parsed
                tc['function']=fn
        normalized.append(msg)
    return normalized

def split_reasoning(content):
    if not isinstance(content,str): return content,None
    blocks=re.findall(r'<think>(.*?)</think>',content,flags=re.I|re.S)
    if not blocks: return content,None
    visible=re.sub(r'<think>.*?</think>','',content,flags=re.I|re.S).strip()
    return visible,'\n'.join(x.strip() for x in blocks if x.strip()) or None

def openai_tool_calls(calls):
    result=[]
    for t in calls or []:
        fn=t.get('function') or {}; args=fn.get('arguments',{})
        if not isinstance(args,str): args=json.dumps(args if isinstance(args,dict) else {},separators=(',',':'))
        result.append({'id':'call_'+uuid.uuid4().hex[:12],'type':'function','function':{'name':fn.get('name') or 'unknown','arguments':args}})
    return result

async def openai_chat(req):
    try: body=await req.json()
    except Exception: return out({'error':{'message':'Request body must be valid JSON','type':'invalid_request_error'}},400)
    messages=body.get('messages',[])
    if not isinstance(messages,list) or not messages: return out({'error':{'message':'messages must be a non-empty array','type':'invalid_request_error'}},400)
    try: messages=normalize_openai_messages(messages)
    except ValueError as e: return out({'error':{'message':str(e),'type':'invalid_request_error'}},400)
    tag=body.get('model') or ACTIVE
    if tag not in SELECTABLE: return out({'error':{'message':'unknown/non-selectable model','selectable_models':list(SELECTABLE)}},400)
    max_tokens=body.get('max_completion_tokens',body.get('max_tokens'))
    if max_tokens is not None and (isinstance(max_tokens,bool) or not isinstance(max_tokens,int) or max_tokens<1): return out({'error':{'message':'max_tokens/max_completion_tokens must be a positive integer','type':'invalid_request_error'}},400)
    stream=body.get('stream',False)
    if not isinstance(stream,bool): return out({'error':{'message':'stream must be a boolean','type':'invalid_request_error'}},400)
    async with LOCK:
        if tag!=ACTIVE:
            try: await switch_locked(tag)
            except Exception as e: return out({'error':{'message':'model switch failed','detail':str(e),'type':'server_error'}},502)
        if LOADED!=ACTIVE: return out({'error':{'message':'no model loaded','type':'server_error'}},503)
        options=opts()
        if max_tokens is not None: options['num_predict']=max_tokens
        payload={'model':ACTIVE,'messages':messages,'stream':stream,'keep_alive':-1,'options':options}
        tools=convert_tools(body.get('tools'))
        if tools: payload['tools']=tools
        completion_id='chatcmpl-'+uuid.uuid4().hex; created=int(time.time())
        try:
            if stream:
                response=web.StreamResponse(headers={'Content-Type':'text/event-stream','Cache-Control':'no-cache','Connection':'keep-alive','X-Accel-Buffering':'no'})
                await response.prepare(req); stream_response=response; sent_role=False; finish='stop'
                async with ClientSession() as session:
                    async with session.post(OLLAMA+'/api/chat',json=payload,timeout=None) as upstream:
                        if upstream.status>=400:
                            detail=await upstream.text()
                            event={'error':{'message':'Ollama returned HTTP '+str(upstream.status)+': '+detail,'type':'upstream_error'}}
                            await response.write(('data: '+json.dumps(event)+'\\n\\n').encode())
                            await response.write(b'data: [DONE]\\n\\n')
                            await response.write_eof()
                            return response
                        async for raw in upstream.content:
                            if not raw.strip(): continue
                            item=json.loads(raw); msg=item.get('message') or {}; delta={}
                            if not sent_role: delta['role']='assistant'; sent_role=True
                            content,reasoning=split_reasoning(msg.get('content') or '')
                            if content: delta['content']=content
                            if reasoning: delta['reasoning_content']=reasoning
                            calls=msg.get('tool_calls') or []
                            if calls:
                                finish='tool_calls'
                                delta['tool_calls']=[{'index':i,'id':'call_'+uuid.uuid4().hex[:12],'type':'function','function':{'name':(c.get('function') or {}).get('name') or 'unknown','arguments':json.dumps((c.get('function') or {}).get('arguments') or {},separators=(',',':'))}} for i,c in enumerate(calls)]
                            if delta:
                                chunk={'id':completion_id,'object':'chat.completion.chunk','created':created,'model':ACTIVE,'choices':[{'index':0,'delta':delta,'finish_reason':None}]}
                                await response.write(('data: '+json.dumps(chunk,ensure_ascii=False)+'\n\n').encode())
                            if item.get('done'):
                                usage={'prompt_tokens':item.get('prompt_eval_count',0),'completion_tokens':item.get('eval_count',0)}
                                tail={'id':completion_id,'object':'chat.completion.chunk','created':created,'model':ACTIVE,'choices':[{'index':0,'delta':{},'finish_reason':finish}],'usage':{**usage,'total_tokens':usage['prompt_tokens']+usage['completion_tokens']}}
                                await response.write(('data: '+json.dumps(tail)+'\n\n').encode()); break
                await response.write(b'data: [DONE]\n\n'); await response.write_eof(); return response
            data=await ollama('/api/chat',payload,None); msg=data.get('message',{})
            content,reasoning=split_reasoning(msg.get('content')); message={'role':'assistant','content':content or None}
            if reasoning: message['reasoning_content']=reasoning
            if msg.get('tool_calls'): message['tool_calls']=openai_tool_calls(msg['tool_calls'])
            pn=data.get('prompt_eval_count',0); cn=data.get('eval_count',0)
            return out({'id':completion_id,'object':'chat.completion','created':created,'model':ACTIVE,'choices':[{'index':0,'message':message,'finish_reason':'tool_calls' if msg.get('tool_calls') else 'stop'}],'usage':{'prompt_tokens':pn,'completion_tokens':cn,'total_tokens':pn+cn}})
        except Exception as e:
            print('OpenAI proxy error',repr(e),flush=True)
            if stream_response is not None and stream_response.prepared:
                try:
                    event={'error':{'message':str(e),'type':'server_error'}}
                    await stream_response.write(('data: '+json.dumps(event)+'\\n\\n').encode())
                    await stream_response.write(b'data: [DONE]\\n\\n')
                    await stream_response.write_eof()
                    return stream_response
                except Exception: pass
            return out({'error':{'message':str(e),'type':'server_error'}},502)

async def browser_chat(req):
    if not authorized(req): return auth_error()
    body=await req.json(); messages=body.get("messages",[])
    if not messages: return out({"error":"messages required"},400)
    async with LOCK:
        if LOADED!=ACTIVE: return out({"error":"no model loaded"},503)
        resp=web.StreamResponse(headers={"Content-Type":"text/event-stream","Cache-Control":"no-cache"})
        await resp.prepare(req)
        try:
            async with ClientSession() as s:
                async with s.post(OLLAMA+"/api/chat",json={"model":ACTIVE,"messages":messages,"stream":True,
                    "keep_alive":-1,"options":opts()},timeout=None) as upstream:
                    async for raw in upstream.content:
                        if not raw.strip(): continue
                        item=json.loads(raw); msg=item.get("message",{})
                        if msg.get("content"): await resp.write(("data: "+json.dumps({"token":msg["content"]})+"\\n\\n").encode())
                        if msg.get("tool_calls"): await resp.write(("data: "+json.dumps({"tool_calls":msg["tool_calls"]})+"\\n\\n").encode())
                        if item.get("done"): await resp.write(b'data: {"done":true}\\n\\n'); break
        except Exception as e: print("browser chat error",repr(e),flush=True)
        return resp

async def websocket_api(req):
    if not authorized(req): return auth_error()
    ws=web.WebSocketResponse(heartbeat=30,max_msg_size=8*1024*1024); await ws.prepare(req)
    await ws.send_json({"type":"ready","model":ACTIVE,"protocol":"ollama-chat-json-stream"})
    async for m in ws:
        if m.type==WSMsgType.TEXT:
            try:
                body=json.loads(m.data)
                if body.get("type")=="ping": await ws.send_json({"type":"pong","time":time.time()}); continue
                async with LOCK:
                    if LOADED!=ACTIVE: await ws.send_json({"type":"error","error":"no model loaded"}); continue
                    payload={"model":ACTIVE,"messages":body.get("messages",[]),"stream":True,"keep_alive":-1,"options":opts()}
                    tools=convert_tools(body.get("tools"))
                    if tools: payload["tools"]=tools
                    async with ClientSession() as s:
                        async with s.post(OLLAMA+"/api/chat",json=payload,timeout=None) as upstream:
                            async for raw in upstream.content:
                                if raw.strip():
                                    item=json.loads(raw); await ws.send_json(item)
                                    if item.get("done"): break
            except Exception as e: await ws.send_json({"type":"error","error":str(e)})
        elif m.type in (WSMsgType.ERROR,WSMsgType.CLOSE): break
    return ws

async def root(req):
    return web.Response(body=Path(__file__).with_name("index.html").read_bytes(),content_type="text/html")

app=web.Application(client_max_size=8*1024*1024,middlewares=[public_rate_limit])
app.on_startup.append(startup)
app.router.add_get("/",root); app.router.add_get("/health",health)
app.router.add_get("/api/models",models); app.router.add_post("/api/chat",browser_chat)
app.router.add_get("/v1/models",models); app.router.add_post("/v1/chat/completions",openai_chat)
app.router.add_get("/admin/model",admin_model); app.router.add_post("/admin/model",admin_model)
app.router.add_get("/ws",websocket_api)

if __name__=="__main__":
    print(f"MatrixFlow multi-model gateway: {ACTIVE}; {THREADS} threads; ctx={CONTEXT}",flush=True)
    web.run_app(app,host="0.0.0.0",port=8080,access_log=None)
