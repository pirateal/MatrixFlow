#!/usr/bin/env python3
"""Temporary Ollama gateway: browser chat, OpenAI-compatible HTTP, and WebSocket streaming."""
import json, os, time, uuid
from aiohttp import web, ClientSession, WSMsgType

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")
THREADS = int(os.environ.get("OLLAMA_NUM_THREADS", os.cpu_count() or 1))
CONTEXT = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
OLLAMA = "http://127.0.0.1:11434"

def json_response(data, status=200):
    return web.json_response(data, status=status, headers={"Cache-Control":"no-store"})

async def health(request):
    return json_response({"ok":True,"model":MODEL,"threads":THREADS,"context":CONTEXT,
                          "api":{"openai":"/v1/chat/completions","websocket":"/ws"}})

async def models(request):
    return json_response({"object":"list","data":[{"id":MODEL,"object":"model","owned_by":"matrixflow-ollama"}]})

async def browser_chat(request):
    body = await request.json()
    messages = body.get("messages", [])
    if not isinstance(messages,list) or not messages:
        return json_response({"error":"messages must be a non-empty array"},400)
    payload={"model":MODEL,"messages":messages,"stream":True,"keep_alive":-1,
             "options":{"num_ctx":CONTEXT,"num_thread":THREADS}}
    resp=web.StreamResponse(status=200,headers={"Content-Type":"text/event-stream",
        "Cache-Control":"no-cache, no-transform","X-Accel-Buffering":"no"})
    await resp.prepare(request)
    try:
        async with ClientSession() as session:
            async with session.post(OLLAMA+"/api/chat",json=payload,timeout=None) as upstream:
                async for raw in upstream.content:
                    if not raw.strip(): continue
                    item=json.loads(raw)
                    msg=item.get("message",{})
                    if msg.get("content"):
                        await resp.write(("data: "+json.dumps({"token":msg["content"]})+"\\n\\n").encode())
                    if msg.get("tool_calls"):
                        await resp.write(("data: "+json.dumps({"tool_calls":msg["tool_calls"]})+"\\n\\n").encode())
                    if item.get("done"):
                        await resp.write(b'data: {"done":true}\\n\\n')
                        break
    except Exception as exc:
        print("browser-chat-error:",repr(exc),flush=True)
    return resp

def openai_tools_to_ollama(tools):
    converted=[]
    for item in tools or []:
        if item.get("type")=="function":
            fn=item.get("function",{})
            converted.append({"type":"function","function":{
                "name":fn.get("name"),"description":fn.get("description",""),
                "parameters":fn.get("parameters",{"type":"object","properties":{}})
            }})
    return converted

async def openai_chat(request):
    body=await request.json()
    messages=body.get("messages",[])
    if not isinstance(messages,list) or not messages:
        return json_response({"error":{"message":"messages must be a non-empty array","type":"invalid_request_error"}},400)
    payload={"model":MODEL,"messages":messages,"stream":False,"keep_alive":-1,
             "options":{"num_ctx":CONTEXT,"num_thread":THREADS}}
    tools=openai_tools_to_ollama(body.get("tools"))
    if tools: payload["tools"]=tools
    started=time.perf_counter()
    try:
        async with ClientSession() as session:
            async with session.post(OLLAMA+"/api/chat",json=payload,timeout=None) as upstream:
                data=await upstream.json()
                if upstream.status>=400: return json_response({"error":data},upstream.status)
        msg=data.get("message",{})
        usage={"prompt_tokens":data.get("prompt_eval_count",0),"completion_tokens":data.get("eval_count",0),
               "total_tokens":data.get("prompt_eval_count",0)+data.get("eval_count",0)}
        return json_response({"id":"chatcmpl-"+uuid.uuid4().hex,"object":"chat.completion",
            "created":int(time.time()),"model":MODEL,"choices":[{"index":0,"message":{
                "role":"assistant","content":msg.get("content") or None,
                **({"tool_calls":[{"id":"call_"+uuid.uuid4().hex[:12],"type":"function",
                    "function":{"name":t.get("function",{}).get("name"),
                    "arguments":json.dumps(t.get("function",{}).get("arguments",{}))}}
                    for t in msg["tool_calls"]]} if msg.get("tool_calls") else {})},
                "finish_reason":"tool_calls" if msg.get("tool_calls") else "stop"}],
            "usage":usage,"matrixflow":{"total_seconds":round(time.perf_counter()-started,3),
                "tokens_per_second":round(data.get("eval_count",0)/(data.get("eval_duration",1)/1e9),2)
                    if data.get("eval_duration") else None}})
    except Exception as exc:
        return json_response({"error":{"message":str(exc),"type":"server_error"}},502)

async def websocket_api(request):
    ws=web.WebSocketResponse(heartbeat=30,max_msg_size=8*1024*1024)
    await ws.prepare(request)
    await ws.send_json({"type":"ready","model":MODEL,"protocol":"ollama-chat-json-stream"})
    async for message in ws:
        if message.type==WSMsgType.TEXT:
            try:
                body=json.loads(message.data)
                if body.get("type")=="ping":
                    await ws.send_json({"type":"pong","time":time.time()}); continue
                messages=body.get("messages",[])
                if not isinstance(messages,list) or not messages:
                    await ws.send_json({"type":"error","error":"Send {messages:[...]}"}); continue
                payload={"model":MODEL,"messages":messages,"stream":True,"keep_alive":-1,
                         "options":{"num_ctx":CONTEXT,"num_thread":THREADS}}
                tools=openai_tools_to_ollama(body.get("tools"))
                if tools: payload["tools"]=tools
                async with ClientSession() as session:
                    async with session.post(OLLAMA+"/api/chat",json=payload,timeout=None) as upstream:
                        async for raw in upstream.content:
                            if raw.strip():
                                item=json.loads(raw)
                                await ws.send_json(item)
                                if item.get("done"): break
            except Exception as exc:
                await ws.send_json({"type":"error","error":str(exc)})
        elif message.type in (WSMsgType.ERROR,WSMsgType.CLOSE):
            break
    return ws

async def root(request):
    from pathlib import Path
    return web.Response(body=Path(__file__).with_name("index.html").read_bytes(),content_type="text/html")

app=web.Application(client_max_size=8*1024*1024)
app.router.add_get("/",root)
app.router.add_get("/health",health)
app.router.add_get("/api/models",models)
app.router.add_post("/api/chat",browser_chat)
app.router.add_get("/v1/models",models)
app.router.add_post("/v1/chat/completions",openai_chat)
app.router.add_get("/ws",websocket_api)

if __name__=="__main__":
    print(f"MatrixFlow Ollama gateway: model={MODEL}, threads={THREADS}, context={CONTEXT}, port=8080",flush=True)
    web.run_app(app,host="0.0.0.0",port=8080,access_log=None)
