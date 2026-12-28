#!/usr/bin/env python3
"""MatrixFlow authenticated dashboard and HTTP/WebSocket gateway for llama.cpp."""
import asyncio, json, os, time
from aiohttp import web, ClientSession, WSMsgType
import psutil

UPSTREAM = os.getenv("LLAMA_SERVER", "http://127.0.0.1:8081")
TOKEN = os.environ["MATRIXFLOW_API_TOKEN"]
MODEL = os.getenv("MODEL_ALIAS", "qwen1.5-moe-a2.7b-q4km")
STARTED = time.time()

def authorized(request):
    header = request.headers.get("Authorization", "")
    supplied = header[7:] if header.lower().startswith("bearer ") else request.query.get("token", "")
    return supplied and supplied == TOKEN

@web.middleware
async def auth_middleware(request, handler):
    if request.path == "/" or request.path == "/health":
        return await handler(request)
    if not authorized(request):
        return web.json_response({"error":"unauthorized"}, status=401)
    return await handler(request)

async def root(request):
    from pathlib import Path
    return web.Response(text=Path(__file__).with_name("index.html").read_text(), content_type="text/html")

async def health(request):
    return web.json_response({"ok":True,"model":MODEL,"uptime_seconds":round(time.time()-STARTED,1),
        "http_api":"/v1/chat/completions","websocket_api":"/ws","metrics":"/metrics/system"})

async def system_metrics(request):
    vm=psutil.virtual_memory()
    proc=psutil.Process()
    return web.json_response({
        "timestamp":time.time(),"model":MODEL,"uptime_seconds":round(time.time()-STARTED,1),
        "ram_total_gib":round(vm.total/2**30,2),"ram_available_gib":round(vm.available/2**30,2),
        "ram_used_gib":round((vm.total-vm.available)/2**30,2),"ram_percent":vm.percent,
        "process_rss_gib":round(proc.memory_info().rss/2**30,2),
        "cpu_percent":psutil.cpu_percent(interval=None),"cpu_count":psutil.cpu_count(),
        "load_average":list(os.getloadavg()) if hasattr(os,"getloadavg") else None})

async def llama_metrics(request):
    async with ClientSession() as s:
        async with s.get(UPSTREAM+"/metrics") as r:
            return web.Response(text=await r.text(),status=r.status,content_type="text/plain")

async def proxy_api(request):
    body=await request.read()
    headers={"Content-Type":request.headers.get("Content-Type","application/json")}
    async with ClientSession() as s:
        async with s.request(request.method,UPSTREAM+request.path_qs,data=body,headers=headers,timeout=None) as r:
            data=await r.read()
            return web.Response(body=data,status=r.status,headers={"Content-Type":r.headers.get("Content-Type","application/json")})

async def websocket_api(request):
    ws=web.WebSocketResponse(heartbeat=25,max_msg_size=8*1024*1024)
    await ws.prepare(request)
    await ws.send_json({"type":"ready","model":MODEL,"protocol":"matrixflow-llama-chat"})
    async for msg in ws:
        if msg.type==WSMsgType.TEXT:
            try:
                payload=json.loads(msg.data)
                if payload.get("type")=="ping":
                    await ws.send_json({"type":"pong","time":time.time()}); continue
                payload["model"]=MODEL
                payload["stream"]=True
                async with ClientSession() as s:
                    async with s.post(UPSTREAM+"/v1/chat/completions",json=payload,timeout=None) as r:
                        if r.status>=400:
                            await ws.send_json({"type":"error","status":r.status,"detail":await r.text()}); continue
                        async for line in r.content:
                            text=line.decode(errors="replace").strip()
                            if text.startswith("data:"):
                                data=text[5:].strip()
                                if data=="[DONE]":
                                    await ws.send_json({"type":"done"}); break
                                try: await ws.send_json({"type":"chunk","data":json.loads(data)})
                                except json.JSONDecodeError: pass
            except Exception as exc:
                await ws.send_json({"type":"error","detail":str(exc)})
        elif msg.type in (WSMsgType.ERROR,WSMsgType.CLOSE):
            break
    return ws

app=web.Application(middlewares=[auth_middleware],client_max_size=8*1024*1024)
app.router.add_get("/",root); app.router.add_get("/health",health)
app.router.add_get("/metrics/system",system_metrics); app.router.add_get("/metrics/llama",llama_metrics)
app.router.add_get("/ws",websocket_api)
app.router.add_route("*","/v1/{tail:.*}",proxy_api)
web.run_app(app,host="0.0.0.0",port=8080,access_log=None)
