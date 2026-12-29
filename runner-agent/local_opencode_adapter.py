#!/usr/bin/env python3
"""Local OpenAI streaming adapter for MatrixFlow Cloudflare Quick Tunnel workers.

OpenCode connects to this adapter on localhost. The adapter calls the remote
Quick Tunnel using a normal non-streaming HTTP response, then emits OpenAI SSE
locally. This avoids relying on SSE support in the Cloudflare Quick Tunnel.
"""
from __future__ import annotations
import json, os, time
from aiohttp import ClientSession, web

REMOTE_URL=os.environ["MATRIXFLOW_REMOTE_URL"].rstrip("/")
REMOTE_KEY=os.environ["MATRIXFLOW_REMOTE_KEY"]
MODEL=os.environ.get("MATRIXFLOW_MODEL","lfm2.5:8b")
PORT=int(os.environ.get("MATRIXFLOW_LOCAL_PORT","8081"))
LOCAL_KEY=os.environ.get("MATRIXFLOW_LOCAL_KEY","matrixflow-local")
TIMEOUT=int(os.environ.get("MATRIXFLOW_TIMEOUT_SECONDS","600"))

@web.middleware
async def local_auth(request, handler):
    if request.path == "/health":
        return await handler(request)
    if request.headers.get("Authorization","") != "Bearer "+LOCAL_KEY:
        return web.json_response({"error":{"message":"unauthorized"}},status=401)
    return await handler(request)

async def health(_):
    return web.json_response({"ok":True,"adapter":"matrixflow-quick-tunnel-sse-bridge","remote":REMOTE_URL})

async def models(_):
    return web.json_response({"object":"list","data":[{"id":MODEL,"object":"model","owned_by":"matrixflow"}]})

async def chat(request):
    try:
        body=await request.json()
    except Exception:
        return web.json_response({"error":{"message":"invalid JSON"}},status=400)
    want_stream=bool(body.get("stream",False))
    body["model"]=MODEL
    body["stream"]=False
    headers={"Authorization":"Bearer "+REMOTE_KEY,"Content-Type":"application/json"}
    try:
        async with ClientSession() as session:
            async with session.post(REMOTE_URL+"/v1/chat/completions",json=body,headers=headers,timeout=TIMEOUT) as upstream:
                data=await upstream.json()
                if upstream.status>=400:
                    return web.json_response(data,status=upstream.status)
    except Exception as exc:
        return web.json_response({"error":{"message":str(exc),"type":"remote_worker_error"}},status=502)

    if not want_stream:
        return web.json_response(data)

    response=web.StreamResponse(status=200,headers={
        "Content-Type":"text/event-stream","Cache-Control":"no-cache",
        "Connection":"keep-alive","X-Accel-Buffering":"no"
    })
    await response.prepare(request)
    choice=(data.get("choices") or [{}])[0]
    message=choice.get("message") or {}
    created=data.get("created",int(time.time()))
    chunk_id=data.get("id","chatcmpl-matrixflow")
    def chunk(delta,finish=None):
        return {"id":chunk_id,"object":"chat.completion.chunk","created":created,
                "model":MODEL,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]}
    async def emit(value):
        await response.write(("data: "+json.dumps(value,separators=(",",":"))+"\n\n").encode())
    await emit(chunk({"role":"assistant"}))
    if message.get("content"):
        await emit(chunk({"content":message["content"]}))
    calls=message.get("tool_calls") or []
    if calls:
        deltas=[]
        for i,call in enumerate(calls):
            fn=call.get("function") or {}
            deltas.append({"index":i,"id":call.get("id"),"type":"function",
                           "function":{"name":fn.get("name"),"arguments":fn.get("arguments","{}")}})
        await emit(chunk({"tool_calls":deltas}))
    await emit(chunk({},choice.get("finish_reason","tool_calls" if calls else "stop")))
    await emit({"id":chunk_id,"object":"chat.completion.chunk","created":created,
                "model":MODEL,"choices":[],"usage":data.get("usage",{})})
    await response.write(b"data: [DONE]\n\n")
    return response

app=web.Application(middlewares=[local_auth],client_max_size=8*1024*1024)
app.router.add_get("/health",health)
app.router.add_get("/v1/models",models)
app.router.add_post("/v1/chat/completions",chat)
if __name__=="__main__":
    print(f"MatrixFlow local SSE bridge on 127.0.0.1:{PORT} -> {REMOTE_URL}",flush=True)
    web.run_app(app,host="127.0.0.1",port=PORT,access_log=None)
