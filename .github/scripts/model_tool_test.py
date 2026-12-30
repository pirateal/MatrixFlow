import json,sys,time,urllib.request
model,base,out=sys.argv[1:4]
def post(path,body):
    req=urllib.request.Request(base+path,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=900) as r:return json.loads(r.read())
tool={"type":"function","function":{"name":"matrixflow_probe","description":"Return the exact string MATRIXFLOW_TOOL_OK.","parameters":{"type":"object","properties":{},"required":[]}}}
t=time.perf_counter()
r=post("/v1/chat/completions",{"model":model,"messages":[{"role":"user","content":"Call matrixflow_probe now. Do not answer in prose."}],"tools":[tool],"tool_choice":"required","temperature":0.1,"max_tokens":128})
msg=r["choices"][0]["message"]
calls=msg.get("tool_calls",[])
result={"model":model,"tool_call_pass":bool(calls and calls[0].get("function",{}).get("name")=="matrixflow_probe"),"tool_calls":calls,"finish_reason":r["choices"][0].get("finish_reason"),"usage":r.get("usage"),"wall_seconds":round(time.perf_counter()-t,3)}
open(out,"w").write(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
