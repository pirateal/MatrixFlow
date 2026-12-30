import json,sys,time,urllib.request
model,base,out=sys.argv[1:4]
def post(body):
    req=urllib.request.Request(base+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=900) as r:return json.loads(r.read())
tool={"type":"function","function":{"name":"matrixflow_probe","description":"Return the exact string MATRIXFLOW_TOOL_OK.","parameters":{"type":"object","properties":{},"required":[]}}}
tool_body={"model":model,"messages":[{"role":"user","content":"Call matrixflow_probe now. Do not answer in prose."}],"tools":[tool],"tool_choice":"required","temperature":0.2,"max_tokens":256}
t=time.perf_counter()
try:
    tr=post(tool_body)
    tm=tr.get("timings",{})
    msg=tr["choices"][0]["message"]
    calls=msg.get("tool_calls",[])
    tool_result={"ok":bool(calls and calls[0].get("function",{}).get("name")=="matrixflow_probe"),"tool_calls":calls,"finish_reason":tr["choices"][0].get("finish_reason"),"usage":tr.get("usage"),"timings":tm,"wall_seconds":round(time.perf_counter()-t,3)}
except Exception as e:
    tool_result={"ok":False,"error":repr(e)}
bench_body={"model":model,"messages":[{"role":"user","content":"Write a compact 100-word explanation of how a CPU cache works. Do not use a list."}],"temperature":0.2,"max_tokens":160}
t=time.perf_counter()
try:
    br=post(bench_body)
    bt=br.get("timings",{})
    bench_result={"usage":br.get("usage"),"timings":bt,"wall_seconds":round(time.perf_counter()-t,3),"text":br.get("choices",[{}])[0].get("message",{}).get("content","")}
except Exception as e:
    bench_result={"error":repr(e)}
result={"model":model,"tool_test":tool_result,"generation_test":bench_result}
open(out,"w").write(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
