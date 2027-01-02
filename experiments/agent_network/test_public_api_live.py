"""Live smoke test for no-registration public API skills; no keys are read."""
import json
import time
from datetime import datetime, timezone

from protocol import TaskRequest
from public_tools import PublicApiExecutor

CASES = [
 ("public.weather", {"latitude":"-33.8688","longitude":"151.2093"}),
 ("public.vulnerability", {"package":"openssl","ecosystem":"Debian","version":"1.1.1n"}),
 ("public.web_read", {"url":"https://example.com/"}),
 ("public.research_search", {"query":"matrix computation"}),
 ("public.knowledge_lookup", {"query":"MatrixFlow"}),
 ("public.ai_fallback", {"prompt":"Reply with exactly MATRIXFLOW_PUBLIC_TOOL_OK"}),
 ("public.github_repo", {"owner":"pirateal","repo":"MatrixFlow"}),
]
# Jina's anonymous endpoint has already returned HTTP 401 on a shared CI egress
# IP after an earlier successful request. Keep it visible but non-blocking.
OPTIONAL_TOOLS = {"public.web_read", "public.github_repo"}

def main():
 executor=PublicApiExecutor()
 results=[]
 for capability,payload in CASES:
  started=time.monotonic()
  task=TaskRequest(task_id="live-"+capability.replace(".","-"),capability=capability,
                   payload=payload,permissions=(capability,),timeout_seconds=25)
  try:
   data=executor.execute(task)
   useful=bool(data) and (bool(data.get("content")) if capability=="public.ai_fallback" else True)
   results.append({"tool":capability,"status":"PASS" if useful else ("WARN" if capability in OPTIONAL_TOOLS else "FAIL"),
                   "passed":useful,"elapsed_ms":round((time.monotonic()-started)*1000),
                   "provider":data.get("provider") or data.get("providers")})
  except Exception as exc:
   optional=capability in OPTIONAL_TOOLS
   results.append({"tool":capability,"status":"WARN" if optional else "FAIL","passed":False,
                   "elapsed_ms":round((time.monotonic()-started)*1000),
                   "error":"%s: %s"%(type(exc).__name__,str(exc)[:220])})
 required=[x for x in results if x["tool"] not in OPTIONAL_TOOLS]
 report={"tested_utc":datetime.now(timezone.utc).isoformat(),"credentials_used":False,
         "registration_required":False,"required_passed":sum(x["passed"] for x in required),
         "required_total":len(required),"optional_warnings":sum(x["status"]=="WARN" for x in results),
         "results":results}
 with open("matrixflow-public-tools-live.json","w",encoding="utf-8") as f: json.dump(report,f,indent=2)
 for item in results:
  print("%s | %s | %s ms | %s"%(item["status"],item["tool"],item["elapsed_ms"],item.get("error",item.get("provider",""))))
 print("SUMMARY: %d/%d required passed; %d optional warning(s); no API keys or registration used"%(report["required_passed"],report["required_total"],report["optional_warnings"]))
 if report["required_passed"] != report["required_total"]:
  raise SystemExit(1)

if __name__=="__main__": main()
