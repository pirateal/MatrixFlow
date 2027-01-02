"""Run a local MatrixFlow CPU agent with opt-in public API skills."""
from __future__ import annotations
import argparse, json, os, sys
from dispatcher import ToolDispatcher
from llm_client import OpenAICompatibleClient
from orchestrator import AgentOrchestrator
from public_tools import PublicApiExecutor
from system_inspect import SystemInspectExecutor
from tool_catalog import TOOL_REGISTRY
from tool_executor import MatrixFlowToolExecutor
from worker import Worker

PUBLIC_READ_TOOLS={"public.weather","public.vulnerability","public.web_read","public.research_search","public.knowledge_lookup","public.github_repo"}

def build_parser():
 p=argparse.ArgumentParser(description="MatrixFlow local CPU agent demo")
 p.add_argument("--endpoint",default=os.environ.get("MATRIXFLOW_LLM_ENDPOINT","http://127.0.0.1:8080"))
 p.add_argument("--timeout",type=int,default=120)
 p.add_argument("--enable-public-tools",action="store_true",help="grant read-only public API skills; queries are sent to third parties")
 p.add_argument("--enable-public-ai-fallback",action="store_true",help="grant Pollinations public inference; prompts leave this machine")
 p.add_argument("prompt",nargs="*")
 return p

def main(argv=None):
 args=build_parser().parse_args(argv)
 prompt=" ".join(args.prompt).strip()
 if not prompt:
  prompt=input("MatrixFlow task> ").strip() if sys.stdin.isatty() else sys.stdin.read(16*1024).strip()
 if not prompt:
  print("No prompt supplied.",file=sys.stderr); return 2
 grants={"system.inspect"}
 if args.enable_public_tools: grants.update(PUBLIC_READ_TOOLS)
 if args.enable_public_ai_fallback: grants.add("public.ai_fallback")
 try:
  client=OpenAICompatibleClient(base_url=args.endpoint,timeout_seconds=args.timeout)
  executor=MatrixFlowToolExecutor(SystemInspectExecutor(),PublicApiExecutor())
  worker=Worker(worker_id="local-cpu-worker",executor=executor)
  dispatcher=ToolDispatcher(worker,TOOL_REGISTRY,granted_capabilities=grants)
  result=AgentOrchestrator(client,dispatcher).run([{"role":"user","content":prompt}])
 except (ValueError,OSError,RuntimeError) as exc:
  print("MatrixFlow demo failed: %s"%exc,file=sys.stderr); return 1
 print(result.get("content") or "")
 print("\n--- MatrixFlow run summary ---")
 print(json.dumps({"rounds_used":result["rounds_used"],"tool_calls_executed":result["tool_calls_executed"],"worker_id":worker.worker_id,"enabled_capabilities":sorted(grants)},indent=2))
 return 0
if __name__=="__main__": raise SystemExit(main())
