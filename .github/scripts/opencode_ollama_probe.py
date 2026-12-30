#!/usr/bin/env python3
import json,pathlib,subprocess,sys
model,out=sys.argv[1:3]
root=pathlib.Path("opencode-probe-strata")
root.mkdir(exist_ok=True)
cfg={"$schema":"https://opencode.ai/config.json","model":"ollama/"+model,"permissions":[{"action":"shell","resource":"*","effect":"allow"},{"action":"edit","resource":"*","effect":"allow"}]}
(root/"opencode.json").write_text(json.dumps(cfg,indent=2))
prompt="Use your shell tool to create a file named opencode-proof.txt containing exactly MATRIXFLOW_OPENCODE_OK, then read it back. Do not claim success unless the shell tool actually runs."
p=subprocess.run(["opencode","run","--model","ollama/"+model,"--format","json",prompt],cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=900)
(root/"opencode-output.txt").write_text(p.stdout)
proof=root/"opencode-proof.txt"
result={"model":model,"returncode":p.returncode,"proof_file_exists":proof.exists(),"proof_file_contents":proof.read_text() if proof.exists() else None,"passed":proof.exists() and proof.read_text().strip()=="MATRIXFLOW_OPENCODE_OK","output_tail":p.stdout[-12000:]}
pathlib.Path(out).write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
