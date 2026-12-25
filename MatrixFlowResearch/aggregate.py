import json,sys
from pathlib import Path
def main():
    root=Path(sys.argv[1] if len(sys.argv)>1 else "results"); records=[]
    for path in sorted(root.rglob("*.json")):
        try: records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError,json.JSONDecodeError) as exc: raise SystemExit(f"bad report {path}: {exc}")
    if not records: raise SystemExit("no worker reports found")
    print("MATRIXFLOW RESEARCH FACTORY SUMMARY")
    for r in records: print(f"- {r.get('experiment')}: {r.get('status')} ({r.get('elapsed_seconds')} s)")
    failed=[r for r in records if r.get("status")!="passed"]; print(f"Workers: {len(records)}; failed: {len(failed)}")
    if failed: raise SystemExit(1)
    (root/"factory-summary.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__": main()
