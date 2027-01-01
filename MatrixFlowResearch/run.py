import argparse,json
from .experiments import run_and_write
def main():
    p=argparse.ArgumentParser(description="Run a MatrixFlow CPU research worker")
    p.add_argument("--experiment",required=True); p.add_argument("--output-dir",default="results")
    a=p.parse_args(); print(json.dumps(run_and_write(a.experiment,a.output_dir),indent=2))
if __name__=="__main__": main()
