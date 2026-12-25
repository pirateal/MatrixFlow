"""Emit packed golden state vectors for parameterised recurrent RTL tests."""
from __future__ import annotations
import argparse
from pathlib import Path
from matrixflow_recurrent_lattice_scaling import seeded

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--layers",type=int,choices=(1,2,4),required=True)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    model=seeded(a.layers)
    model.run(a.steps)
    packed=0
    for layer,state in enumerate(model.states):
        for cell,code in enumerate(state):
            packed |= code << (4*(layer*16+cell))
    Path(a.output).write_text(f"{packed:0{a.layers*16}x}\n",encoding="ascii")
    print(f"golden layers={a.layers} steps={a.steps} packed={packed:0{a.layers*16}x}")

if __name__=="__main__": main()
