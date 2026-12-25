"""Scalable N-layer recurrent FP4 lattice reference (4x4 per layer)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
from matrixflow_fp4_dot16_reference import dot16

WIDTH=HEIGHT=4
CELLS=16
ZERO=0
WEIGHTS=(
    (0x2,0x9,0x1,0x9,0x1,0x1,0x9,0x2,0x1,0x9)+(0,)*6,
    (0x2,0x1,0x9,0x1,0x9,0x9,0x2,0x1,0x9,0x1)+(0,)*6,
)

@dataclass(frozen=True)
class ScalingMetrics:
    layers:int
    dot_products:int
    active_products:int
    state_values_read:int
    state_values_written:int
    external_intermediate_reads:int

class RecurrentLattice:
    def __init__(self, states: Iterable[Iterable[int]]):
        self.states=[self._validate(s) for s in states]
        if len(self.states) not in (1,2,4):
            raise ValueError("layer count must be 1, 2, or 4")
        self.steps_completed=0
    @staticmethod
    def _validate(values):
        v=list(values)
        if len(v)!=CELLS or any(not isinstance(x,int) or not 0<=x<16 for x in v):
            raise ValueError("each layer must contain sixteen FP4 codes")
        return v
    @staticmethod
    def _index(x,y): return y*WIDTH+x
    @classmethod
    def _sample(cls,state,x,y,dx,dy):
        nx,ny=x+dx,y+dy
        if nx<0 or nx>=WIDTH or ny<0 or ny>=HEIGHT:
            return state[cls._index(x,y)]
        return state[cls._index(nx,ny)]
    @classmethod
    def _lanes(cls,own,partner,x,y):
        stencil=lambda s:(s[cls._index(x,y)],cls._sample(s,x,y,-1,0),
            cls._sample(s,x,y,1,0),cls._sample(s,x,y,0,-1),
            cls._sample(s,x,y,0,1))
        return stencil(own)+stencil(partner)+(0,)*6
    def step(self):
        old=self.states
        next_states=[]
        for layer,own in enumerate(old):
            partner=old[(layer+1)%len(old)]
            weights=WEIGHTS[layer%2]
            out=[0]*CELLS
            for y in range(HEIGHT):
                for x in range(WIDTH):
                    out[self._index(x,y)]=dot16(self._lanes(own,partner,x,y),weights).fp4_result
            next_states.append(out)
        self.states=next_states
        self.steps_completed+=1
        layers=len(old)
        return ScalingMetrics(layers,layers*CELLS,layers*CELLS*10,
            layers*CELLS*10,layers*CELLS,0)
    def run(self,steps):
        if not isinstance(steps,int) or not 1<=steps<=256:
            raise ValueError("steps must be from 1 through 256")
        return tuple(self.step() for _ in range(steps))

def seeded(layers):
    if layers not in (1,2,4): raise ValueError("layers must be 1, 2, or 4")
    states=[[0]*CELLS for _ in range(layers)]
    states[0][5],states[0][10]=4,2
    if layers>1: states[1][6],states[1][9]=2,4
    if layers>2: states[2][3],states[2][12]=6,1
    if layers>3: states[3][0],states[3][15]=3,5
    return RecurrentLattice(states)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=8)
    args=p.parse_args()
    for n in (1,2,4):
        m=seeded(n); metrics=m.run(args.steps)[-1]
        print(f"layers={n} cells={n*CELLS} dot_products={metrics.dot_products*args.steps} active_products={metrics.active_products*args.steps}")
        for i,state in enumerate(m.states):
            print(f"  layer_{i}="+''.join(f"{v:X}" for v in state))
        print("  external_intermediate_reads=0 (software state-traffic model)")
