"""Independent reference models for the historical three-architecture machine."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Protocol

class Layout(Protocol):
    def read_reg(self, index: int) -> int: ...
    def write_reg(self, index: int, value: int) -> None: ...
    def read_mem(self, address: int) -> int: ...
    def write_mem(self, address: int, value: int) -> None: ...

def _reg(i):
    if not 0 <= i < 8: raise IndexError("register index must be in [0, 7]")
def _addr(i):
    if not 0 <= i < 256: raise IndexError("memory address must be in [0, 255]")
def _byte(v):
    if not isinstance(v, int): raise TypeError("architectural values must be integers")
    return v & 255

@dataclass
class FP4Layout:
    regs: list[int] = field(default_factory=lambda: [0]*16)
    ram: list[int] = field(default_factory=lambda: [0]*512)
    def read_reg(self,i):
        _reg(i); return self.regs[2*i] | (self.regs[2*i+1] << 4)
    def write_reg(self,i,v):
        _reg(i); v=_byte(v); self.regs[2*i:2*i+2]=[v&15,v>>4]
    def read_mem(self,a):
        _addr(a); return self.ram[2*a] | (self.ram[2*a+1] << 4)
    def write_mem(self,a,v):
        _addr(a); v=_byte(v); self.ram[2*a:2*a+2]=[v&15,v>>4]

@dataclass
class HexMatrixLayout:
    regs: list[list[int]] = field(default_factory=lambda:[[0]*4 for _ in range(4)])
    ram: list[list[int]] = field(default_factory=lambda:[[0]*16 for _ in range(16)])
    def read_reg(self,i):
        _reg(i); a,b=2*i,2*i+1
        return self.regs[a//4][a%4] | (self.regs[b//4][b%4]<<4)
    def write_reg(self,i,v):
        _reg(i); v=_byte(v); a,b=2*i,2*i+1
        self.regs[a//4][a%4]=v&15; self.regs[b//4][b%4]=v>>4
    def read_mem(self,a):
        _addr(a); return self.ram[a>>4][a&15]
    def write_mem(self,a,v):
        _addr(a); self.ram[a>>4][a&15]=_byte(v)

@dataclass
class MultidimensionalLayout:
    regs: list = field(default_factory=lambda:[[[0]*4 for _ in range(2)] for _ in range(2)])
    ram: list = field(default_factory=lambda:[[[0]*16 for _ in range(16)] for _ in range(2)])
    def _rg(self,n): return self.regs[n//8][(n//4)%2][n%4]
    def _rs(self,n,v): self.regs[n//8][(n//4)%2][n%4]=v
    def _mg(self,n): return self.ram[n//256][(n//16)%16][n%16]
    def _ms(self,n,v): self.ram[n//256][(n//16)%16][n%16]=v
    def read_reg(self,i):
        _reg(i); return self._rg(2*i) | (self._rg(2*i+1)<<4)
    def write_reg(self,i,v):
        _reg(i); v=_byte(v); self._rs(2*i,v&15); self._rs(2*i+1,v>>4)
    def read_mem(self,a):
        _addr(a); return self._mg(2*a) | (self._mg(2*a+1)<<4)
    def write_mem(self,a,v):
        _addr(a); v=_byte(v); self._ms(2*a,v&15); self._ms(2*a+1,v>>4)

@dataclass
class Machine:
    layout: Layout
    def load_immediate(self,d,v): self.layout.write_reg(d,v)
    def load(self,d,a): self.layout.write_reg(d,self.layout.read_mem(a))
    def store(self,a,s): self.layout.write_mem(a,self.layout.read_reg(s))
    def add(self,d,a,b): self.layout.write_reg(d,self.layout.read_reg(a)+self.layout.read_reg(b))
    def add4(self,d,fd,a,b):
        x,y=self.layout.read_reg(a),self.layout.read_reg(b)
        lo,hi=(x&15)+(y&15),(x>>4)+(y>>4)
        self.layout.write_reg(d,((hi&15)<<4)|(lo&15))
        self.layout.write_reg(fd,(lo>>4)|((hi>>4)<<1))
    def xor(self,d,a,b): self.layout.write_reg(d,self.layout.read_reg(a)^self.layout.read_reg(b))
    def vadd4(self,dst_sum,dst_flags,src_a,src_b,length):
        if not 0 <= length <= 256: raise ValueError("vector length must be in [0, 256]")
        # Match the historical machine: gather both input vectors before stores.
        left=[self.layout.read_mem(src_a+i) for i in range(length)]
        right=[self.layout.read_mem(src_b+i) for i in range(length)]
        sums=[]; flags=[]
        for a,b in zip(left,right):
            lo,hi=(a&15)+(b&15),(a>>4)+(b>>4)
            sums.append(((hi&15)<<4)|(lo&15))
            flags.append((lo>>4)|((hi>>4)<<1))
        for i,(value,flag) in enumerate(zip(sums,flags)):
            self.layout.write_mem(dst_sum+i,value)
            self.layout.write_mem(dst_flags+i,flag)
    def branch_if_nonzero(self,reg,target):
        return target if self.layout.read_reg(reg)!=0 else None
    def compare_equal(self,d,a,b): self.layout.write_reg(d,int(self.layout.read_reg(a)==self.layout.read_reg(b)))
    def canonical_packet(self):
        return bytes(self.layout.read_reg(i) for i in range(8))+bytes(self.layout.read_mem(i) for i in range(256))
    def load_packet(self,p):
        if len(p)!=264: raise ValueError("packet must contain 8 registers and 256 RAM bytes")
        for i,v in enumerate(p[:8]): self.layout.write_reg(i,v)
        for i,v in enumerate(p[8:]): self.layout.write_mem(i,v)
