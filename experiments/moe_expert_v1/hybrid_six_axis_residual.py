"""CP base plus block-sparse signed INT4 residual for six-axis weights."""
from dataclasses import dataclass
import numpy as np
from six_axis_braid import SixAxisCPWeights

@dataclass
class QuantizedBlock:
    row: int
    col: int
    scale: float
    values: np.ndarray

class HybridSixAxisWeights:
    """Six-axis CP approximation plus quantized sparse residual in flattened matrix form."""
    def __init__(self, base, blocks, block_shape, out_shape, in_shape, base_error):
        self.base=base
        self.blocks=blocks
        self.block_shape=tuple(block_shape)
        self.out_shape=tuple(out_shape)
        self.in_shape=tuple(in_shape)
        self.base_error=base_error

    @classmethod
    def fit(cls, weight, rank, block_shape=(8,8), keep_fraction=0.25,
            iterations=100, seed=0):
        w=np.asarray(weight,dtype=np.float32)
        if w.ndim != 6:
            raise ValueError("weight must be six-dimensional")
        if not 0 < keep_fraction <= 1:
            raise ValueError("keep_fraction must be in (0,1]")
        if len(block_shape) != 2 or min(block_shape) < 1:
            raise ValueError("invalid block shape")
        base=SixAxisCPWeights.fit(w,rank,iterations,seed)
        dense=base.reconstruct()
        out_n=int(np.prod(w.shape[0::2]))
        in_n=int(np.prod(w.shape[1::2]))
        # Matrix view must group all output axes before all input axes.
        residual=(w-dense).transpose(0,2,4,1,3,5).reshape(out_n,in_n)
        br,bc=block_shape
        candidates=[]
        for r in range((out_n+br-1)//br):
            for c in range((in_n+bc-1)//bc):
                tile=residual[r*br:min((r+1)*br,out_n),
                              c*bc:min((c+1)*bc,in_n)].copy()
                candidates.append((float(np.linalg.norm(tile)),r,c,tile))
        count=max(1,int(np.ceil(len(candidates)*keep_fraction)))
        selected=sorted(candidates,key=lambda q:q[0],reverse=True)[:count]
        blocks=[]
        for _,r,c,tile in selected:
            peak=float(np.max(np.abs(tile)))
            scale=peak/7.0 if peak else 1.0
            q=np.clip(np.rint(tile/scale),-8,7).astype(np.int8)
            blocks.append(QuantizedBlock(r,c,scale,q))
        base_error=float(np.linalg.norm(w-dense)/(np.linalg.norm(w)+1e-30))
        return cls(base,blocks,block_shape,w.shape[0::2],w.shape[1::2],base_error)

    @property
    def dense_bytes(self):
        return self.base.dense_bytes

    @property
    def storage_bytes(self):
        # Packed INT4 payload estimate + FP32 scale and two INT32 coordinates per block.
        values=sum(b.values.size for b in self.blocks)
        return self.base.storage_bytes+(values+1)//2+len(self.blocks)*12

    def reconstruct(self):
        out=self.base.reconstruct().transpose(0,2,4,1,3,5).reshape(
            int(np.prod(self.out_shape)),int(np.prod(self.in_shape))).copy()
        br,bc=self.block_shape
        for b in self.blocks:
            r,c=b.row*br,b.col*bc
            h,w=b.values.shape
            out[r:r+h,c:c+w]+=b.values.astype(np.float32)*b.scale
        return out.reshape(self.out_shape+self.in_shape).transpose(0,3,1,4,2,5)

    def project(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim != 4 or tuple(x.shape[1:]) != self.in_shape:
            raise ValueError(f"input must be [batch, {self.in_shape}]")
        y=self.base.project(x).reshape(x.shape[0],-1)
        xf=x.reshape(x.shape[0],-1)
        br,bc=self.block_shape
        for b in self.blocks:
            r,c=b.row*br,b.col*bc
            h,w=b.values.shape
            y[:,r:r+h]+=xf[:,c:c+w] @ (b.values.astype(np.float32)*b.scale).T
        return y.reshape((x.shape[0],)+self.out_shape)
