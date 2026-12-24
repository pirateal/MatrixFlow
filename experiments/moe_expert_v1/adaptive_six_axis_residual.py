"""Activation-aware versus weight-magnitude block selection for six-axis CP residuals."""
from dataclasses import dataclass
import numpy as np
from six_axis_braid import SixAxisCPWeights

@dataclass
class QBlock:
    row:int
    col:int
    scale:float
    q:np.ndarray
    score:float

class AdaptiveSixAxisWeights:
    def __init__(self,base,blocks,block_shape,out_shape,in_shape,selection):
        self.base=base; self.blocks=blocks; self.block_shape=tuple(block_shape)
        self.out_shape=tuple(out_shape); self.in_shape=tuple(in_shape); self.selection=selection

    @classmethod
    def fit(cls,weight,calibration,rank,block_shape=(4,4),keep_fraction=.2,
            iterations=80,seed=0,selection="activation"):
        w=np.asarray(weight,dtype=np.float32); x=np.asarray(calibration,dtype=np.float32)
        if w.ndim!=6 or x.ndim!=4: raise ValueError("weight must be 6D and calibration 4D")
        if not 0<keep_fraction<=1: raise ValueError("keep_fraction must be in (0,1]")
        if selection not in ("activation","magnitude"): raise ValueError("unknown selection")
        out_shape=tuple(w.shape[0::2]); in_shape=tuple(w.shape[1::2])
        if tuple(x.shape[1:])!=in_shape: raise ValueError("calibration input shape mismatch")
        base=SixAxisCPWeights.fit(w,rank,iterations,seed)
        residual=(w-base.reconstruct()).transpose(0,2,4,1,3,5).reshape(np.prod(out_shape),np.prod(in_shape))
        xf=x.reshape(x.shape[0],-1); br,bc=block_shape; candidates=[]
        for r in range((residual.shape[0]+br-1)//br):
            for c in range((residual.shape[1]+bc-1)//bc):
                tile=residual[r*br:min((r+1)*br,residual.shape[0]),c*bc:min((c+1)*bc,residual.shape[1])]
                if selection=="magnitude": score=float(np.linalg.norm(tile))
                else:
                    xpart=xf[:,c*bc:min((c+1)*bc,xf.shape[1])]
                    score=float(np.linalg.norm(tile@xpart.T))
                candidates.append((score,r,c,tile.copy()))
        n=max(1,int(np.ceil(len(candidates)*keep_fraction)))
        chosen=sorted(candidates,key=lambda z:z[0],reverse=True)[:n]; blocks=[]
        for score,r,c,tile in chosen:
            peak=float(np.max(np.abs(tile))); scale=peak/7 if peak else 1
            q=np.clip(np.rint(tile/scale),-8,7).astype(np.int8)
            blocks.append(QBlock(r,c,scale,q,score))
        return cls(base,blocks,block_shape,out_shape,in_shape,selection)

    @property
    def dense_bytes(self): return self.base.dense_bytes
    @property
    def estimated_bytes(self):
        return self.base.storage_bytes+sum((b.q.size+1)//2+12 for b in self.blocks)
    def reconstruct(self):
        out=self.base.reconstruct().transpose(0,2,4,1,3,5).reshape(np.prod(self.out_shape),np.prod(self.in_shape)).copy()
        br,bc=self.block_shape
        for b in self.blocks:
            r,c=b.row*br,b.col*bc; h,w=b.q.shape
            out[r:r+h,c:c+w]+=b.q.astype(np.float32)*b.scale
        return out.reshape(self.out_shape+self.in_shape).transpose(0,3,1,4,2,5)
    def project(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim!=4 or tuple(x.shape[1:])!=self.in_shape: raise ValueError("input shape mismatch")
        y=self.base.project(x).reshape(x.shape[0],-1); xf=x.reshape(x.shape[0],-1); br,bc=self.block_shape
        for b in self.blocks:
            r,c=b.row*br,b.col*bc; h,w=b.q.shape
            y[:,r:r+h]+=xf[:,c:c+w]@(b.q.astype(np.float32)*b.scale).T
        return y.reshape((x.shape[0],)+self.out_shape)
