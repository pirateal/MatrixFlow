"""Quantisation-aware residual utility scoring for MatrixFlow sparse lattices.

For each residual tile R and its actual signed-INT4 reconstruction Q(R), score
the reduction in expected squared output error:
    E[||R x||^2 - ||(R-Q(R)) x||^2].
Unlike coefficient energy, this measures the estimated benefit of storing the
quantised tile rather than omitting it entirely.
"""
from __future__ import annotations
import torch
from matrixflow_int4 import pack_signed_int4, dequantize

def quantization_aware_block_scores(residual, calibration_inputs, tile_out, tile_in,
                                    sample_weights=None):
    if residual.ndim != 3 or not residual.is_floating_point():
        raise ValueError("residual must be floating [experts,out,in]")
    experts, out_features, in_features = residual.shape
    if tile_out <= 0 or tile_in <= 0 or out_features % tile_out or in_features % tile_in:
        raise ValueError("tile dimensions must divide residual shape")
    x=torch.as_tensor(calibration_inputs,dtype=torch.float32,device="cpu")
    if x.ndim==2:
        if x.shape[1]!=in_features: raise ValueError("calibration input feature mismatch")
        x=x.unsqueeze(0).expand(experts,-1,-1)
    elif x.ndim==3:
        if x.shape[0]!=experts or x.shape[2]!=in_features:
            raise ValueError("expert inputs must be [experts,samples,in]")
    else: raise ValueError("calibration inputs must be [samples,in] or [experts,samples,in]")
    if x.shape[1]==0: raise ValueError("at least one sample is required")
    w=None
    if sample_weights is not None:
        w=torch.as_tensor(sample_weights,dtype=torch.float64,device="cpu")
        if w.ndim==1:
            if w.numel()!=x.shape[1]: raise ValueError("sample weight length mismatch")
            w=w.unsqueeze(0).expand(experts,-1)
        elif tuple(w.shape)!=(experts,x.shape[1]):
            raise ValueError("sample weights must be [samples] or [experts,samples]")
        if torch.any(w<0) or not torch.isfinite(w).all() or torch.any(w.sum(1)<=0):
            raise ValueError("sample weights must be finite, nonnegative and nonzero per expert")
    src=residual.detach().to(device="cpu",dtype=torch.float32)
    scores=torch.zeros(experts,out_features//tile_out,in_features//tile_in,dtype=torch.float64)
    for e in range(experts):
        for ro in range(scores.shape[1]):
            os=slice(ro*tile_out,(ro+1)*tile_out)
            for ci in range(scores.shape[2]):
                ins=slice(ci*tile_in,(ci+1)*tile_in)
                block=src[e,os,ins]
                q=pack_signed_int4(block,group_size=tile_in)
                quant=dequantize(q)
                full_delta=x[e,:,ins] @ block.T
                remaining_delta=x[e,:,ins] @ (block-quant).T
                gain=(full_delta.square().sum(1)-remaining_delta.square().sum(1)).double()
                scores[e,ro,ci]=gain.mean() if w is None else (gain*w[e]).sum()/w[e].sum()
    return scores
