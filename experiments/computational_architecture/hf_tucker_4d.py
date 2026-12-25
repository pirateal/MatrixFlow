"""Pass42: imported model weights with a two-axis 4D Tucker cross-lattice.

W[O,I] is reshaped as T[output_cell,input_cell,output_local,input_local].
The candidate is T[o,i,c,d] ~= sum_(r,s) A[o,r] G[r,s,c,d] B[i,s].
This is an approximation of arbitrary imported weights, not an exact identity.
"""
from __future__ import annotations
import argparse, hashlib, json, math, statistics, time
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
from hf_activation_io import load_projection_activations

@dataclass(frozen=True)
class TuckerWeightRecord:
    experiment: str
    model_id: str
    model_revision: str
    model_file_sha256: str
    layer_index: int
    projection: str
    source_shape: tuple[int, int]
    tensor_shape: tuple[int, int, int, int]
    rank_out: int
    rank_in: int
    residual_density_requested: float
    residual_nonzeros: int
    actual_residual_density: float
    dense_storage_bits: int
    factor_storage_bits: int
    residual_storage_bits: int
    residual_index_bits: int
    total_factor_residual_storage_bits: int
    storage_ratio: float
    dense_multiply_add_ops: int
    factor_residual_multiply_add_ops: int
    operation_ratio: float
    batch_size: int
    input_distribution: str
    activation_rows: int
    activation_data_sha256: str
    factor_build_ms: float
    residual_extract_ms: float
    dense_apply_ms: float
    factor_residual_apply_ms: float
    apply_speedup: float
    weight_relative_fro_error: float
    weight_max_abs_error: float
    output_relative_error: float
    output_cosine_similarity: float
    output_max_abs_error: float
    output_error_target: float
    meets_output_error_target: bool
    factor_creation_in_apply: bool
    residual_coordinates_included: bool
    residual_scale_included: bool
    checksum: str

def index_bits(size: int) -> int:
    return max(1, (int(size)-1).bit_length())

def matrix_to_4d(weight: np.ndarray, output_local: int, input_local: int) -> np.ndarray:
    if weight.ndim != 2 or output_local < 1 or input_local < 1:
        raise ValueError("weight must be 2D and local dimensions positive")
    m,n=weight.shape
    if m % output_local or n % input_local:
        raise ValueError("local dimensions must divide matrix dimensions")
    return weight.reshape(m//output_local,output_local,n//input_local,input_local).transpose(0,2,1,3).copy()

def tucker_factorize(tensor: np.ndarray, rank_out: int, rank_in: int):
    if tensor.ndim != 4:
        raise ValueError("expected a 4D tensor")
    oc,ic,_,_=tensor.shape
    if not 1 <= rank_out <= oc or not 1 <= rank_in <= ic:
        raise ValueError("outer ranks exceed outer lattice dimensions")
    ao=np.linalg.svd(tensor.reshape(oc,-1),full_matrices=False)[0][:,:rank_out]
    bi=np.linalg.svd(tensor.transpose(1,0,2,3).reshape(ic,-1),full_matrices=False)[0][:,:rank_in]
    core=np.einsum("or,oicd,iq->rqcd",ao,tensor,bi,optimize=True)
    return ao.astype(np.float32),core.astype(np.float32),bi.astype(np.float32)

def reconstruct_tensor(ao,core,bi):
    return np.einsum("or,rqcd,iq->oicd",ao,core,bi,optimize=True)

def tucker_apply(ao,core,bi,inputs,tensor_shape):
    oc,ic,ol,il=tensor_shape
    x=inputs.reshape(inputs.shape[0],ic,il)
    z=np.einsum("iq,bid->bqd",bi,x,optimize=True)
    u=np.einsum("rqcd,bqd->brc",core,z,optimize=True)
    y=np.einsum("or,brc->boc",ao,u,optimize=True)
    return y.reshape(inputs.shape[0],oc*ol)

def _apply_residual(output,inputs,rows,cols,qvalues,scale):
    if qvalues.size:
        values=qvalues.astype(np.float32)*scale
        for b in range(inputs.shape[0]):
            np.add.at(output[b],rows,inputs[b,cols]*values)

def run_case(weight,model_id,model_revision,model_file_sha256,layer_index,projection,
             rank_out,rank_in,residual_density,repeats=5,batch_size=32,
             output_local=16,input_local=16,output_error_target=0.01,seed=42042,
             activation_inputs=None,activation_data_sha256=""):
    w=np.asarray(weight,dtype=np.float32)
    if w.ndim!=2 or not np.isfinite(w).all():
        raise ValueError("weight must be finite and 2D")
    if not 0.0 <= residual_density <= 0.10 or repeats<1 or batch_size<1:
        raise ValueError("invalid residual density, repeats or batch size")
    tensor=matrix_to_4d(w,output_local,input_local)
    shape=tuple(int(v) for v in tensor.shape)
    oc,ic,ol,il=shape
    if not 1<=rank_out<=oc or not 1<=rank_in<=ic:
        raise ValueError("rank_out/rank_in out of range")
    t0=time.perf_counter()
    ao,core,bi=tucker_factorize(tensor,rank_out,rank_in)
    ao=ao.astype(np.float16).astype(np.float32)
    core=core.astype(np.float16).astype(np.float32)
    bi=bi.astype(np.float16).astype(np.float32)
    base=reconstruct_tensor(ao,core,bi)
    build_ms=(time.perf_counter()-t0)*1000.0
    t0=time.perf_counter()
    err=tensor-base
    total=tensor.size
    count=int(round(total*residual_density))
    if count:
        positions=np.argpartition(np.abs(err).ravel(),total-count)[-count:]
        coords=np.unravel_index(positions,tensor.shape)
        vals=err.ravel()[positions]
        scale=float(np.max(np.abs(vals))/7.0)
        if not math.isfinite(scale) or scale<=0: scale=1.0
        q=np.clip(np.rint(vals/scale),-8,7).astype(np.int8)
        reconstructed=base.copy()
        reconstructed[coords]+=q.astype(np.float32)*scale
        rows=(coords[0]*ol+coords[2]).astype(np.int32)
        cols=(coords[1]*il+coords[3]).astype(np.int32)
    else:
        scale=0.0
        q=np.empty(0,dtype=np.int8)
        rows=np.empty(0,dtype=np.int32)
        cols=np.empty(0,dtype=np.int32)
        reconstructed=base.copy()
    residual_ms=(time.perf_counter()-t0)*1000.0
    werr=reconstructed-tensor
    weight_rel=float(np.linalg.norm(werr)/max(float(np.linalg.norm(tensor)),1e-30))
    weight_max=float(np.max(np.abs(werr)))
    if activation_inputs is None:
        rng=np.random.default_rng(seed)
        x=rng.standard_normal((batch_size,w.shape[1]),dtype=np.float32)
        input_distribution="gaussian_reference"
        activation_rows=0
        activation_hash=""
    else:
        x=np.asarray(activation_inputs,dtype=np.float32)
        if x.ndim!=2 or x.shape[0]<1 or x.shape[1]!=w.shape[1] or not np.isfinite(x).all():
            raise ValueError("activation inputs have invalid shape or values")
        if len(activation_data_sha256)!=64:
            raise ValueError("real activation inputs require a SHA256 archive digest")
        input_distribution="smollm2_layer15_forward_activation"
        activation_rows=int(x.shape[0])
        activation_hash=activation_data_sha256
    timed_x=x[:min(batch_size,x.shape[0])]
    dense=x@w.T
    def apply(z):
        y=tucker_apply(ao,core,bi,z,shape)
        _apply_residual(y,z,rows,cols,q,scale)
        return y
    approx=apply(x)
    delta=approx-dense
    output_rel=float(np.linalg.norm(delta)/max(float(np.linalg.norm(dense)),1e-30))
    denom=float(np.linalg.norm(approx)*np.linalg.norm(dense))
    cosine=float(np.sum(approx*dense)/max(denom,1e-30))
    output_max=float(np.max(np.abs(delta)))
    dense_times=[]; factor_times=[]
    for _ in range(repeats):
        t0=time.perf_counter(); yd=timed_x@w.T; dense_times.append((time.perf_counter()-t0)*1000)
        t0=time.perf_counter(); yf=apply(timed_x); factor_times.append((time.perf_counter()-t0)*1000)
        if not np.isfinite(yd).all() or not np.isfinite(yf).all():
            raise FloatingPointError("non-finite result")
    dense_ms=statistics.median(dense_times)
    factor_ms=statistics.median(factor_times)
    coord_bits=index_bits(oc)+index_bits(ic)+index_bits(ol)+index_bits(il)
    dense_bits=int(w.size*16)
    factor_bits=int((ao.size+core.size+bi.size)*16)
    index_storage=int(count*coord_bits)
    residual_bits=int(count*4+index_storage+(32 if count else 0))
    total_bits=factor_bits+residual_bits
    timed_batch_size=int(timed_x.shape[0])
    dense_ops=int(2*timed_batch_size*w.size)
    factor_ops=int(2*timed_batch_size*(ic*rank_in*il+rank_out*rank_in*ol+oc*rank_out*ol+count))
    return TuckerWeightRecord(
        experiment="pass42_hf_weight_tucker_4d_int4_residual",
        model_id=model_id,model_revision=model_revision,model_file_sha256=model_file_sha256,
        layer_index=int(layer_index),projection=projection,source_shape=tuple(w.shape),
        tensor_shape=shape,rank_out=rank_out,rank_in=rank_in,
        residual_density_requested=float(residual_density),residual_nonzeros=count,
        actual_residual_density=count/total,dense_storage_bits=dense_bits,
        factor_storage_bits=factor_bits,residual_storage_bits=residual_bits,
        residual_index_bits=index_storage,total_factor_residual_storage_bits=total_bits,
        storage_ratio=dense_bits/max(total_bits,1),dense_multiply_add_ops=dense_ops,
        factor_residual_multiply_add_ops=factor_ops,operation_ratio=dense_ops/max(factor_ops,1),
        batch_size=timed_batch_size,input_distribution=input_distribution,
        activation_rows=activation_rows,activation_data_sha256=activation_hash,
        factor_build_ms=build_ms,residual_extract_ms=residual_ms,
        dense_apply_ms=dense_ms,factor_residual_apply_ms=factor_ms,
        apply_speedup=dense_ms/max(factor_ms,1e-30),weight_relative_fro_error=weight_rel,
        weight_max_abs_error=weight_max,output_relative_error=output_rel,
        output_cosine_similarity=cosine,output_max_abs_error=output_max,
        output_error_target=output_error_target,meets_output_error_target=output_rel<=output_error_target,
        factor_creation_in_apply=False,residual_coordinates_included=True,
        residual_scale_included=True,checksum=hashlib.sha256(dense.tobytes()).hexdigest())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-dir",type=Path,default=Path("model-sample"))
    p.add_argument("--projection",choices=("gate_proj","up_proj","down_proj"),required=True)
    p.add_argument("--rank-out",type=int,required=True); p.add_argument("--rank-in",type=int,required=True)
    p.add_argument("--residual-density",type=float,required=True)
    p.add_argument("--repeats",type=int,default=5); p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--activation-dir",type=Path,default=None)
    p.add_argument("--output-local",type=int,default=16); p.add_argument("--input-local",type=int,default=16)
    a=p.parse_args()
    manifest=json.loads((a.sample_dir/"manifest.json").read_text(encoding="utf-8"))
    with np.load(a.sample_dir/"smollm2_mlp_layer15.npz") as data:
        weight=np.asarray(data[a.projection],dtype=np.float32)
    activation_inputs=None; activation_sha256=""
    if a.activation_dir is not None:
        activation_inputs,activation_manifest=load_projection_activations(
            a.activation_dir,a.projection,weight.shape[1],
            expected_model_revision=manifest["model_revision"],
            expected_model_file_sha256=manifest["model_file_sha256"])
        activation_sha256=activation_manifest["activation_file_sha256"]
    result=run_case(weight,manifest["model_id"],manifest["model_revision"],manifest["model_file_sha256"],
        manifest["layer_index"],a.projection,a.rank_out,a.rank_in,a.residual_density,
        repeats=a.repeats,batch_size=a.batch_size,output_local=a.output_local,input_local=a.input_local,
        activation_inputs=activation_inputs,activation_data_sha256=activation_sha256)
    print(json.dumps(asdict(result),sort_keys=True))

if __name__=="__main__":
    main()
