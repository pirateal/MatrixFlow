"""Measure low-rank structure along the expert axis of real MoE weight banks.

For each projection, model W[e,:,:] = mean_W + sum_r A[e,r] * B[r,:,:].
This is deliberately different from shared row/column MCLP bases: it asks
whether experts are related as points in a low-dimensional expert subspace.
All reported activations/routes are seeded probes, not model traces.
"""
from __future__ import annotations
import argparse, json, statistics, time
from pathlib import Path
import numpy as np
import torch
from analyze_real_moe_checkpoint import discover_expert_keys

def relative_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    return float((torch.linalg.vector_norm(reference-candidate) /
                  torch.linalg.vector_norm(reference).clamp_min(1e-12)).item())

def factor_expert_axis(bank: torch.Tensor, rank: int):
    experts = bank.shape[0]
    if not 1 <= rank < experts:
        raise ValueError("rank must be between 1 and experts-1 for centered expert variation")
    flat = bank.float().reshape(experts, -1)
    mean = flat.mean(dim=0)
    centered = flat - mean
    gram = centered @ centered.T
    values, vectors = torch.linalg.eigh((gram + gram.T) * 0.5)
    order = torch.argsort(values, descending=True)[:rank]
    singular = values[order].clamp_min(0).sqrt()
    u = vectors[:, order]
    basis = (u.T @ centered) / singular.clamp_min(1e-12).unsqueeze(1)
    coefficients = u * singular.unsqueeze(0)
    mean16, coeff16, basis16 = mean.to(torch.float16), coefficients.to(torch.float16), basis.to(torch.float16)
    reconstructed = mean16.float().unsqueeze(0) + coeff16.float() @ basis16.float()
    return reconstructed.reshape_as(bank), mean16, coeff16, basis16

def expert_axis_routed_forward(inputs, expert_indices, routing_weights, mean16, coefficients16, basis16, out_features, in_features):
    """Apply expert-axis factors directly without reconstructing expert matrices."""
    mean = mean16.float().reshape(out_features, in_features)
    base = inputs @ mean.T
    if coefficients16.shape[1] == 0:
        per_expert = base.unsqueeze(1).expand(-1, expert_indices.shape[1], -1)
    else:
        basis = basis16.float().reshape(coefficients16.shape[1], out_features, in_features)
        latent = torch.einsum("bi,roi->bro", inputs, basis)
        selected_coefficients = coefficients16.float()[expert_indices]
        per_expert = base.unsqueeze(1) + torch.einsum("bkr,bro->bko", selected_coefficients, latent)
    return (per_expert * routing_weights.unsqueeze(-1)).sum(dim=1)


def dense_routed_forward(inputs, expert_indices, routing_weights, bank):
    """Grouped-expert dense reference matching sparse MoE dispatch semantics."""
    output = inputs.new_zeros((inputs.shape[0], bank.shape[1]))
    for expert_id in range(bank.shape[0]):
        token_ids, slots = torch.where(expert_indices == expert_id)
        if token_ids.numel() == 0:
            continue
        projected = inputs[token_ids] @ bank[expert_id].T
        contribution = projected * routing_weights[token_ids, slots].unsqueeze(-1)
        output.index_add_(0, token_ids, contribution)
    return output

def run(args):
    entries = discover_expert_keys(args.checkpoint)
    selected = sorted([e for e in entries if e["layer"] == args.layer and e["projection"] == args.projection], key=lambda e:e["expert"])[:args.max_experts]
    if len(selected) < 2: raise RuntimeError("expert-axis analysis requires at least two experts")
    from safetensors import safe_open
    with safe_open(args.checkpoint, framework="np") as handle:
        arrays = [np.asarray(handle.get_tensor(item["key"]), dtype=np.float32) for item in selected]
    if len({a.shape for a in arrays}) != 1: raise ValueError("expert projection shapes differ")
    bank = torch.from_numpy(np.stack(arrays)); experts,out_features,in_features = bank.shape
    flat = bank.reshape(experts,-1); centered = flat-flat.mean(dim=0,keepdim=True)
    normalized = torch.nn.functional.normalize(centered,dim=1)
    similarity = normalized @ normalized.T
    norms = torch.linalg.vector_norm(centered,dim=1).clamp_min(1e-12)
    max_rank = experts - 1
    ranks = sorted({0, *[r for r in (1, 2, 4, 6, max_rank) if r <= max_rank]})
    rng=np.random.default_rng(args.seed)
    if args.trace:
        trace=np.load(args.trace)
        prompt_ids=np.asarray(trace["prompt_ids"],dtype=np.int64)
        prompt_mask=(prompt_ids>=args.trace_prompt_min)
        if args.trace_prompt_max is not None:
            prompt_mask &= prompt_ids<args.trace_prompt_max
        chosen=np.flatnonzero(prompt_mask)[:args.trace_tokens]
        x=torch.from_numpy(np.asarray(trace["activations"][chosen],dtype=np.float32))
        indices=torch.from_numpy(np.asarray(trace["expert_indices"][chosen],dtype=np.int64))
        route=torch.from_numpy(np.asarray(trace["routing_weights"][chosen],dtype=np.float32))
        if x.shape[0] == 0:
            raise ValueError("trace prompt filter selected no tokens")
        if x.ndim!=2 or x.shape[1]!=in_features or indices.shape!=(x.shape[0],args.top_k) or route.shape!=indices.shape:
            raise ValueError("trace shapes do not match checkpoint expert bank and top-k")
        activation_source=f"captured TinyMoE layer inputs from prompt IDs {args.trace_prompt_min} to {args.trace_prompt_max}; actual model forward pass"
        routing_source="actual TinyMoE router top-k decisions and normalized weights"
    else:
        x=torch.from_numpy(rng.normal(size=(args.batch,in_features)).astype(np.float32))
        indices=torch.from_numpy(np.stack([rng.choice(experts,size=args.top_k,replace=False) for _ in range(args.batch)]).astype(np.int64))
        route=torch.from_numpy(rng.random((args.batch,args.top_k)).astype(np.float32)); route/=route.sum(dim=1,keepdim=True)
        activation_source="seeded Gaussian probes; not model-captured hidden states"
        routing_source="seeded random top-k indices and normalized weights"
    dense_out=dense_routed_forward(x,indices,route,bank)
    cases=[]
    for rank in ranks:
        start=time.perf_counter()
        if rank==0:
            mean16=bank.mean(dim=0).to(torch.float16); coeff16=torch.empty((experts,0),dtype=torch.float16); basis16=torch.empty((0,out_features*in_features),dtype=torch.float16)
            reconstructed=mean16.float().unsqueeze(0).expand_as(bank)
        else: reconstructed,mean16,coeff16,basis16=factor_expert_axis(bank,rank)
        fit_ms=(time.perf_counter()-start)*1000
        storage=mean16.numel()*2+coeff16.numel()*2+basis16.numel()*2
        weight_error=relative_error(bank,reconstructed)
        routed=expert_axis_routed_forward(x,indices,route,mean16,coeff16,basis16,out_features,in_features)
        output_error=relative_error(dense_out,routed)
        reconstructed_routed=dense_routed_forward(x,indices,route,reconstructed)
        direct_error=relative_error(reconstructed_routed,routed)
        dense_times=[]; factor_times=[]
        for _ in range(args.repeats):
            t=time.perf_counter(); dense_routed_forward(x,indices,route,bank); dense_times.append((time.perf_counter()-t)*1000)
            t=time.perf_counter(); expert_axis_routed_forward(x,indices,route,mean16,coeff16,basis16,out_features,in_features); factor_times.append((time.perf_counter()-t)*1000)
        cases.append({"rank":rank,"fit_ms":fit_ms,"storage_bytes":storage,"dense_fp16_bytes":bank.numel()*2,"storage_ratio_vs_fp16":bank.numel()*2/max(storage,1),"weight_relative_error":weight_error,"routed_output_relative_error":output_error,"direct_vs_reconstructed_output_relative_error":direct_error,"dense_median_ms":statistics.median(dense_times),"factorized_routed_median_ms":statistics.median(factor_times)})
    return {"experiment":"Real TinyMoE expert-axis low-rank analysis","checkpoint":str(Path(args.checkpoint).resolve()),"layer":args.layer,"projection":args.projection,"expert_ids":[i["expert"] for i in selected],"shape_expert_out_in":list(bank.shape),"centered_expert_pairwise_cosine":similarity.tolist(),"centered_expert_norms":norms.tolist(),"rank_cases":cases,"activation_source":activation_source,"routing_source":routing_source,"warning":"Probe-based projection comparison only; not task-quality validation or a fused SIMD/CUDA kernel benchmark."}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--checkpoint",required=True); p.add_argument("--layer",type=int,default=0); p.add_argument("--projection",choices=["w1","w2","w3"],default="w1"); p.add_argument("--max-experts",type=int,default=8); p.add_argument("--batch",type=int,default=16); p.add_argument("--top-k",type=int,default=2); p.add_argument("--repeats",type=int,default=5); p.add_argument("--seed",type=int,default=20261224); p.add_argument("--threads",type=int,default=2); p.add_argument("--trace",default=None,help="NPZ captured by capture_tinymoe_router_trace.py"); p.add_argument("--trace-tokens",type=int,default=128); p.add_argument("--trace-prompt-min",type=int,default=0); p.add_argument("--trace-prompt-max",type=int,default=None); p.add_argument("--output",default="real_tinymoe_expert_axis_report.json")
    a=p.parse_args()
    if a.max_experts<2 or a.top_k<1 or a.top_k>a.max_experts or a.threads<1 or a.trace_tokens<1 or a.trace_prompt_min<0 or (a.trace_prompt_max is not None and a.trace_prompt_max<=a.trace_prompt_min): p.error("invalid expert, top-k or thread count")
    torch.set_num_threads(a.threads); result=run(a); rendered=json.dumps(result,indent=2); print(rendered); Path(a.output).write_text(rendered+"\n",encoding="utf-8")
if __name__=="__main__": main()
