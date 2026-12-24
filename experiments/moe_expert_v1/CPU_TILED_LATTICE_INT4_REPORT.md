# CPU Experiment: Tiled Low-Rank Lattice + Packed INT4 Residual

**Date:** 2026-12-24  
**Branch:** `mf-npu/olmoe-expert-v1`  
**Backend:** NumPy CPU, no GPU  
**Machine:** isolated Linux x86-64 execution host, not the user's Windows PC.

## Hypothesis

Partition a matrix into local tiles. Each tile stores FP16 low-rank factors and a packed signed INT4 residual:

```
W_tile ≈ (U_r · S_r) V_rᵀ + scale · unpack(INT4_residual)
```

The residual is retained but quantized, so this representation is approximate/lossy, not lossless.

## Method

- Deterministic synthetic matrices: 128×128, 256×256 and 512×512.
- Dense random component plus injected rank-6 global component.
- Tile size 32×32; local SVD ranks 4, 8 and 16.
- FP16 factors, signed INT4 residual, one FP32 scale per tile.
- Compared dense FP32 matrix-vector multiplication with the tiled representation.
- Verified signed INT4 packing/unpacking, including odd vector lengths.

## Results

| N | Rank | Storage / dense FP32 | Relative L2 output error |
|---:|---:|---:|---:|
| 128 | 4 | 25.1% | 12.61% |
| 256 | 4 | 25.1% | 11.03% |
| 512 | 4 | 25.1% | 10.25% |
| 128 | 8 | 37.6% | 9.90% |
| 256 | 8 | 37.6% | 7.94% |
| 512 | 8 | 37.6% | 8.28% |
| 128 | 16 | 62.6% | 4.91% |
| 256 | 16 | 62.6% | 4.66% |
| 512 | 16 | 62.6% | 4.34% |

## Interpretation

1. Estimated storage ranges from 25.1% of dense FP32 (rank 4) to 62.6% (rank 16), excluding Python object/allocator overhead.
2. Rank 16 has the lowest measured output error (about 4.3–4.9%); rank 4 is about 10.3–12.6%.
3. The tiled Python/NumPy implementation is substantially slower than dense NumPy matvec. **No speedup is demonstrated.** Python tile loops and repeated residual unpacking dominate.
4. INT4 residual quantization is lossy. A lossless mode would need an exact residual representation and bit-for-bit verification.

## Engineering conclusion

This supports further investigation of storage/accuracy trade-offs, not a performance claim. Next: contiguous tile metadata, pre-unpack residuals once, batch tile operations, and test a vectorized CPU kernel. Compare against a dense baseline with matching dtype and threading.

## Reproduction

```bash
python cpu_tiled_lattice_int4.py --sizes 128,256,512 --tile 32 --rank 8
```

Change `--rank` to 4 or 16 for the other configurations. NumPy is the only third-party dependency.

## Limits

- Synthetic matrices only; no Hugging Face model weights were downloaded or evaluated.
- One deterministic input vector per matrix is used for reported output error.
- Storage estimates exclude Python object overhead and allocator fragmentation.
- Timings are host-specific and include Python-level tile loops.
- This run used the assistant's isolated CPU execution environment, not the user's local computer.
