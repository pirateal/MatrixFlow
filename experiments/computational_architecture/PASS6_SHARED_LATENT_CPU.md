# Pass 6 — Fused Shared-Latent CPU Projection

## Hypothesis

When several output heads are generated from a common latent basis, compute the input projection once and reuse the latent vector across heads:

```text
Dense heads:       y[h] = W[h] x
Shared structure:  z    = B x
                   y[h] = A[h] z
                   W[h] = A[h] B
```

This is exact for weight banks constructed as `W[h] = A[h] B`. It is not an exact replacement for arbitrary unrelated dense matrices.

## Implementation

- `shared_latent_cpu.cpp` materialises dense W before timing.
- Dense and factorised paths receive the same inputs and are compared element by element.
- Shared path computes z once per batch item, then fans it out to all heads.
- Timings include all projection work but exclude one-time dense weight materialisation.
- The test uses a small smoke shape; CI also runs a larger default shape.
- Both paths use FP32 and compiler optimisation; this is a CPU reference experiment, not a hand-tuned AVX kernel.

## Accounting

For batch B, heads H, output width O, input width I, and latent rank R:

```text
Dense MACs       = B H O I
Shared MACs      = B (R I + H O R)
Dense weight     = H O I values
Factor storage   = R I + H O R values
```

The shared representation reduces arithmetic/storage only when R is sufficiently smaller than I and the dense head bank truly shares the basis. It may still lose in wall-clock time due to access patterns, compiler behaviour, and small-workload overhead.

## Run

```bash
python experiments/computational_architecture/test_shared_latent_cpu.py
c++ -O3 -std=c++17 experiments/computational_architecture/shared_latent_cpu.cpp -o shared_latent_cpu
./shared_latent_cpu --repeats 11
```

## Initial GitHub CPU result

The first default-shape run (B=16, H=8, O=128, I=256, R=16) produced:

- Dense MACs: 4,194,304; shared-latent MACs: 327,680 (12.8× reduction).
- Dense weight bank: 1,048,576 bytes; factors: 81,920 bytes (12.8× reduction).
- Maximum absolute output error: 0.0000381.
- Dense median: 3.114 ms; shared-latent median: 0.121 ms; measured ratio: 25.84×.

This is one constructed shared-basis workload on a GitHub runner. It is a strong signal for this structure, not a general speed claim for arbitrary model weights. The dense bank is pre-materialised before timing, as it would be after model loading; materialisation is not charged to per-inference latency.

## Limits and next steps

The current kernel is deliberately simple and single-threaded. It does not yet tile batches, pack INT4, or measure hardware counters. CI now sweeps batch sizes 1, 16 and 64 to test whether reuse holds across inference batch regimes. Next, test quantised latent factors with explicit scale/zero-point semantics. Preserve a dense exact reference and report quality error separately from speed.
