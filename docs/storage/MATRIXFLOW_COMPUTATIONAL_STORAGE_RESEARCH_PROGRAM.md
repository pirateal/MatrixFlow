# MatrixFlow Computational Storage Research Program

Status: active research programme. All experiments are isolated on `matrixflow-mfvol2-tiled-controller-v1`; no changes are merged to `main`.

## Mission

Build a live, distributed computational-storage lattice in which data can be represented, transformed, encoded, placed, recovered and verified through cooperating MatrixFlow controllers and storage nodes.

A logical block is not tied to one physical representation. A controller may choose raw bytes, formula/seed reconstruction, sparse residuals, adaptive tiles, reversible transforms plus entropy coding, deduplicated references, or distributed parity. Every representation must carry enough bounded metadata to reconstruct the original bytes exactly.

The system is not allowed to claim that arbitrary random data can be compressed below its information content. Raw storage is a mandatory fallback. Compression, redundancy, availability, repair bandwidth, CPU cost, memory footprint, network cost and recovery time are measured separately.

## Existing validated foundation

- MFVOL2 v2 append-only volume, generations, checksums, commit trailers, scanning, torn-tail recovery and navigation.
- Stage 2 bounded formula/seed plus sparse XOR residual codec.
- Stage 3A adaptive tile selection and Stage 3B serialized MFT3 tiled records.
- Stage 3C controller integration using additive record kind 3.
- Stage 4 integer neural-lattice predictor experiment.
- Stage 4 corrected workflow run #41 passed x86-64, ARM64 and cross-architecture exact comparison.
- Stage 4's hand-specified integer predictor is not a trained neural network. Its first benchmark is synthetic and intentionally matches its own recurrence; held-out tests are required.

## Research vocabulary: winds

For this programme, a **wind** means one reversible transform applied to a block or tile before entropy coding.

- Single wind: one transform.
- Double wind: an ordered composition of two transforms.
- Triple wind: an ordered composition of three transforms.

The transform chain is stored as bounded registry IDs, never arbitrary code. Decoder applies exact inverse transforms in reverse order. A candidate is accepted only when total bytes, including chain metadata and entropy-coder framing, are smaller than raw. The search is limited and deterministic; it must not become an unbounded combinatorial search.

Stage 5 begins with these integer transforms:
1. byte delta modulo 256;
2. causal XOR difference;
3. byte-lane transpose (shuffle);
4. byte reversal;
5. causal FP4-inspired integer lattice prediction residual.

The first search enumerates ordered chains of one, two and three distinct transforms per 4 KiB tile, including bit-plane transpose, then compares against raw and direct zlib. This is a research baseline, not yet a production codec. The phrase "double/triple wind" does not imply repeated information gain: transforms may be redundant or harmful, so measurements decide.

## Research tracks

### A. Reversible mathematical transforms

- GF(2) linear maps, XOR networks, bit-plane and byte-plane transposes.
- Z16 modular transforms and bounded integer coupling layers.
- Reversible 2D, 3D and six-coordinate lattice transforms.
- FP4 truth-table and small Boolean circuit predictors.
- Transform composition search with inverse proofs and exact exhaustive tests on small domains.
- Measure transform cost, cache locality, residual entropy and metadata overhead.

### B. Neural and statistical prediction

- Fixed integer predictors as reproducible baselines.
- Trained integer-only predictors with frozen, versioned weights.
- Integer Discrete Flow / invertible coupling ideas.
- Context models, finite-state models and probabilistic circuits.
- rANS/ANS and arithmetic coding using deterministic integer probability tables.
- Held-out data, model size accounting, decoder-only deployment, and exact reconstruction.

A predictor is not the source of truth. The original data is represented by an exact residual relative to the prediction. Model IDs, weights, arithmetic, probability tables and versions must be identical or unambiguously specified for every decoder.

### C. Data geometry and tiling

- Fixed 4 KiB tiles, variable-size tiles and content-defined chunk boundaries.
- 2D/3D/6D logical coordinate mappings.
- Neighbour-aware predictors across tile boundaries with explicit dependency records.
- Mixed-content blocks and tile-level model selection.
- Compare local tiles against whole-block transforms and multi-resolution layouts.

### D. Deduplication and shared structure

- Exact content hashes and content-defined chunking.
- Repeated-block and repeated-tile detection.
- Shared formula seeds, dictionaries and immutable model registries.
- Reference counting, garbage collection and safe generation retention.
- Collision-safe verification: hashes locate candidates; byte equality or strong integrity checks establish correctness.

### E. Distributed redundancy and repair

- Replication baseline.
- XOR parity and Reed-Solomon erasure coding.
- Local repair groups and topology-aware placement.
- Network coding / regenerating-code concepts for reducing repair traffic.
- Failure injection: node loss, stale metadata, interrupted transfer, controller loss and network partition.
- Compare storage overhead, repair bandwidth, recovery latency and number of surviving nodes required.

### F. Live storage network lattice

A logical storage controller coordinates a set of authenticated MatrixFlow storage nodes.

Each node advertises:
- stable node identity and architecture;
- available capacity and reserved capacity;
- CPU/cache topology and measured codec throughput;
- network reachability, bandwidth and latency;
- supported codec/model/transform registry versions;
- current health, durable-write status and replication/parity roles.

Controller responsibilities:
- block catalogue and generation history;
- logical-to-physical placement map;
- representation selection and policy;
- authenticated writes, reads, replication and repair;
- checksummed manifests and durable journals;
- node discovery, heartbeats, route registration and reconnect;
- controller failover and metadata recovery.

Nodes exchange data through the existing authenticated MatrixFlow networking work. Use direct peer transfer where available and controller relay as fallback. Never assume a hosted runner is persistent storage. GitHub runners are experimental workers only; durable node storage must be separately provisioned.

### G. Controller and policy research

Build a bounded policy engine that chooses among representations using a cost vector:

`C = (stored_bytes, encode_ns, decode_ns, cpu_ns, cache_misses, memory_bytes, network_bytes, repair_cost, risk)`

First establish hard correctness and resource limits. Then test weighted policies, Pareto selection and workload-specific policies. A compression ratio alone must never decide placement.

## Benchmark corpus and controls

Use identical deterministic corpora on x86-64 and ARM64:
- formula-generated lattices;
- sparse modifications at multiple densities;
- deterministic random/incompressible bytes;
- constant and periodic patterns;
- mixed tiles;
- Mandelbrot/Julia and other fractal outputs;
- lossless image and scientific-array tiles;
- text, source, configuration and structured logs;
- real machine-generated traces where legally available.

Split learned-model corpora into training, validation and held-out test sets. Never train and test on the same generated recurrence. Record corpus hashes and generator versions.

Mandatory baselines:
- raw bytes;
- direct zlib and available system codecs;
- current MFVOL2 formula/seed/residual;
- Stage 3B/3C adaptive tiles;
- Stage 4 integer predictor;
- Stage 5 one-, two- and three-wind transform search.

Report exact physical bytes including descriptors, indexes, model/dictionary amortization, framing, parity and replication. Also report throughput, latency percentiles, CPU time, memory, cache behaviour and network traffic.

## Stage 5: double-/triple-wind experiment

Files:
- `experiments/reversible_storage/mfvol2_wind_search.py`
- `experiments/reversible_storage/compare_mfvol2_wind.py`

The runner workflow executes the same 256 KiB corpus on x86-64 and ARM64, tile by tile. It tests raw, direct entropy coding and ordered one/two/three-transform chains. Every selected chain is inverse-decoded and compared byte-for-byte. The comparator requires identical choices, sizes and hashes across architectures.

This experiment answers whether compositions of reversible transforms expose more regularity than one transform alone. It does not yet test a trained model, ANS, cross-block dependencies or distributed placement.

## Stage gates

1. **Research baselines:** exact, reproducible x86/ARM benchmark harness.
2. **Transform library:** bounded registry, inverse tests, exhaustive small-domain proofs.
3. **Multi-wind codec:** serialized chain IDs, per-tile fallback, corruption rejection.
4. **Statistical coding:** deterministic rANS/ANS and integer context models.
5. **Neural lattice:** trained integer model, held-out gains, model registry.
6. **Unified controller:** choose raw/formula/tiled/wind/neural/dedup representations.
7. **Redundancy layer:** parity/replication and verified repair.
8. **Live network lattice:** authenticated multi-node reads/writes, discovery, placement, failover and recovery.
9. **Long-duration trial:** node churn, workload replay, integrity audits and operational reports.

Each gate must pass tests before its format or API is treated as stable. Keep experimental record types versioned and additive. Do not silently reinterpret MFVOL1/MFVOL2 records. Do not merge to `main` without explicit approval.

## Research references

- Integer Discrete Flows and Lossless Compression (NeurIPS 2019): https://arxiv.org/abs/1905.07376
- Fast Lossless Neural Compression with Integer-Only Discrete Flows (ICML 2022): https://proceedings.mlr.press/v162/wang22a.html
- IDF++ (ICLR 2021): https://research.google/pubs/idf-analyzing-and-improving-integer-discrete-flows-for-lossless-compression/
- Lossless Compression with Probabilistic Circuits (2021): https://arxiv.org/abs/2111.11632
- Network Coding for Distributed Storage Systems (IEEE TIT 2010): https://arxiv.org/abs/0803.0632
- FastCDC (IEEE TPDS 2020): https://ieeexplore.ieee.org/abstract/document/9055082/
- Zstandard format, including FSE/ANS: https://www.rfc-editor.org/rfc/rfc8878
- Blosc2 filters and multidimensional binary data: https://blosc.org/c-blosc2/c-blosc2.html

## Current status

- Stage 4 corrected workflow run #41 passed all three jobs.
- Stage 5 double-/triple-wind implementation and workflow integration committed to the research branch.
- Stage 5 cross-architecture result is pending the next Actions run.
- No production controller or persistent network storage format has been changed by Stage 5.
