# MatrixFlow CPU runtime comparison

This experiment compares upstream `llama.cpp` with `ik_llama.cpp` on identical GitHub-hosted Ubuntu x86-64 and ARM64 runner classes.

## Controlled inputs

- Model: Qwen2.5-0.5B-Instruct Q4_K_M
- Hugging Face revision: `21ef230`
- SHA-256: `6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653`
- Prompt processing: 128 tokens
- Generation: 64 tokens
- Threads: 2
- Repetitions: 5
- CPU-only, native build, OpenMP disabled
- Both engines run sequentially on the same runner with the same model file.

Pinned source revisions:
- upstream llama.cpp: `2836c22f36f803f83b7bf6804f52f3d8ace96562`
- ik_llama.cpp: `f68c64b7e967d54e85968103ca7fdd1f4884aed2`

## Results

Workflow run: [53088615334](https://github.com/pirateal/MatrixFlow/actions/runs/53088615334). Both architecture jobs built both engines, verified the same model SHA-256, completed five-repetition benchmark runs, and uploaded raw outputs and runner metadata.

| Runner | Engine | pp128 tokens/s | tg64 tokens/s |
|---|---|---:|---:|
| Ubuntu x86-64 | upstream llama.cpp | 270.90 ± 0.46 | 58.29 ± 0.24 |
| Ubuntu x86-64 | ik_llama.cpp | 583.24 ± 11.46 | 75.03 ± 0.39 |
| Ubuntu ARM64 | upstream llama.cpp | 77.48 ± 0.04 | 45.44 ± 0.37 |
| Ubuntu ARM64 | ik_llama.cpp | 229.27 ± 0.16 | 38.98 ± 0.13 |

Within-runner ratios (ik_llama.cpp / upstream):
- x86-64: 2.15x prompt processing; 1.29x token generation.
- ARM64: 2.96x prompt processing; 0.86x token generation.

Do not compare absolute x86-64 and ARM64 throughput as if the runner hardware were equivalent. The x86-64 runner reports an AMD EPYC 9V74 virtualized CPU with 4 logical CPUs (2 cores exposed), AVX2 and AVX-512 features, and 32 MiB L3. The ARM64 runner reports Neoverse-N2 with 4 cores, SVE/SVE2 and i8mm, and 128 MiB L3.

## Interpretation and caveats

- The corrected workflow completed successfully on both architectures. The earlier missing `llama-bench` target issue is resolved.
- ik_llama.cpp delivered a large prompt-processing gain on both runners in this particular configuration.
- Decode results are architecture-dependent: ik_llama.cpp improved x86-64 decode by about 29%, but was about 14% slower on ARM64.
- Prompt-processing and decode must remain separate metrics; do not collapse them into a single score.
- Five repetitions and the reported standard deviations describe repeatability within these jobs, not cross-runner or cross-day variance.
- These are benchmark results for pinned runtime revisions, one small Q4_K_M model, two threads, and short fixed workloads. They do not prove that every model, quantization, context length, or CPU benefits.
- The runner is virtualized. Reported ISA flags are visible to the guest; they do not establish the exact physical host SKU or sustained frequency.
- This is a runtime comparison, not a MatrixFlow kernel speedup claim. No upstream code is copied into MatrixFlow by this experiment.

## Next engineering implications

1. Inspect the ik_llama.cpp prompt-processing kernels and packing/repacking path responsible for the observed pp gains.
2. Isolate ARM decode regression; test KleidiAI and relevant NEON/SVE/i8mm dispatch paths with explicit build/runtime evidence.
3. Repeat with longer contexts and additional model quantization mixes before selecting reusable kernels.
4. Compare CPU time, cycles/instructions where available, memory bandwidth, and energy only where trustworthy counters exist.
5. Keep any MatrixFlow adaptation behind correctness tests and compare against the same mathematical operation, including packing and conversion costs.
