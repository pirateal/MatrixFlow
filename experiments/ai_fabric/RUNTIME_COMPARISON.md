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

The workflow records actual runner CPU/cache metadata and uploads both raw benchmark outputs. This is a runtime-level comparison, not a MatrixFlow kernel speedup claim. Results are only directly comparable within the same runner architecture and job. The two codebases have diverged, so a result is evidence about these pinned runtime revisions, not proof that every model or quantization benefits equally.

## Interpretation

Report prompt processing (pp128) and token generation (tg64) separately. Do not combine them into one score. Check benchmark output and model hash before accepting a result. If one engine fails to build or load the model, report that as an incompatibility rather than silently comparing different configurations.

This is the next gate before deciding whether to reuse an upstream kernel/layout in MatrixFlow. No upstream code is copied into MatrixFlow by this experiment.
