# EXO Linux x86_64 and ARM64 single-worker qualification

Status: workflow added; results pending.

## Purpose

Avoid depending exclusively on scarce/slow-to-acquire Apple Silicon macOS runners. Run the same single-node EXO inference qualification independently on standard Ubuntu x86_64 and ARM64 GitHub-hosted runners.

## Matrix

- x86_64: `ubuntu-24.04`
- ARM64: `ubuntu-24.04-arm`

Each job records CPU, memory, kernel, disk and exact EXO revision, installs the Linux CPU backend (`mlx-cpu`), starts an isolated EXO process and requests the same small Qwen3 0.6B 4-bit model.

## Acceptance

A worker only passes when it:
1. Starts EXO and exposes its local API.
2. Registers the model and receives a valid placement.
3. Reaches model-ready state.
4. Produces non-empty generated assistant text.
5. Completes three streamed generation measurements and records completion-token count, time-to-first-token, elapsed generation time, tokens/sec and median tokens/sec.

The reported token rate is measured over the streamed completion interval. Token counts use API usage when supplied, otherwise the model's Hugging Face tokenizer. These are single-node CPU results, not distributed inference.

## Boundaries

- The two architectures run independently; no cluster membership or cross-runner networking is claimed.
- Do not scale EXO across nodes until at least one architecture passes the real-inference gate and MatrixFlow routed peer connectivity is separately demonstrated.
- Existing Apple Silicon qualification remains intact for later comparison.
- All changes remain on `matrixflow-exo-apple-silicon-matrixflow-router-v1`; `main` is untouched.
