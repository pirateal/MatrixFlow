# MatrixFlow AI Workstation — GitHub Runner Demo

This experiment turns one GitHub-hosted Ubuntu Actions runner into a temporary, browser-accessible workstation for MatrixFlow exploration.

## What the page exposes

- Live CPU, RAM, disk, process, kernel, Python and network telemetry.
- A terminal-style console with a strict command allowlist.
- Bounded CPU, disk, outbound-network and 32×32 INT4-range matrix reference tests.
- A restricted arithmetic evaluator: numeric constants, parentheses and basic arithmetic operators only.
- Read-only previews of a small set of explicitly named workspace files.
- A notes scratchpad stored in the visitor's browser, not on the runner.

## Launch

Run **MatrixFlow AI Workstation** from the Actions tab or push a change under `experiments/ai-workstation/` on branch `matrixflow-ai-workstation-demo`.

The workflow starts the HTTP service on port 8000 and exposes it through a Cloudflare Quick Tunnel. The temporary URL is written to the GitHub Actions run summary. It remains available only while that runner job is active.

## Safety boundary

This is intentionally not a general-purpose public shell:

- No arbitrary shell or Python execution.
- No file upload, server-side file editing, environment-variable access, or secret display.
- Terminal commands map to fixed, bounded server functions.
- File browsing is limited to a fixed server-side allowlist and is read-only.
- The calculator parses an arithmetic-only Python AST; it does not call `eval` or execute Python statements.
- The disk diagnostic writes a small temporary file and removes it.

Do not add unrestricted command execution to a public tunnel. A future interactive development environment should use authenticated access, per-user isolation, explicit quotas, and a separate disposable sandbox.

## What this proves — and what it does not

A successful run demonstrates that one GitHub-hosted Linux runner can serve a small web application, report its actual allocated resources, and execute bounded CPU-side experiments accessible from an external browser.

It does **not** provide an always-on server, guaranteed hardware allocation, persistent runner storage, a GPU, or an installed language model. GitHub-hosted runners are ephemeral; their available resources and runtime depend on GitHub's service and the selected runner image.

## Suggested next engineering step

Use the telemetry and matrix reference workload as a baseline, then add a reproducible MatrixFlow CPU kernel benchmark with input sizes, checksums, warm-up policy, repeat counts, and measured throughput. Keep model inference and arbitrary development commands behind an authenticated, isolated execution service.
