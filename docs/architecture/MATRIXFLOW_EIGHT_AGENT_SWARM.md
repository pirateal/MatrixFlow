# MatrixFlow eight-agent CPU swarm experiment

Branch: `matrixflow-project-assistant-v1`

## Design

The qualification workflow launches eight independent GitHub-hosted Ubuntu 24.04 jobs concurrently. Each job installs Ollama, disables GPU visibility, pulls one distinct small model, warms it, and runs a specialist prompt. Roles cover architecture, performance, Python implementation, distributed systems, security, QA, UI, and independent criticism.

Each worker uploads a JSON result containing its model, role, latency, token counts, reported generation rate, and response. A final job collects the artifacts and creates `SWARM_REPORT.md`.

This is an initial parallel swarm benchmark. The eight models are independent and do not exchange intermediate messages during generation. It measures multi-runner concurrency, model suitability, and aggregate task throughput. It does not claim eightfold speedup for one sequential answer. A later coordinator stage can route follow-up questions between agents and ask a synthesizer model to reconcile disagreements.

## Models and execution

The initial matrix uses eight modest Ollama models to keep CPU RAM and download costs bounded. Each model runs on its own hosted runner, with Ollama parallelism set to one. CUDA, ROCm and HIP visibility are disabled. A model pull or inference failure is recorded as a failed matrix worker; the aggregate report records how many result artifacts were actually produced.

## Streaming terminal

On Windows, install Ollama and Python, then double-click `experiments/agent_assistant/run_terminal.bat`. It starts Ollama if needed, pulls the default `deepseek-coder:1.3b` model, and opens the terminal. Set `MATRIXFLOW_MODEL` before launch to select another model. On Linux/macOS, run:

```bash
python experiments/agent_assistant/terminal.py --model deepseek-coder:1.3b
```

The terminal streams tokens as they arrive and reports time-to-first-token, total latency, token count and the server-reported generation rate. Commands are limited to `/model TAG`, `/clear`, `/help`, and `/quit`. The measured fast coding model reached about 33 tokens/s on the hosted CPU runner; `/model qwen2.5-coder:3b` selects the larger, slower model when you want to compare quality. It is an agent conversation terminal, not an operating-system shell; it does not execute arbitrary commands.

## Qualification limits

- Eight independent hosted jobs are requested concurrently; actual scheduling depends on GitHub Actions concurrency availability.
- The initial benchmark has one request per model and is a comparison, not a statistically robust performance ranking.
- Per-runner token rates must not be added and described as a single-response token rate.
- The existing public dashboard remains a no-login demonstration. Do not enter secrets or private source code.
- No changes are made to `main`.
