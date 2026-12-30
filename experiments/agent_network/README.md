# Local CPU agent demo

This is the first runnable, single-node MatrixFlow agent proof. It connects a
local llama.cpp server to a MatrixFlow worker and exposes exactly one tool:
`system.inspect` (read-only CPU/runtime metadata).

## 1. Start the model server

Build/install llama.cpp and obtain a compatible Qwen3 GGUF model. Start the
server with the model's chat template enabled:

```bash
llama-server -m /path/to/qwen3-worker-q4_k_m.gguf --host 127.0.0.1 --port 8080 --jinja
```

The filename above is a placeholder: use the actual GGUF file you downloaded.
Start with a model that fits the host's RAM and CPU budget. CPU-only inference
is supported; no CUDA or GPU is required.

## 2. Run the MatrixFlow demo

From the repository root:

```bash
PYTHONPATH=experiments/agent_network python experiments/agent_network/run_local_demo.py "Inspect this worker and summarize its CPU and runtime."
```

On Windows Command Prompt:

```bat
set PYTHONPATH=experiments\agent_network
python experiments\agent_network\run_local_demo.py "Inspect this worker and summarize its CPU and runtime."
```

Optional endpoint override:

```bash
MATRIXFLOW_LLM_ENDPOINT=http://127.0.0.1:8080
```

Or pass `--endpoint http://127.0.0.1:8080`.

## 3. What happens

1. The CLI sends the user prompt to the OpenAI-compatible chat endpoint.
2. The model may propose the registered `system.inspect` tool.
3. MatrixFlow validates the tool name and argument schema.
4. The dispatcher checks its explicit capability grant.
5. The worker applies its permission policy and calls the bounded inspection
   executor.
6. The structured result is returned to the model for a natural-language reply.

The orchestrator permits at most three tool rounds, two calls per round, and
32 KiB per tool result. It does not expose arbitrary shell commands, Python
execution, filesystem access, or network tools.

## 4. Run the token speed benchmark

With llama.cpp serving the model on localhost:8080, run this from the repository
root:

```bash
PYTHONPATH=experiments/agent_network python experiments/agent_network/token_speed_test.py --warmup 1 --iterations 3 --max-tokens 128
```

On Windows Command Prompt:

```bat
set PYTHONPATH=experiments\agent_network
python experiments\agent_network\token_speed_test.py --warmup 1 --iterations 3 --max-tokens 128
```

The benchmark excludes warm-up, makes three measured requests by default, and
reports aggregate prompt/completion token counts, HTTP wall time, end-to-end
completion tokens/second, and llama.cpp's server-side decode tokens/second
when its timing counters are present. Keep the model, thread count, context
size, power mode, and machine unchanged when comparing runs. This test measures
the model server on the machine where the script runs; GitHub CI cannot measure
your local CPU.

## 5. Test without a model

Run the unit suite from the repository root:

```bash
PYTHONPATH=experiments/agent_network python -m unittest discover -s experiments/agent_network -p "test_*.py" -v
```

The unit tests use fake clients/executors and do not launch a model or run host
commands. A passing unit suite is not proof that a particular GGUF model emits
valid tool calls; validate that separately with the local server.

## 6. Network boundary

The default endpoint is loopback only. Keep the inference server bound to
`127.0.0.1` for this first test. Do not expose the unauthenticated local
inference endpoint to the public internet. Remote workers and authenticated
transport are a later milestone.


## 7. Ollama and coding-agent runner experiments

The workflow `.github/workflows/matrixflow-ollama-agent-qualification.yml`
runs isolated Ubuntu jobs on GitHub Actions. Dispatch it from the Actions tab.
Choose a model (2B, 4B, or 9B) for the direct Ollama benchmark and optionally
run the OpenCode and Claude Code CLI smoke tests against a local Ollama
`qwen3.5:4b` instance.

The direct benchmark records Ollama's own prompt/decode token counters,
wall-clock latency, model load time, and a bounded native function-call test.
The function-call test exposes only one fixed harmless harness function; it
does not grant the model shell, repository-write, or network access. A tool
qualification passes only if the model emits the expected function call,
the harness validates and executes the fixed function, and the model responds
to the returned result.

The agent jobs ask OpenCode and Claude Code to inspect repository documentation
without editing files. Their reports and runtime logs are uploaded as
14-day Actions artifacts. This is a smoke test of the CLI-to-local-Ollama
integration, not proof of autonomous coding ability or production reliability.

GitHub-hosted Ubuntu runners are CPU-only for this workflow. Their throughput
is a hosted-runner baseline, not a substitute for measuring MatrixFlow's
cache-ranked x86/ARM workers. Compare the same model, quantization, context,
runner class, and agent task. Record model pull/load time separately from
warm decode speed. Do not publish an unauthenticated Ollama port; these tests
keep Ollama on loopback.

Ollama supports native function calling and exposes prompt/decode timing
counters in its API. OpenCode can discover a local Ollama server, and Claude
Code can use Ollama's Anthropic-compatible local endpoint. Aider is another
candidate for a later matrix once the first two CLI integrations are stable.
