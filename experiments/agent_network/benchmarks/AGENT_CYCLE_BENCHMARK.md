# MatrixFlow agent-cycle benchmark

The raw `llama-bench` workflow establishes model-runtime throughput. This
second-stage harness measures a complete MatrixFlow agent request against a
local llama.cpp OpenAI-compatible server.

## Run

Start a CPU llama.cpp server with the same Qwen3 0.6B Q4_K_M model used by the
raw baseline, then run:

```bash
PYTHONPATH=experiments/agent_network python experiments/agent_network/bench_agent_cycle.py \
  --endpoint http://127.0.0.1:8080 --warmup 1 --iterations 3 --max-tokens 128
```

The default task asks the model to use the read-only `system.inspect` tool.
Only that capability is registered for this experiment. The model proposes
tool calls; MatrixFlow's dispatcher and worker remain responsible for policy
checks and execution.

## Reported measurements

- Prompt and completion token counts from llama.cpp timing counters or API
  usage fields (no character-count token estimates).
- End-to-end wall time and completion tokens/second.
- Model HTTP call count and latency.
- MatrixFlow tool-dispatch count and latency.
- Server decode throughput, separately from end-to-end throughput.
- Orchestration rounds and successfully executed tool calls.

The end-to-end rate includes model HTTP requests, orchestration, and tool
dispatch. It must not be compared as if it were raw model decode throughput.
The harness is non-streaming, so it does not measure time-to-first-token.
A model that declines to call the tool is still measured, but the report's
`tool_calls_executed` field makes that outcome visible.

## Controlled comparison

For meaningful comparisons, keep the model file/hash, llama.cpp build,
prompt, generation limit, CPU allocation, thread count, and server settings
constant. Record those settings alongside each result. Run the raw
`llama-bench` test and this agent-cycle test on the same host before testing
MatrixFlow-specific compute changes.
