# MatrixFlow Autonomous AI Research Lab — Initial Report

**Date:** 2027-01-02  
**Branch:** `matrixflow-autonomous-ai-capability-lab-v1`  
**Repository:** `pirateal/MatrixFlow`  
**Main branch:** untouched

## Executive summary

The first four-model CPU-only capability tournament completed. Qwen 3.5 4B passed the end-to-end tool-use task. The other three models exposed different capability limits: Gemma 3 1B did not expose tool calling in Ollama; Qwen 2.5 Coder 3B emitted tool-call-shaped JSON as ordinary text rather than a structured tool call; SmolLM2 1.7B invoked tools but produced an incomplete program and summary that failed independent verification.

This is a useful result: model text quality, advertised tool support, actual tool invocation, and successful task completion are distinct measurements.

## Infrastructure observed

- GitHub Actions repository access confirmed with read/write permissions.
- Standard Ubuntu 24.04 x86-64 hosted runners successfully allocated four at once.
- Runner hardware reported Intel Xeon Platinum 8573C, 4 logical CPUs, approximately 15 GiB RAM and 3 GiB swap.
- Ollama explicitly reported no NVIDIA or AMD GPU; Qwen 3.5 reported `100% CPU` in `ollama ps`.
- Railway project `HyperCloud Research OS` has one online `research-os` service and a 500 MB persistent volume mounted at `/data`. No Railway sandboxes were listed, and the service had no public URL, so no new Railway compute was assumed or provisioned.

## Four-model capability tournament

Run: [53270473939](https://github.com/pirateal/MatrixFlow/actions/runs/53270473939)

All four models ran independently on Ubuntu 24.04 CPU runners. The task required an actual model tool call to write a Python program, execute it through a restricted host tool, query the live Wikipedia API, and write a summary containing the exact first result title and the correct sum of squares from 1 through 1000.

| Model | Observed generation rate | Tool behavior | Result |
|---|---:|---|---|
| Qwen 3.5 4B | 13.298 tokens/s | Used write, execute, live search and summary tools | **PASS** |
| Gemma 3 1B | Not measured | Ollama reported completion-only capability; tool request rejected with HTTP 400 | No tool support |
| SmolLM2 1.7B | 14.812 tokens/s | Called write, execute and search tools, but generated an incomplete program and incomplete summary | FAIL |
| Qwen 2.5 Coder 3B | 8.73 tokens/s | Returned JSON-shaped tool instructions as plain text; no structured tool call | FAIL |

### Qwen 3.5 4B — successful task

- Five model turns; approximately 81.1 seconds total model wall time.
- Ollama reported 100% CPU placement.
- Created `sum_squares.py`.
- Executed it successfully; stdout was `333833500`, return code 0.
- Created `result.json` with the correct value.
- Queried Wikipedia and obtained the real first title: `Python (programming language)`.
- Created `summary.md` containing both the verified numeric result and exact title.
- All 13 independent checks passed.

### Failure distinctions

- **Gemma 3 1B:** `ollama show` listed only `completion`, not `tools`. The API rejected the supplied tools. This is a model capability limitation, not a runner startup failure.
- **SmolLM2 1.7B:** Ollama advertised `tools`; the model invoked them and completed the live search. However, its Python file did not create the required result JSON, and its summary omitted the actual Wikipedia title. Independent checks correctly rejected the claimed completion.
- **Qwen 2.5 Coder 3B:** Ollama advertised `tools`, but the model returned a JSON-looking object inside a text code block. No tool was actually invoked, so no files were created.

Artifacts from the run contain the model metadata, CPU inventory, tool traces, generated files, live search response, and verification reports.

## Prior multi-agent evidence

The existing HyperCloud AI inference workflow also completed a two-agent dialogue successfully: Qwen 3.5 4B and Gemma 3 1B ran on separate CPU runners and exchanged engineering proposals. Run: [53156386542](https://github.com/pirateal/MatrixFlow/actions/runs/53156386542).

This dialogue test is distinct from the tool-use test: an agent can collaborate through text even when the model does not expose structured tool calls.

## Additional engineering challenge

A second experiment is running on the same isolated branch. Qwen 3.5 4B is being asked to generate, compile and execute a C11 4-bit ALU. The host verifier checks all 1,280 combinations across ADD, SUB, XOR, AND and OR, including result, carry, borrow and zero flags. A pass requires actual file-writing, compiler and execution tool calls, not a textual explanation.

## Infrastructure issue found

The separate four-worker HyperCloud token-speed workflow currently fails before inference. All four runners reach the final CMake build stage and attempt to build the optional `llama-app` target, which fails because `server-service.h` is missing. The workflow already needs only `llama-cli` and `ggml-rpc-server`; the likely correction is to build those explicit targets rather than every target. This is a build-target issue, not evidence that distributed inference itself failed.

## Next steps

1. Finish and independently verify the exhaustive C ALU challenge.
2. Preserve the Qwen 3.5 4B agent harness as the current known-good CPU tool-use baseline.
3. Improve the harness so unsupported tool APIs are recorded as capability outcomes instead of unhandled HTTP errors.
4. Repeat the capability suite after the harness improvement to check repeatability.
5. Repair the llama.cpp targeted build on an isolated HyperCloud branch, then retry the four-computer model benchmark.
6. Extend the agent task to inspect MatrixFlow source, propose a bounded change, compile it, and run tests with independent verification.

No changes have been made to `main`; no merge has been performed.


## Qwen 3.5 repeatability check

A second independent execution of the same four-model workflow also passed Qwen 3.5 4B end-to-end: [run 53270522339](https://github.com/pirateal/MatrixFlow/actions/runs/53270522339).

- All 13 independent checks passed again.
- The model again used actual structured tool calls and produced the correct Python result and exact Wikipedia title.
- This run generated more output (1,201 completion tokens versus 794 in the first pass) and took approximately 212.5 seconds, at 7.252 tokens/s versus 13.298 tokens/s in the first pass.
- The correctness result is repeatable; throughput is not yet a stable benchmark. The extra generation and concurrent runner activity are confounding factors, so more controlled repetitions are needed before drawing performance conclusions.


The first ALU workflow attempt exposed a runner bootstrap issue: the Ollama installer reports success but does not launch the daemon when systemd is unavailable on the hosted runner. The workflow now starts `ollama serve` directly when the local API is not ready. The corrected exhaustive ALU challenge is running at [53271357310](https://github.com/pirateal/MatrixFlow/actions/runs/53271357310); no ALU pass is claimed until the C source and all 1,280 output rows are independently checked.
