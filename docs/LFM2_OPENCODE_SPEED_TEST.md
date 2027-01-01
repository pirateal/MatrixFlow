# LFM2-24B-A2B Q4_K_M: speed and OpenCode validation

**Status: prepared; fresh runner execution is still pending.** This branch does not contain a verified new speed result or an OpenCode pass.

## Prior measured baseline

The December 2026 four-host experiment recorded:

| Configuration | Decode throughput |
|---|---:|
| One complete Q4_K_M model on one runner | 3.96 tokens/s |
| Four independent Q4_K_M replicas, aggregate | 40.70 tokens/s |
| Individual replica runners | 7.33–14.12 tokens/s |

The four replicas produced matching SHA-256 output checks. The 40.70 tokens/s figure is the sum of four independent generations; it is not the decode rate of one request. The previous attempt to distribute one model across remote RPC devices did not complete inference, so it has no valid distributed decode rate.

## Changes prepared in this branch

- Keep the distributed model at Q4_K_M instead of switching to Q8_0. The Q4 file is approximately 14.4 GB; the previous Q8_0 test downloaded about 25.4 GB.
- Change llama.cpp placement from row splitting to layer splitting. The intent is to reduce cross-runner activation traffic; a speed improvement must be measured and is not assumed.
- Preserve the four authenticated reverse RPC tunnels and loopback-only RPC listeners.
- Add an OpenCode integration mode using the documented OpenAI-compatible custom provider configuration.
- The OpenCode smoke test asks the model to create a file using the file-writing tool and then read it back. The test passes only if the exact proof file exists and contains the expected text.
- The workflow retains the single-host baseline and four independent Q4 replicas so the new distributed result can be compared against like-for-like measurements.

## Required result reporting

The next successful run must report separately:

1. Single-runner Q4 prompt and decode tokens/s.
2. Four-replica per-runner rates and aggregate throughput.
3. One Q4 model distributed over four RPC workers: prompt and decode tokens/s, model load time, completion length, and whether all four workers performed graph computation.
4. OpenCode CLI version, request completion, actual file-tool execution, and proof-file verification.

Do not compare the four-replica aggregate rate with the single-request distributed rate as if they were equivalent.

## Hosted execution status

The feature-branch push has now started hosted run [53113601461](https://github.com/pirateal/MatrixFlow/actions/runs/53113601461). Two earlier overlapping attempts were cancelled by the workflow concurrency group; the current run has all five runner jobs active. At the last status check, all five were building the pinned llama.cpp CPU/RPC binaries. No new token-speed or OpenCode pass result is available yet.

The workflow remains isolated on this feature branch and has not been merged to `main`.

## References

- Liquid AI model card: function calling is supported; the model is not recommended by its publisher for coding-specialist use.
- OpenCode provider documentation: custom OpenAI-compatible providers use the `providers` map, the `@opencode/ai/providers/openai-compatible` package, and `settings.baseURL`.
