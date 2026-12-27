# MatrixFlow Petals Two-Peer Model Speed Sweep

This experiment compares three Petals-supported BLOOM checkpoints while retaining
the same two independent CPU workers, relay transport, runtime versions, precision,
API gateway, prompt, and generation schedule.

## Profiles

| Profile | Hugging Face model | Transformer blocks | Peer 0 | Peer 1 |
|---|---|---:|---:|---:|
| Baseline | `bigscience/bloom-560m` | 24 | 0–11 | 12–23 |
| Medium | `bigscience/bloom-1b1` | 24 | 0–11 | 12–23 |
| Large | `bigscience/bloom-1b7` | 24 | 0–11 | 12–23 |

All three checkpoints use the BLOOM model architecture and have 24 transformer
layers, so the same 12/12 block partition is valid. The 1.1B and 1.7B configs
report 24 layers and hidden sizes 1536 and 2048 respectively. The 1.7B profile
is deliberately included as a load test, not assumed to be faster.

## Measurement method

Each profile runs sequentially to avoid resource contention between model sweeps.
For each profile, the workflow:

1. Starts two separate Petals server jobs and waits for inbound relay circuits.
2. Loads each worker's 12-block range and advertises it through the run-specific
   DHT namespace.
3. Starts the gateway on the client runner and waits until all 24 blocks from
   exactly two peers are online.
4. Opens one persistent Petals inference/KV session for the lifetime of the API.
   It sends three sequential 16-token HTTP continuations and one 8-token WebSocket
   continuation through that same session.
5. Verifies the remote KV position advances after every request, checks
   `POST /reset` starts an empty session, and captures median throughput metrics.

All HTTP and WebSocket calls share one Petals KV conversation. Each subsequent
request adds its prompt to the previous conversation, so the three HTTP calls are
warm sequential continuations rather than independent cold-start sessions.
The API returns the start and end KV positions with each response. The 64-position
worker cache is sufficient for the configured three 16-token HTTP calls and one
8-token WebSocket call using the one-token prompt. End-to-end throughput includes
first-token/prefill overhead; decode-only throughput excludes the first step.
Neither rate is a pure network-bandwidth measurement. The test resets the session
only after all speed measurements have completed.

## Baseline and interpretation

The earlier BLOOM-560M HTTP/WebSocket smoke test measured approximately
1.64–1.67 tokens/sec end-to-end. A later persistent-session run completed one
16-token HTTP continuation at 3.49 tokens/sec end-to-end and 3.50 decode-only,
with a 0.30-second time-to-first-token. Its second request failed because the
workers were capped at `max_batch_size=1`. The newer workflow now uses
`max_batch_size=16`; the repeated persistent-session test will establish whether
that sample is reproducible. Do not treat the 3.49 result as a stable benchmark
until the full three-request plus WebSocket run passes.

A larger checkpoint is expected to require more arithmetic per token. If the
1.1B/1.7B profiles are slower, that is still useful: it establishes the cost of
increasing model capacity on this two-worker CPU fabric. The sweep does not yet
compare different model families, quantization, CPU instruction sets, or direct
(non-relayed) transport.

## Runner resource record

Every worker and client job captures visible CPU information, cgroup CPU quota,
RAM, and disk state. This matters because the previous successful runner logs
reported only one CPU thread available to each job despite approximately 15 GiB
of RAM. The sweep keeps PyTorch/BLAS at one thread to match the baseline.

## Artifacts

Each profile uploads a separate benchmark JSON and logs under
`petals-model-sweep-<profile>-benchmark`. Compare the
`http_summary.median_end_to_end_tokens_per_second`,
`http_summary.median_decode_only_tokens_per_second`, and
`http_summary.median_time_to_first_token_seconds` fields.

## Petals compatibility

Petals 2.2 supports BLOOM model architecture. This experiment deliberately keeps
all profiles in that architecture family to avoid conflating a model-family
conversion problem with a speed comparison. The next follow-up can add a Llama
or Falcon profile after the BLOOM sweep establishes a reliable baseline.
## Coordinated reruns

The two peer jobs and their matching API client are one experiment unit. Do not
rerun only an individual peer job: the run-scoped DHT prefix and the worker
supervisor are tied to the matching client job. Restart the full workflow so
both workers and the client are created in the same run attempt.


## API session reliability

The gateway keeps one Petals `InferenceSession` open across HTTP and WebSocket
requests. Petals' generation wrapper carries `output_ids` between calls, so each
request is a continuation in the same conversation. This avoids repeatedly
allocating and freeing the workers' remote KV cache for each API call. The
workflow uses a worker inference `max_batch_size=16`, because the previous
persistent-session test showed that the second continuation can submit more than
one cached/prompt token to the remote worker. The `/reset` endpoint closes and
recreates the gateway's Petals session after the measured requests complete.
