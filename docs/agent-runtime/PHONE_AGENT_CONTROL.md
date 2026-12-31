# MatrixFlow Phone Agent: Self-Management Boundary

This note documents the temporary phone preview's first agent-tool integration.

## What the agent can do

The `/api/agent/run` route exposes a small Ollama function-tool catalogue:

- `system_status`: read OS, architecture, CPU count, memory, disk space, load average, Python version and uptime.
- `list_models`: list locally installed Ollama model names and sizes.
- `fabric_status`: inspect the local MatrixFlow worker/service/task registry.
- `run_self_test`: verify model availability, worker registration and required dashboard files.
- `set_runtime_profile`: change the preview agent's own bounded generation profile (`fast`, `balanced`, `detailed`).

The agent can call these tools during a conversation. Tool results are appended to the model's context and reported in the task response. The profile setting affects subsequent inference requests on that preview process.

## Responsiveness and resource limits

- One inference at a time per preview process; concurrent requests receive HTTP 503 with a retry message instead of queuing indefinitely.
- Default profile is `fast`: 112 output tokens, 2,048 context tokens and low temperature.
- `balanced` and `detailed` are bounded profiles with explicit maximum output/context sizes.
- Ollama requests have a 75-second server-side timeout; the phone client has an 80-second request timeout.
- Model keep-alive is 15 minutes to reduce cold-start latency between interactions.
- Existing request body and per-client rate limits remain in force.

## Explicitly not allowed

The public temporary preview does **not** expose arbitrary shell execution, arbitrary Python, filesystem writes, secret access, unrestricted process control, network scanning, GitHub write access, or direct worker ports. This is deliberate: the preview is reachable over a temporary public HTTPS tunnel and must not become an unauthenticated remote shell.

A future operator-controlled MatrixFlow deployment can add higher-privilege actions behind authenticated operator identity, explicit approval, audit logging, and per-capability leases. Do not add privileged tools to the public demo allow-list.

## Voice and video status

The phone A/V page uses browser speech recognition where supported and browser speech synthesis for output. The user must enable voice replies once from a direct tap; the reply can then be spoken automatically, or replayed with **Speak last reply**. Browser support and device audio policies vary.

The camera preview stays local to the browser. It does not upload video frames to the model. The avatar is a lightweight animated UI element, not a generated video stream. Remote vision/video inference needs a separately authenticated media route and a qualified vision worker; it is not claimed by this preview.

## Validation

The focused gateway tests cover the safe tool catalogue, system status, self-test, bounded profile changes, and rejection of arbitrary tool names. The preview workflow also checks JavaScript syntax, starts Ollama, performs a local gateway chat test, opens the temporary HTTPS tunnel, and sends a public HTTPS agent request before publishing the URL artifact.
