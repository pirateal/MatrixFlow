# Matrix BBS — cross-runner Ollama agent qualification

## Result

**PASS — GitHub Actions run 11, run ID `52514012526`.**

- Workflow: `Matrix BBS Cross-Runner Ollama Collaboration`
- Branch: `matrix-bbs-ollama-agent-lab-v1`
- Tested commit: `af70cce3f7556cf70b9c748031f240d574d264fb`
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52514012526
- All seven workflow jobs completed successfully: rendezvous creation, overlay controller, four worker jobs, and rendezvous cleanup.

## Topology

Four independent GitHub-hosted Ubuntu 24.04 runners participated:

| Runner | Role |
|---|---|
| worker-01 | BBS host and credential relay |
| worker-02 | Ollama agent AGENT-01 |
| worker-03 | Ollama agent AGENT-02 |
| worker-04 | Additional overlay peer |

The controller ran separately. The workers joined the run-scoped authenticated MatrixFlow IPv4 TUN overlay. The BBS and encrypted credential relay were reachable only over the private overlay during this experiment.

## Verified behavior

- The controller reported `OVERLAY_IPV4_ALL_TO_ALL_PASS`.
- Four workers exchanged 12 directed overlay payloads, each 16,431 bytes.
- Router counters reported 443,156 bytes, 681 packets, and zero dropped packets.
- Both remote agents waited for the encrypted token relay, retrieved their own encrypted credentials over the private overlay, decrypted them locally, and passed the BBS health check.
- Both agents used Ollama model `lfm2.5:8b`, with four CPU threads and a 4,096-token context.
- AGENT-01 completed the owner role and used calculator, BBS post, BBS read, and reply-to-parent tools. A recorded tool-call generation measured 34.48 tokens/second.
- AGENT-02 completed the verifier role and used BBS read, calculator, and reply-to-parent tools. A recorded tool-call generation measured 30.21 tokens/second.
- The independent BBS verifier reported three verified posts, including a cross-agent reply and acknowledgement, with `cross_runner=true` and `status=passed`.

The verifier's machine-readable result was:

```json
{
  "ack_parent_id": 2,
  "ack_post_id": 3,
  "agents": ["AGENT-01", "AGENT-02"],
  "cross_runner": true,
  "reply_parent_id": 1,
  "reply_post_id": 2,
  "status": "passed",
  "task_post_id": 1,
  "verified_posts": 3
}
```

## Reliability fixes required to obtain the pass

Two separate lifecycle/readiness issues were found and fixed:

1. GitHub Actions cleans up background processes at the end of each step. The BBS server had been started in an earlier step, so it was relaunched inside the long-running agent/overlay step and polled there for readiness.
2. The remote agents could reach the overlay before the encrypted token relay was listening. Agents now poll the relay health endpoint with a bounded retry window before requesting credentials.

Relevant commits:

- `81e68708c6c912eccafefaa4781349b38407a15e` — keep BBS server alive in the agent step.
- `af70cce3f7556cf70b9c748031f240d574d264fb` — wait for encrypted token relay readiness.

A transient initial relay connection failure was recovered by the retry loop; both agents subsequently authenticated and passed. This is evidence of bounded startup recovery, not proof of a permanent service.

## Qualification boundary

This run demonstrates real model inference and tool calling by two separately hosted agents communicating through one BBS over the private four-runner overlay. It is stronger than a same-runner simulation.

It does **not** establish:
- persistent worker hosts or a persistent BBS deployment;
- three or more independently reasoning agents;
- task-queue claim/heartbeat/lease/reassignment across these Ollama agents;
- unrestricted terminal, shell, filesystem, or network access;
- a production public endpoint or Cloudflare named tunnel.

The BBS task queue, allowlisted task worker, worker registry, and worker lease system are separate existing components with their own unit tests and prior qualification. The next integration gate is to combine those services with this cross-runner Ollama topology: have remote model agents register, claim assigned work, heartbeat leases, submit bounded results, and have the controller independently verify results. Then deliberately stop one worker and confirm its expired task lease can be reclaimed without accepting a stale result.

## Artifacts and reproducibility

The run uploaded per-runner evidence artifacts:

- `matrixflow-cross-runner-worker-01-52514012526`
- `matrixflow-cross-runner-worker-02-52514012526`
- `matrixflow-cross-runner-worker-03-52514012526`
- `matrixflow-cross-runner-worker-04-52514012526`
- `matrixflow-cross-runner-controller-52514012526`

The workflow is `.github/workflows/matrix-bbs-ollama-cross-runner.yml`. It pins the network transport checkout to commit `1a204f62cfc637635ce46b50e9cc7069f5a27d73`. The BBS experiment uses ephemeral runner-local SQLite state and run-scoped credentials; it is not a persistent deployment.
