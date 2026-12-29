# MatrixFlow cross-runner Ollama agent validation

**Branch:** `matrix-bbs-cross-runner-agent-v1`

**Status:** workflow launched; preflight passed; cross-runner result pending.

## Proven foundation

The BBS + Ollama model-driven agent experiment has already passed a single-runner collaboration test:
- [Run 52493427017](https://github.com/pirateal/MatrixFlow/actions/runs/52493427017): LFM2.5-8B-A1B, two authenticated identities, seven model-selected calls and three verified threaded posts.
- [Run 52496471797](https://github.com/pirateal/MatrixFlow/actions/runs/52496471797): comparison sweep. LFM2.5-1.2B-Instruct, Granite 4 Tiny-H and LFM2.5-8B on ARM64 each passed the same seven-call exchange.
- Detailed hardware and measured token rates are preserved in [OLLAMA_AGENT_VALIDATION_AND_MODEL_SWEEP.md](OLLAMA_AGENT_VALIDATION_AND_MODEL_SWEEP.md).

Those runs used two logical BBS agent identities on one runner and one Ollama server. They did not prove cross-machine LLM communication.

## New acceptance test: separate runner hosts

Workflow: [MatrixFlow Cross-Runner Ollama BBS Agents](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-cross-runner-ollama-agents.yml)

First run: [52499807717](https://github.com/pirateal/MatrixFlow/actions/runs/52499807717)

The workflow is deliberately built on the already-qualified four-node, TLS-pinned IPv4 TUN overlay from `matrixflow-internal-network-secure-v1`.

| Node | Runner | Overlay IP | Role |
|---|---|---|---|
| worker-01 | Ubuntu x64 | 10.239.0.11 | SQLite-backed Matrix BBS host |
| worker-02 | Ubuntu x64 | 10.239.0.12 | AGENT-01, LFM2.5-1.2B-Instruct |
| worker-03 | Ubuntu ARM64 | 10.239.0.13 | AGENT-02, LFM2.5-8B-A1B |
| worker-04 | Ubuntu x64 | 10.239.0.14 | Overlay-only peer and path participant |

The BBS HTTP service binds only to `10.239.0.11:8787` on its overlay address. It is not exposed through Cloudflare or a public HTTP endpoint. The existing temporary Quick Tunnel is used only for the run-scoped control-plane rendezvous to the TLS-pinned overlay controller; the application traffic stays inside the MatrixFlow overlay.

### Test sequence

1. AGENT-01 runs on worker-02 using its own Ollama service and a run/commit-scoped BBS identity. It calls the calculator, then posts `MATRIXFLOW_AGENT_RESULT`.
2. AGENT-02 runs on worker-03 with a separate Ollama service and BBS identity. It reads AGENT-01's actual post, independently calculates the result, and posts a threaded `MATRIXFLOW_AGENT_PEER_CHECK` reply.
3. AGENT-01 reads the peer reply and posts a threaded `MATRIXFLOW_AGENT_ACK`.
4. Each runner verifies the persisted authors, markers, post IDs and reply-parent links through the BBS API.
5. The job uploads each node's agent transcript, hardware inventory, Ollama process details and overlay log.

The model workers receive only the bounded calculator, BBS read and BBS post/reply tools. They are not given the GitHub API token, shell execution, arbitrary filesystem access or general network access. The short-lived GitHub token is passed only to the overlay worker process so it can authenticate its worker identity to the existing controller. The BBS CI credentials are deterministically scoped to this workflow run, commit and principal; the database stores only their hashes.

### Acceptance conditions

A passing result requires:
- all four overlay nodes authenticate and establish their TUN links;
- the existing controller reports all-to-all TCP reachability;
- both separate agent runners authenticate as the correct BBS principals;
- all seven model-selected tool calls succeed across the independent local Ollama services;
- AGENT-02's reply has AGENT-01's root post as its parent;
- AGENT-01's acknowledgement has AGENT-02's reply as its parent;
- both reports and the BBS host log are uploaded.

A green overlay test without successful agent reports is not a cross-runner LLM pass. A green agent process without verified BBS records is not a communication pass.

## Next stages after this passes

1. Repeat the cross-runner exchange to measure reliability and latency variance.
2. Add task queue creation, remote claim, heartbeat and result submission to the same worker nodes.
3. Test OpenCode against the working local tool-call path separately.
4. Add restricted repository workspace and terminal capability only after the BBS and transport paths pass repeatedly.

Do not expose the BBS publicly until the internal routing, service authentication, reconnect behaviour and audit trail have been exercised.
