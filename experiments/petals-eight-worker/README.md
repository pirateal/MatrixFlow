# MatrixFlow × Petals: Eight-Worker Distributed Model Experiment

## Objective

Test whether eight independent GitHub Actions runners can host different blocks of one Petals model, allowing inference on a model whose complete weights do not fit in one runner.

This reuses Petals' distributed inference, peer discovery, model-block serving, and activation-transfer mechanisms. MatrixFlow initially coordinates experiments and measures resource use; it does not replace Petals' runtime.

## Established facts

- MatrixFlow previously completed eight-runner message relay and distributed matrix-vector tests.
- Petals chat dependencies installed successfully in one runner, without loading model weights: https://github.com/pirateal/MatrixFlow/actions/runs/51794194533
- The Petals server CLI exposes CPU device selection, block selection, DHT prefix, peer selection, relay behavior, and activation compression.
- Petals supports private swarms and peer discovery through its DHT/libp2p networking layer.
- The installer GUI is unnecessary in headless Actions jobs; the underlying python -m petals.cli.run_server command is the relevant entry point.

## Useful Petals server controls

- --device cpu: explicitly use CPU execution.
- --block_indices: host selected model block indices.
- --num_blocks: select a number of blocks to serve.
- --new_swarm: start a private swarm.
- --initial_peers: join a swarm using one or more peer multiaddresses.
- --dht_prefix: use a swarm-specific DHT namespace.
- --no_auto_relay: disables automatic relay support; avoid disabling it behind runner NAT.
- --compression: controls activation communication compression.
- --throughput dry_run: asks Petals to evaluate throughput and exit; confirm model/config prerequisites before treating it as a benchmark.

Check options against the installed Petals version because the project and dependencies are version-sensitive.

## Resource model

Previous runner probes observed approximately 4 logical CPUs and 15–16 GiB RAM per runner. Eight runners therefore represent roughly 32 logical CPUs and 120–128 GiB aggregate RAM, but this is not shared memory.

Each runner has its own memory limit, filesystem/cache, network connection, NAT/firewall behavior, and ephemeral Actions lifetime. Model capacity depends on per-runner block placement, runtime overhead, activations, KV cache, and actual available memory. Do not treat aggregate RAM as one 128-GiB allocation.

## Proposed test sequence

### Phase 0 — Runtime compatibility
- Use Python 3.10 for this older Petals dependency chain.
- Use CPU-only PyTorch to avoid CUDA libraries on CPU runners.
- Pin a PyTorch version compatible with the Petals/Hivemind combination.
- Verify the server CLI help and imports before downloading model weights.


### Phase 1a — Public DHT connectivity probe (peer discovery confirmed)

Workflow run [51796054324](https://github.com/pirateal/MatrixFlow/actions/runs/51796054324) completed the CPU-only Petals installation and bootstrap checks on both workers. Both workers independently started a Petals DHT process and logged:

`4 DHT nodes (including this one) are in the local routing table`

This is positive evidence that both runners joined the public Petals DHT and discovered multiple routing peers. The jobs were marked failed only because the shell grep expression was over-escaped and did not match the actual log line. The 35-second process timeout then stopped each DHT process as intended; it was not an indefinite hang.

Both runners resolved bootstrap1 and bootstrap2. TCP to bootstrap1:31337 succeeded. The bootstrap2 test reported a network-unreachable error for its resolved address, while Petals still discovered four DHT nodes through its configured peer set. The diagnostic has been corrected in commit `f6f2db7f75ec61dbe79ed8213c7380ab2588799b` to recognise the actual log format and report per-address TCP errors.

Important boundary: public DHT membership is not proof of direct worker-a-to-worker-b connectivity. The next acceptance test must exchange each worker's peer identity/multiaddress and explicitly test peer-to-peer routing or relayed reachability before model hosting is attempted.

### Phase 1 — One-runner server smoke test
- Start with a tiny compatible causal language model or small converted test model.
- Explicitly set --device cpu.
- Verify model configuration and block metadata.
- Start a server only long enough to test startup and shutdown.
- Record RSS, CPU, disk, startup time, and logs.
- Do not start an eight-runner model download yet.

### Phase 2 — Two-runner private swarm
- Start a lightweight DHT bootstrap node (Petals includes a run_dht.py helper specifically for CPU bootstrap machines).
- Start a private DHT/swarm.
- Start one worker and capture its advertised multiaddress.
- Start a second worker and join it using the first worker's peer address.
- Confirm both peers discover each other and announce distinct blocks.
- Confirm actual inbound reachability or relay use; outbound connectivity alone does not prove a fully reachable peer mesh.

### Phase 3 — Two-worker inference
- Host different contiguous blocks of the same model across two workers.
- Connect one client to the private swarm.
- Run a short prompt and verify generated output.
- Measure tokens/sec, first-token latency, CPU utilization, RAM, activation bytes, and network throughput.
- Compare with one-runner CPU inference using the same model and settings.

### Phase 4 — Scale to four, then eight workers
- Expand only after two-worker inference is correct and stable.
- Assign distinct block ranges; avoid loading the full model on every runner.
- Cap CPU thread pools to avoid oversubscription.
- Use bounded concurrency and timeouts.
- Test worker loss and reconnection before claiming resilience.

## Performance hypothesis

Petals can make a larger model fit by placing different layers on different machines. It does not make CPU matrix multiplication intrinsically faster. Sequential layer dependencies mean every generated token must traverse the hosted blocks; inter-runner latency and activation transfer may dominate.

This can still be useful if it enables a model that cannot fit on one runner, even if token generation is slow. Measure batch throughput and single-user interactive latency separately.

## MatrixFlow integration opportunities

After a correct baseline exists, investigate:
1. Activation compression/packing and transfer overhead.
2. CPU cache-aware block execution and thread scheduling.
3. FP4 or other low-bit weight representation only where Petals/PyTorch kernels can consume it correctly.
4. Lattice-based activation layouts or transformations with exact numerical/reference tests.
5. Per-block performance telemetry to inform block placement.

Compare every MatrixFlow transformation against unmodified Petals for output correctness, memory use, network bytes, and tokens/sec.

## Current status

- [x] Petals chat dependencies installed successfully in one runner; no weights loaded.
- [x] Installer shell scripts syntax-checked.
- [x] Installer GUI source compiled without launching it.
- [x] Petals server runtime installed on Python 3.10 in a validation run.
- [x] Compatible CPU PyTorch/Hivemind server CLI import check: [run 51795192388](https://github.com/pirateal/MatrixFlow/actions/runs/51795192388).
- [ ] One-runner CPU server startup.
- [x] Public bootstrap DNS resolution on both workers.
- [x] Public Petals DHT membership and multi-peer routing-table discovery on both workers (four DHT nodes observed).
- [ ] Direct or relayed worker-a-to-worker-b peer reachability.
- [ ] Two-runner private swarm and model-block announcement.
- [ ] Two-runner distributed inference.
- [ ] Four/eight-runner inference and benchmark.

## Safety and cost controls

- Do not download large model weights to all eight runners.
- Do not run eight concurrent installs or model downloads until a two-worker test succeeds.
- Use a small model and short job timeout.
- Never commit Hugging Face tokens, peer identity secrets, or credentials to the repository.
- Treat GitHub Actions runners as disposable test nodes, not persistent production servers.


## First real model trial — BLOOM-560M

Workflow run [51796488427](https://github.com/pirateal/MatrixFlow/actions/runs/51796488427) adds the first model-hosting experiment. Two independent CPU workers are assigned disjoint transformer ranges from the same Hugging Face model:

- worker-a: blocks 0–11
- worker-b: blocks 12–23
- model: `bigscience/bloom-560m`
- device: CPU, float32; one request handler and one BLAS/OpenMP thread per worker
- client: a third runner attempts a short four-token generation after the workers have had time to announce their blocks.

This deliberately uses a small 560M-parameter BLOOM model before scaling up. The two server jobs are time-bounded and use a 4 GB cache ceiling. A successful worker startup is not by itself proof of distributed inference; the client must generate tokens through the two advertised block ranges. Record worker logs, model-download size, startup time, peak RAM, client connection errors, generated text, and generation latency before declaring success.

Petals supports BLOOM-family models and permits CPU servers when explicit block counts/ranges are supplied. See the [Petals custom-model guide](https://github.com/bigscience-workshop/petals/wiki/Run-a-custom-model-with-Petals) and [server CLI](https://github.com/bigscience-workshop/petals/blob/main/src/petals/cli/run_server.py).


## Startup diagnosis update

The first BLOOM-560M run ( [run 51796488427](https://github.com/pirateal/MatrixFlow/actions/runs/51796488427) ) remained in the two server steps and the client wait/generation step. The validation and public DHT probes completed, but the server logs were not retrievable while the jobs were still running. This is not accepted as a successful model launch.

The worker command has now been changed for the next run:

- Explicitly supplies both known public Petals bootstrap multiaddresses rather than relying on defaults.
- Sets `--throughput 1.0` to avoid an automatic startup throughput-evaluation path obscuring the actual model load.
- Streams stdout/stderr through `tee` so model download, block loading, DHT announcements, and exceptions appear live in the Actions log.
- Reduces batch size and inference context for this first smoke test.

Useful terminal diagnostics on a runner with the same pinned environment:

```bash
python -m petals.cli.run_server --help
python -m petals.cli.run_dht --help
python - <<'PY'
import torch, petals, hivemind
print("torch", torch.__version__)
print("petals", getattr(petals, "__version__", "unknown"))
print("hivemind", getattr(hivemind, "__version__", "unknown"))
print("cuda_available", torch.cuda.is_available())
PY
```

For a controlled server startup, first run a single worker with a narrow block range and a fixed throughput value, and retain the full unfiltered log:

```bash
python -u -m petals.cli.run_server bigscience/bloom-560m \\
  --initial_peers /dns/bootstrap1.petals.dev/tcp/31337/p2p/QmedTaZXmULqwspJXz44SsPZyTNKxhnnFvYRajfH7MGhCY \\
                 /dns/bootstrap2.petals.dev/tcp/31338/p2p/QmQGTqmM7NKjV6ggU1ZCap8zWiyKR89RViDXiqehSiCpY5 \\
  --throughput 1.0 --device cpu --torch_dtype float32 --block_indices 0:1 \\
  --num_handlers 1 --sender_threads 1 --max_batch_size 1 --inference_max_length 32
```

The `--block_indices` syntax is `start:end` (exclusive end). The upstream server implementation confirms that CPU mode requires explicit `--num_blocks` or `--block_indices`; otherwise automatic block placement is GPU-oriented. See [Petals server CLI source](https://github.com/bigscience-workshop/petals/blob/main/src/petals/cli/run_server.py) and [server implementation](https://github.com/bigscience-workshop/petals/blob/main/src/petals/server/server.py).

Next diagnosis is to inspect the live log for the exact last successful stage: config resolution, Hugging Face download, block deserialization/conversion, DHT announce, or inbound reachability. Do not switch to a different architecture/model until we know whether the failure is model loading or networking; BLOOM-560M is already a small supported starting point.


## Eight-runner Petals communication probe

The DHT-only matrix has been expanded from two to eight independent GitHub-hosted CPU runners (workers A–H). Each runner installs the same pinned CPU Petals/Hivemind stack, prints the installed command help and runtime versions, then starts a bounded DHT process using the public Petals bootstrap peers. This is deliberately a lightweight networking test; it does not download model weights.

Acceptance evidence per worker:
- Petals and Hivemind import and report versions.
- `run_dht --help` and `run_server --help` exit successfully.
- bootstrap DNS/TCP diagnostics are recorded.
- DHT log reports a populated routing table.

A populated routing table proves DHT peer discovery, not that all eight workers have direct pairwise transport paths. The next stage must validate activation/peer transport or use a controlled private swarm. The existing eight-runner GitHub Issues mailbox test is separate application-level messaging evidence and must not be described as Petal's inference transport.

More workers do not automatically make autoregressive generation faster. Each token must pass through the model's sequential layer blocks; splitting those blocks across more machines can add network hops and latency. The likely benefit is fitting a larger model or serving more concurrent requests. Benchmark 2, 4, and 8 workers using identical model, prompt, and generation settings before making a speed claim.


## Root cause found in first server log

The corrected server log from run [51797063037](https://github.com/pirateal/MatrixFlow/actions/runs/51797063037) shows that the BLOOM worker did **not** reach model loading. Petals 2.2.0.post1 entered its P2P reachability check and Hivemind exited with:

`P2PDaemonError: Daemon failed to start: failed to connect to bootstrap peers`

The same log showed bootstrap1 TCP reachable, while bootstrap2 timed out. Worker A's separate DHT probe succeeded and observed four routing-table nodes; Worker B's DHT probe failed. This isolates the immediate blocker to inconsistent bootstrap connectivity, not CPU capacity or BLOOM weight size. The prior worker smoke-test grep was too permissive and could report a false positive from unrelated traceback text; it has been replaced with an exit-status and block-announcement check.

The server test now uses only bootstrap1 (the peer that passed TCP reachability in the server runner) rather than requiring both bootstrap peers. The Python constraints now also pin NumPy below 2 alongside PyTorch 2.1.2 to avoid the NumPy ABI warning seen in one worker log.

The eight-runner DHT-only matrix is running as [run 51797274262](https://github.com/pirateal/MatrixFlow/actions/runs/51797274262). It installs and checks the Petals commands on workers A–H and tests DHT discovery without downloading model weights. This is the right low-cost way to establish whether the eight ephemeral runners can join the same Petals routing network before attempting an eight-way model split.

A DHT routing-table count is still not a proof that every pair of workers can exchange model activations. The next stronger test is a direct/relayed peer handshake, followed by a one-layer server smoke test, then a two-worker BLOOM generation. Only after that should we assign model blocks across all eight.


## Two-worker communication milestone

Run [51797274262](https://github.com/pirateal/MatrixFlow/actions/runs/51797274262) completed the eight-runner DHT discovery matrix successfully: workers A–H each reported at least two DHT nodes in their local routing table. For the two original workers, the DHT logs also showed shared DHT storage activity (worker B observed two stored keys). This proves both runners can join and exchange records through the public DHT; it does not prove a direct activation-data stream between their libp2p peers.

A focused `two-worker-dht-mailbox-handshake` job has now been added. Worker A publishes a run-specific identity record using Hivemind's DHT API; Worker B must retrieve that exact record and report `TWO_WORKER_DHT_HANDSHAKE=PASS`. Both DHT instances explicitly enable relay and auto-relay. This is the next low-risk test before loading a model.

Networking interpretation:
- A conventional NAT router on GitHub-hosted runners is not under our control and cannot be configured.
- Petals/Hivemind's libp2p relay mechanism is the appropriate NAT traversal route to test first.
- The DHT handshake proves shared discovery/storage only. After it passes, the next step is an actual libp2p peer connection or a tiny activation payload, then a one-block Petals server, then BLOOM inference.
- Do not treat the earlier two-worker BLOOM job as successful: its server jobs were still running without confirmed block announcements, and its client had not generated tokens.


## Isolated two-worker BLOOM benchmark — 26 December 2026

The DHT identity handshake passed on both workers in [run 51797650529](https://github.com/pirateal/MatrixFlow/actions/runs/51797650529). That is a discovery/storage handshake, not proof of model activation transport. At the last inspection, the BLOOM worker and inference jobs were still active; no generated-token result or tokens/sec figure was available, so this run is not counted as distributed inference success.

The next benchmark iteration is committed as `85f8b42bc9a74f51c32de41fd034a49c35efe7e0`. Its workflow run is [51798493586](https://github.com/pirateal/MatrixFlow/actions/runs/51798493586).

Changes in this iteration:

- Model workers now use only bootstrap1, the bootstrap endpoint that passed the earlier TCP reachability test. The intermittently unreachable bootstrap2 endpoint is removed from the model-server command.
- Both workers and the client use the same run-specific DHT prefix (`matrixflow-bloom560m-<run_id>`). This isolates this experiment from unrelated public BLOOM servers and prevents a false-positive connection to somebody else's model blocks.
- Each worker publishes a `public_name` (`worker-a` or `worker-b`) and still serves disjoint ranges: 0–11 and 12–23.
- The client explicitly checks that all 24 transformer blocks are ONLINE and that both named workers are present before generation begins.
- It performs a two-token warm-up, then a 16-token generation measurement and prints `END_TO_END_TOKENS_PER_SECOND`, generation duration, generated text, unique remote peers, and each worker's block range.
- The throughput number includes prompt prefill and network/remote-layer transport. It is an end-to-end single-request figure, not isolated kernel throughput.
- The eight-runner discovery matrix and DHT-only handshake are retained for manual dispatch; push-triggered iterations focus on validation plus the two-worker model trial to avoid repeatedly consuming extra runners.
- A workflow concurrency group prevents future pushes from stacking this validation workflow on top of itself.

Acceptance criteria: the client must show 24/24 ONLINE blocks across worker-a and worker-b, generate non-empty output, and report a measured tokens/sec value. A successful Python install, DHT join, server process start, or DHT record exchange alone is not accepted as model inference.

No token-speed result is recorded until the benchmark run completes successfully.


## Worker command correction — 26 December 2026

The first isolated benchmark run, [51798493586](https://github.com/pirateal/MatrixFlow/actions/runs/51798493586), installed Petals successfully but failed before the server started. The emitted shell command contained two trailing backslashes at each continuation, so Bash passed a literal backslash to `run_server.py` and then attempted to execute each `--option` as a separate shell command. This was a workflow quoting error, not a Petals or model failure.

The continuations were corrected to one backslash in commit `2b925506947b33289c63ba2ea6b70b951a9b781c`. The client was then aligned to use the same TCP-verified bootstrap1 peer as both model workers in commit `28079326d34e62d8fa33e72433d9d9297a1bf0c2`. The model test now requires a run-specific DHT prefix, both named remote workers, and online coverage of all 24 transformer blocks before attempting the benchmark.

The corrected attempt is [run 51798732009](https://github.com/pirateal/MatrixFlow/actions/runs/51798732009). At the time of this note it is queued; no inference or token-speed result has been recorded yet.


## Network diagnosis and one-CPU baseline — 26 December 2026

The previous Petals client log showed two separate conditions:

1. The client discovered the two advertised model ranges in DHT and formed a route across the two peer IDs.
2. Subsequent data-plane RPCs hit `P2PDaemonError('failed to find peers: routing: not found')`, followed by timeouts. A separate earlier client failed with `RuntimeError('Numpy is not available')` because Petals dependency resolution installed NumPy 2.2.6 next to CPU PyTorch 2.1.2, whose NumPy bridge expected the NumPy 1.x ABI.

This does not look like a total runner IP/connectivity outage. MatrixFlow's independent eight-worker reverse-tunnel workflow has passed worker registration, binary task delivery, and checksummed result return. The remaining issue is the Petals/libp2p inbound peer path (relay reservation/address publication/discovery) rather than ordinary outbound HTTPS access.

A new workflow, [run 51799725576](https://github.com/pirateal/MatrixFlow/actions/runs/51799725576), separates those questions:

- **Single CPU speed baseline:** downloads the real 82M-parameter `distilgpt2` model, forces PyTorch intra-op/inter-op thread counts to one, runs a warm-up, then measures first-token latency and steady-state cached decode tokens/second.
- **Actual two-worker libp2p transport:** worker A creates a binary-stream handler and publishes its peer ID plus visible multiaddresses; worker B retrieves those addresses, explicitly bootstraps to them and attempts to send a 256 KiB binary payload; worker A returns the SHA-256 digest. A matching digest and successful completion record prove a real libp2p data-plane exchange, not just DHT record storage.
- Both peers use the same reachable public Petals bootstrap and enable libp2p relay and auto-relay. They explicitly bind to `/ip4/0.0.0.0/tcp/0` rather than relying on the loopback-only default listen address. Logs capture the advertised multiaddresses and connected peers.

Interpretation:
- If the binary stream succeeds, NAT traversal works for the explicit address/relay path and remaining BLOOM failures are more likely Petals' own routing/discovery or model RPC behavior.
- If DHT succeeds but the binary stream fails with routing/peer-not-found, the blocker is specifically peer address publication or relay connectivity.
- The one-CPU DistilGPT2 result is a local baseline only; it is not a distributed result and is not directly comparable to BLOOM-560M until prompt length, model, dtype, and generation settings are matched.

No distributed token rate is accepted until generated output is produced through both MatrixFlow worker ranges.


### Verified single-CPU generation baseline

The single-CPU job in [run 51799821985](https://github.com/pirateal/MatrixFlow/actions/runs/51799821985) passed using the real `distilgpt2` model and one PyTorch inference thread:

| Metric | Result |
|---|---:|
| Model | `distilgpt2` |
| PyTorch intra-op / inter-op threads | 1 / 1 |
| Generated tokens | 32 |
| First-token latency | 43.713 ms |
| Steady-state decode speed | 47.5052 tokens/s |
| End-to-end generation speed | 46.1987 tokens/s |

The decode metric excludes the first four measured steps after a separate four-token warm-up. End-to-end includes prompt prefill and all 32 generated tokens. This is a local CPU reference, not a Petals or distributed measurement. The run also verified NumPy 1.26.4 with CPU PyTorch 2.1.2 and uploaded `single_cpu_token_metrics.json` as a workflow artifact.

The two-worker libp2p binary-stream test in the same workflow is the next network acceptance test. Both Hivemind installs passed after switching the source build to the already-pinned setuptools environment; the two workers are currently in the direct/relayed stream step. No binary-stream pass or distributed BLOOM token rate has yet been recorded.


### Direct libp2p failure and NAT diagnosis — 26 December 2026

The explicit P2P binary-stream experiment in [run 51799821985](https://github.com/pirateal/MatrixFlow/actions/runs/51799821985) proved the exact limitation: the DHT route lookup worked, but the actual libp2p stream did not. Worker A and Worker B advertised only private runner addresses (`10.1.x.x`) and loopback (`127.0.0.1`). The client peer list did not contain the remote worker, and opening the stream returned:

`ControlFailure: Connect failed. msg=failed to find peers: routing: not found`

A second attempt in [run 51800229098](https://github.com/pirateal/MatrixFlow/actions/runs/51800229098) explicitly set `force_reachability="private"`, `dht_mode="client"`, `use_relay=True`, and `use_auto_relay=True`, then waited 90 seconds for a `/p2p-circuit/` address. The worker still advertised only `10.1.x.x` and loopback addresses, with `LIBP2P_RELAY_CIRCUITS=[]`. Worker B again failed with `routing: not found`.

This isolates the current Petals issue to relay discovery / usable public multiaddress advertisement. It is not a total IP or outbound network failure: the reverse HTTPS tunnel worker jobs can reach the MatrixFlow gateway, receive the raw binary INT8 task, and return checksummed results. However, ordinary outbound HTTP tunnel reachability does not automatically create an inbound libp2p route.

### Next transport experiment: public IPFS relay discovery

Workflow [run 51800922886](https://github.com/pirateal/MatrixFlow/actions/runs/51800922886) tests a different path:

- Keep the proven Petals bootstrap DHT only for exchanging the worker's peer ID and route record.
- Start the separate Hivemind P2P transport with `use_ipfs=True`, `use_relay=True`, `use_auto_relay=True`, and private reachability forced.
- Require Worker A to publish a `/p2p-circuit/` multiaddress before Worker B tries to connect.
- Explicitly dial the advertised circuit address and transfer a 256 KiB binary payload with SHA-256 verification.

This is deliberately a network-only test, without loading BLOOM weights. If public IPFS relay discovery also yields no circuit address, the next practical route is to use the MatrixFlow reverse-tunnel gateway as the activation transport rather than relying on direct inbound libp2p connectivity from GitHub-hosted runners.


### Public IPFS relay discovery breakthrough

The first public-IPFS relay attempt in [run 51801080438](https://github.com/pirateal/MatrixFlow/actions/runs/51801080438) successfully discovered relay routes, which the Petals-only and forced-private attempts did not.

Worker A published multiple full circuit addresses, including a TCP relay path of the form:

`/ip4/91.99.197.175/tcp/4001/p2p/<relay-peer>/p2p-circuit/p2p/<worker-a-peer>`

Worker B explicitly dialed the advertised relay route. Its connected-peer list then included Worker A through that relay. This is positive evidence that public IPFS AutoRelay solves the missing peer reachability/address-discovery problem for these GitHub runners.

The first 256 KiB raw binary echo opened the peer stream but the response was reset before the client received the echo digest (`ConnectionResetError: [Errno 104] Connection reset by peer`). That is now a data-handler/stream-framing issue, not a DHT or NAT discovery failure.

The follow-up workflow [run 51801542450](https://github.com/pirateal/MatrixFlow/actions/runs/51801542450) retains the same IPFS relay route discovery and peer dial, but changes the payload test to a simpler unary protobuf request/response with a `BytesValue` carrying the 256 KiB payload and returning its SHA-256 digest. This isolates request/response transport from the raw-stream framing. The target remains an exact checksum match, not merely a successful peer connection.


### Latest listener diagnostics and raw-stream retry — 26 December 2026

The listener-instrumented unary attempt in [run 51801896638](https://github.com/pirateal/MatrixFlow/actions/runs/51801896638) confirmed all Worker A setup stages:

- `WORKER_A_P2P_LISTENER_STARTED=PASS`
- `WORKER_A_UNARY_HANDLER_REGISTERED=PASS`
- `WORKER_A_PUBLIC_RELAY_ROUTE=PASS` with 11 public circuit addresses.

Worker B then:
- `WORKER_B_EXPLICIT_RELAY_DIAL=PASS`
- listed Worker A among its connected peers through the relay,
- started its unary request,
- but received `P2PDaemonError: stream reset`.

Worker A's completed log did **not** show `RELAY_UNARY_HANDLER_ENTERED`, so the unary handler was not reached. The connection and relay address are established; failure occurs before the handler's application callback. This rules out the previous hypothesis that the only issue was forgetting to start the local listener.

The next retry is [run 51802449942](https://github.com/pirateal/MatrixFlow/actions/runs/51802449942). It switches back to Hivemind's native binary-stream handler and adds a small `PING/PONG` exchange before sending a 256 KiB payload. It also publishes a DHT completion/failure result so Worker A does not have to wait blindly when Worker B fails. Acceptance still requires both the PING/PONG exchange and an exact SHA-256 digest match.

The CPU baseline remains verified: DistilGPT2 on one PyTorch thread produced 47.5052 decode tokens/sec and 46.1987 end-to-end tokens/sec, with 43.713 ms first-token latency (run [51799821985](https://github.com/pirateal/MatrixFlow/actions/runs/51799821985)). No distributed BLOOM token speed has been measured yet.


## IPFS relay + original Petals DHT bridge — two workers passed

The revised two-runner bridge passed in [workflow run #51807915541](https://github.com/pirateal/MatrixFlow/actions/runs/51807915541), using the original Petals 2.2.0 and Hivemind 1.1.10.post2 libraries.

This test now performs a two-phase network bootstrap:

1. A temporary Hivemind P2P node joins public IPFS/libp2p and waits for actual AutoRelay circuit advertisements.
2. It extracts distinct IPv4/TCP relay peer multiaddresses.
3. A fresh Hivemind transport starts using the original Petals bootstrap peer plus those trusted relay peers.
4. Hivemind then completes its own Petals DHT bootstrap, without changing the original DHT protocol or model code.

Both independent runner logs confirmed:

- Worker A obtained seven relay circuit addresses and completed MFC_PETALS_DHT_BOOTSTRAP=PASS.
- Worker B obtained five relay circuit addresses and completed MFC_PETALS_DHT_BOOTSTRAP=PASS.
- Worker A published a 64 KiB binary value into the Petals/Hivemind DHT.
- Worker B retrieved the complete value and verified SHA-256:
  0bca3b5b2577c1341e7c61a10d9b664333ab04ed8976c8b594a75353dc2fb0ef.
- Worker B published an acknowledgement and Worker A received it.

This demonstrates that the original Petals/Hivemind DHT can exchange a binary payload between separate workers while its libp2p transport has trusted public relay peers. The test uses DHT store/get, not yet the model server's activation RPC stream; distributed model inference is a separate acceptance gate.

The adapter also needed to route identity_path into P2P.create() instead of passing identity_path=None to DHTNode.create(p2p=...). Hivemind rejects any leftover keyword arguments when a pre-created P2P instance is supplied.

## Eight-worker BLOOM-560M attempt and current fixes

The first eight-worker Petals run using the two-phase adapter, [#51807915566](https://github.com/pirateal/MatrixFlow/actions/runs/51807915566), did not yet generate tokens. Logs exposed two integration conditions:

- Some workers failed because identity_path=None was forwarded into DHTNode.create(); the adapter now consumes it as a P2P option.
- The client was unnecessarily required to obtain its own inbound relay circuit, even though it only needs outbound connections to model servers. The client now waits for the Petals bootstrap and at least one trusted relay, while servers still require an advertised circuit address.

The corrected eight-worker run is [#51808568505](https://github.com/pirateal/MatrixFlow/actions/runs/51808568505). It assigns three BLOOM-560M blocks to each of eight CPU workers and starts the generation client concurrently with the servers. It will only count as distributed inference if the client sees all 24 blocks online across eight distinct worker peers and actually generates tokens.


## Static trusted-relay mode (validation queued)

Dynamic IPFS relay discovery has passed in the two-worker DHT test, but it has been intermittent under eight concurrent GitHub runners: some nodes join the public IPFS swarm and see many peers without receiving an AutoRelay circuit reservation within the 180-second startup window.

To remove that discovery dependency, the adapter now supports:

- Set MFC_STATIC_RELAY_ADDRESSES to a comma-separated list of complete libp2p relay multiaddresses.
- MatrixFlowIPFSDHT selects use_ipfs=False when that variable is present.
- The Hivemind P2P transport starts directly with Petals initial_peers plus the configured trusted relay peers.
- Server nodes still wait for a public /p2p-circuit address before starting the Petals DHT registration path.
- The generation client waits for its Petals bootstrap and a trusted relay connection, without requiring its own inbound circuit.

The current candidate list contains seven IPv4/TCP relay peer addresses recorded in earlier successful AutoRelay circuit reservations. They are third-party public IPFS/libp2p infrastructure, not MatrixFlow-owned relay servers. Their availability is not guaranteed.

Validation is running in:
- [Static-relay bridge test #51810052985](https://github.com/pirateal/MatrixFlow/actions/runs/51810052985)
- [Eight-worker BLOOM-560M inference #51810058070](https://github.com/pirateal/MatrixFlow/actions/runs/51810058070)

Both were queued at the last status check. The static-relay mode is therefore implemented but not yet counted as validated. The only confirmed Petals DHT binary exchange remains [two-worker run #51807915541](https://github.com/pirateal/MatrixFlow/actions/runs/51807915541). No eight-worker BLOOM token-generation pass has been recorded yet.


## Llama 2 7B eight-worker experiment

Workflow: `.github/workflows/matrixflow-petals-llama2-inference.yml`.

The selected checkpoint is `meta-llama/Llama-2-7b-hf`. Petals 2.2.0 contains a dedicated `DistributedLlamaForCausalLM` implementation and exposes its remote layer sequence through the compatibility property `transformer.h`, so the existing route-inspection client can be reused. The checkpoint's model card identifies it as a gated Llama 2 7B model; Meta license acceptance and Hugging Face repository access are required before the files can be downloaded.

### Worker placement

The checkpoint configuration is expected to report 32 transformer blocks. The workflow validates that via the authenticated Hugging Face config before launching any worker.

| Worker | Petals block range |
|---|---:|
| worker-0 | 0–3 |
| worker-1 | 4–7 |
| worker-2 | 8–11 |
| worker-3 | 12–15 |
| worker-4 | 16–19 |
| worker-5 | 20–23 |
| worker-6 | 24–27 |
| worker-7 | 28–31 |

The server command requests CPU float32 execution and limits each worker to four blocks, one handler, one sender thread and a 64-token inference context. The client requires all 32 blocks online from eight distinct peers before it sends a generation request for eight new tokens.

### Required Hugging Face credential

Before model loading, add a Hugging Face read token as the repository Actions secret named `HF_TOKEN`:

1. Accept Meta's Llama 2 license and obtain access to `meta-llama/Llama-2-7b-hf` on Hugging Face.
2. Create a read token in Hugging Face settings.
3. Add it under GitHub repository Settings → Secrets and variables → Actions → New repository secret, with name `HF_TOKEN`.

The workflow checks this secret and the gated config access in a single preflight job. If the token is absent or does not have access, it stops before spawning the eight CPU workers. The token is passed to each Petals server through `--token` and exposed to the client through the Hugging Face token environment variables; it is never printed.

### Evidence boundary

Petals source at v2.2.0 registers Llama-specific distributed model classes and its `DistributedLlamaModel.transformer.h` compatibility property resolves to the remote sequence manager. This confirms architectural integration in the library, not a completed live inference test.

The new run is [#51812467977](https://github.com/pirateal/MatrixFlow/actions/runs/51812467977). Its outcome must be read from the preflight and client logs. Only `HF_MODEL_ACCESS=PASS`, eight worker model-block announcements, 32/32 remote block coverage, and `DISTRIBUTED_PETALS_INFERENCE=PASS` together count as a successful distributed generation run.

Model source: [Hugging Face Llama 2 7B model card](https://huggingface.co/meta-llama/Llama-2-7b-hf). Petals source: [v2.2.0 Llama distributed model implementation](https://github.com/bigscience-workshop/petals/blob/v2.2.0/src/petals/models/llama/model.py).


## WebTransport multiaddr compatibility repair — 26 December 2026

The seven-worker Hermes 3 run [#51819745250](https://github.com/pirateal/MatrixFlow/actions/runs/51819745250) was cancelled after the worker artifacts exposed a concrete startup failure. The workers joined the static trusted-relay transport and connected to roughly 14–15 libp2p peers, but Petals/Hivemind failed before announcing their model blocks:

```text
BinaryParseError: Invalid binary MultiAddr protocol 465: Unknown Protocol
```

The Hivemind source revision used by the Petals runtime pins `py-multiaddr` to `e01dbd38f2c0464c0f78b556691d655265018cce`. That older registry predates the libp2p `webtransport` (code 465) and `certhash` (code 466) protocols, which appear in current public relay multiaddresses. The client reached the Petals bootstrap and trusted relay, completed DHT bootstrap, and created its route manager, but could not discover blocks because the workers had failed before registration.

### Compatibility change

Commit [`dc52681`](https://github.com/pirateal/MatrixFlow/commit/dc52681f94b109007031ba5523057716f874d627) adds a local compatibility shim in `ipfs_hivemind_patch.py`:

- Registers protocol 465 as the no-value `webtransport` protocol.
- Registers protocol 466 as variable-length `certhash`, with base64url multibase and multihash length validation.
- Temporarily unlocks and then re-locks the existing Hivemind-pinned protocol registry.
- Checks text and binary round-trip parsing before the DHT bridge starts.

### Regression evidence

The two-runner bridge regression [#51821728823](https://github.com/pirateal/MatrixFlow/actions/runs/51821728823) passed on both workers using Petals 2.2.0.post1 / Hivemind 1.1.10.post2 and the patched multiaddr compatibility layer.

Both logs reported:

- `MFC_MULTIADDR_WEBTRANSPORT_COMPAT=PASS codes=465,466`
- Petals DHT bootstrap passed.
- Real public relay addresses containing `webtransport/certhash` parsed successfully.
- One runner stored a 65,536-byte binary payload; the other retrieved it and verified the matching SHA-256.
- The reverse acknowledgement returned successfully.

This closes the multiaddr parsing failure for the tested DHT bridge path. It does **not** by itself prove that Petals model servers can register blocks or run inference.

### Next model acceptance test

Workflow [#51822039221](https://github.com/pirateal/MatrixFlow/actions/runs/51822039221) is the isolated two-worker BLOOM-560M model test. It now uses `run_server_ipfs.py` and `run_client_ipfs.py`, the same pinned Petals/Hivemind versions and the compatibility shim. Worker A serves blocks 0–11; Worker B serves blocks 12–23. The client must see 24/24 blocks across both named workers and generate eight non-empty tokens.

At the time of this note, that workflow is running; no model-block registration or generated-token result is recorded yet. Do not count it as distributed inference until the worker announcements, 24/24 route coverage, and `DISTRIBUTED_PETALS_INFERENCE=PASS` are present in the final logs.

The duplicate large Hermes, TinyLlama, Llama 2, and earlier four-worker attempts triggered by the shim commit were cancelled by cleanup run [#51821769169](https://github.com/pirateal/MatrixFlow/actions/runs/51821769169) to reserve runner capacity for the two-worker regression and model test.
