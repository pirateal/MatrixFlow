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


### Phase 1a — Public DHT connectivity probe (in progress)

A two-runner matrix job was added in workflow run [51795625691](https://github.com/pirateal/MatrixFlow/actions/runs/51795625691). Both workers completed Python setup and CPU-only Petals installation, but the original DHT process step remained in progress beyond its intended 100-second bound. No peer-discovery success is claimed from that run.

The workflow was revised in commit `0e77acb341c7e660e84c85bace8bbcfce28d2797` to separate:
- DNS resolution for the two published Petals bootstrap hosts.
- TCP connection attempts to their advertised ports.
- A shorter DHT startup probe with a hard step timeout and captured output.

This separates basic egress/bootstrap reachability from Petals DHT membership. A successful TCP connection is not proof of DHT membership, and DHT membership is not proof that worker-a can directly reach worker-b. The next acceptance test must explicitly verify worker-to-worker peer routing before model hosting is attempted.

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
- [ ] Public bootstrap DNS/TCP and DHT probe (bounded diagnostic workflow committed; result pending).
- [ ] Two-runner private swarm and peer discovery.
- [ ] Two-runner distributed inference.
- [ ] Four/eight-runner inference and benchmark.

## Safety and cost controls

- Do not download large model weights to all eight runners.
- Do not run eight concurrent installs or model downloads until a two-worker test succeeds.
- Use a small model and short job timeout.
- Never commit Hugging Face tokens, peer identity secrets, or credentials to the repository.
- Treat GitHub Actions runners as disposable test nodes, not persistent production servers.
