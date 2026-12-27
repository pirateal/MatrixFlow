# MatrixFlow GitHub-Native Bidirectional Fabric

Status: **two-runner exchange verified**; higher-entropy payload generation and CPU timing instrumentation added.

## Verified milestone

Two independent Ubuntu 24.04 GitHub-hosted CPU runner jobs completed the bidirectional exchange successfully:

- [Run #2 — 52101879486](https://github.com/pirateal/MatrixFlow/actions/runs/52101879486)
- [Run #1 — 52101680267](https://github.com/pirateal/MatrixFlow/actions/runs/52101680267)

Both directions reported `BIDIRECTIONAL_RESPONSE_VERIFIED`. Receivers checked peer identity, payload length, SHA-256, and exact transformed bytes. Each runner sent and received 4 MiB; all four expected artifacts were present in each run.

This confirms a working, bidirectional **GitHub artifact-mediated store-and-forward path** between independent CPU runner jobs. It does not establish live socket streaming, direct runner-to-runner TCP, RDMA, or sustained transport goodput.

## Protocol

Each runner generates a role-specific binary payload, publishes it as a run-scoped artifact, polls the current run's artifact listing for the peer payload, downloads and verifies it, computes a deterministic reverse-and-XOR transform, publishes a response artifact, then downloads and verifies the peer response. The two jobs run independently and overlap.

GitHub Actions REST API is used for artifact discovery; official Actions artifact actions handle upload and download. No GPU, public listener, Cloudflare account, or long-lived secret is required. Artifact exchange is store-and-forward, not a live data stream.

## Benchmark data and interpretation

The original test used a repeating byte pattern. Its tiny compressed artifact size (about 17 KB for 4 MiB raw) was a compression effect, not evidence of unusually fast transfer.

The updated generator uses a deterministic SHA-256 counter stream to create high-entropy test data and reduce compression bias. It reports payload generation, local SHA-256, artifact discovery delay and poll count, local read, transform, and response/verification hashing. Download and upload wall times can be read from the corresponding Actions step logs; they are not isolated by the script. These are application-side measurements, not GitHub's internal wire-transfer measurements.

For a meaningful benchmark, run 4, 16, and 64 MiB payloads several times each. Record raw bytes, compressed artifact sizes, publish/discovery delay, download step duration, transform and checksum CPU time, total workflow duration, and success/failure. Label any calculated rate as **end-to-end artifact exchange rate**, never raw network throughput. Hosted runner placement and service load vary.

## Run

Open Actions → **MatrixFlow GitHub-Native Bidirectional Runner Exchange** → Run workflow. Select 1–64 MiB per runner (default 4 MiB). Start with 4 MiB, then 16 and 64 MiB.

## Next engineering step

Keep this as a reliable control-plane and bulk-handoff baseline. Benchmark existing TCP/relay experiments separately as live transports. A four-runner experiment should use a defined all-to-all or round-based message graph, unique immutable artifact names, and per-edge integrity checks; report measured peer connectivity separately from artifact-service rendezvous.
