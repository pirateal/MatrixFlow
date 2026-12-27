# MatrixFlow Remote Media Offload (MRMO)

## Objective

Keep the confirmed XFCE + Xvfb + x11vnc + noVNC desktop as the interactive control plane, but move video playback to a separate browser media path when that improves smoothness.

Ordinary noVNC playback sends changing desktop pixels through screen capture and VNC encoding. A separate media path can send a compressed video stream to the browser, where the viewer's local hardware decoder may be used. This is an architecture to test, not an assumed performance win.

## Architecture

- **Control plane:** XFCE desktop over noVNC for terminals, editors, configuration and ordinary GUI interaction.
- **Media plane:** a separate browser video player receiving a conventional compressed stream (initial target: H.264; later evaluate WebRTC).
- **Remote processing:** use CPU FFmpeg when no suitable remote GPU is exposed; use NVDEC/NVENC or VAAPI only after capability detection and an end-to-end test.
- **Client rendering:** browser-native video decoding, with local hardware acceleration when the browser, OS, driver and codec support it.
- **MatrixFlow research:** investigate lattice/FP4 representations for media movement or reconstruction only after conventional codec baselines and correctness checks exist. Do not claim MatrixFlow replaces H.264/HEVC decoding until demonstrated.

## Why a separate media path

noVNC transports remote desktop updates. A video frame decoded in the remote desktop is captured as screen pixels, encoded for VNC, transported, and rendered by the browser. This can add CPU work, bandwidth and latency. A separate media stream can avoid sending every video frame as a remote desktop update and can let the browser decode the original compressed stream.

## Milestones

1. **CPU baseline:** run a reproducible FFmpeg synthetic-video encode/decode benchmark on a GitHub-hosted CPU runner. Record wall time, frames per second, runner CPU count, codec and input settings.
2. **Desktop tuning:** test XFCE compositing disabled, smaller display modes, and VNC/noVNC quality settings one at a time. Record interaction latency, CPU and network usage before/after.
3. **Browser media proof:** serve a test H.264 file separately from noVNC and play it in a browser video element. Verify playback, seek and audio behavior independently of the desktop.
4. **Low-latency transport:** compare ordinary HTTP progressive playback with WebRTC for interactive/live sources. Measure startup time, end-to-end latency, bitrate and dropped frames.
5. **Hardware capability detection:** detect actual device nodes and working encode/decode support (e.g. NVIDIA NVDEC/NVENC, Intel VAAPI). A reported GPU model or installed driver alone is not proof.
6. **MatrixFlow experiments:** evaluate any FP4/lattice media transform against a conventional codec reference using objective quality, reconstruction correctness, throughput, memory and bandwidth measurements.

## Benchmark interpretation

- GitHub-hosted runners are not assumed to expose a usable GPU. The first benchmark intentionally establishes a CPU-only baseline.
- Synthetic testsrc2 content makes runs reproducible and avoids relying on an external video download.
- Encode/decode throughput is not the same as browser playback performance or end-to-end remote latency.
- Browser hardware decoding must be checked on the actual client device and compared with software decoding.
- Keep the noVNC desktop as the fallback and do not regress the confirmed launch workflow while experimenting.

## Run

Use the **MatrixFlow Remote Media CPU Baseline** workflow from GitHub Actions, or run locally:

    python experiments/remote_media/benchmark_ffmpeg.py --seconds 15 --width 1280 --height 720 --fps 30 --threads 4

The script emits JSON metrics to stdout. Compare runs on equivalent runner types and settings.

## Cross-runner transfer benchmark

The **MatrixFlow Remote Media Cross-Runner Transfer** workflow creates synthetic H.264 clips at 720p and 1080p on Runner A, uploads them as a short-lived GitHub Actions artifact, then downloads and decodes them on Runner B. It verifies SHA-256 checksums and records the payload size, transfer-window duration, approximate payload throughput, and per-resolution decode FPS.

Run it from GitHub Actions with the default 10-second duration and 30 FPS, or adjust those inputs. Results are uploaded as the `matrixflow-cross-runner-results` artifact.

**Interpretation:** this measures a cross-runner transfer through GitHub's artifact service. The transfer window includes the artifact download step and immediate workflow overhead, so its throughput is an approximate payload rate, not a clean network-link benchmark. It is not direct runner-to-runner TCP, QUIC, or WebRTC.

## Direct peer transport: requirements and test sequence

A GitHub-hosted runner normally has outbound connectivity but is not guaranteed to have a publicly reachable inbound port. Therefore, a TCP client/server test between two runners must first prove that Runner B can reach Runner A's listening socket over the public network. A successful connection through a tunnel, TURN server, proxy, or other relay must be reported as relayed transport, not direct peer-to-peer.

The transport experiment must classify the path before reporting throughput:

1. Start a TCP listener on peer A and record its local address, public egress address, selected port, and listener state.
2. Attempt a peer-B connection to A's advertised public address and port with a short timeout. Record success/failure, connect time, and observed peer addresses. Do not infer direct reachability from a successful outbound request to a third-party echo service.
3. If inbound reachability fails, record the NAT/firewall limitation. Evaluate UDP hole punching only with a rendezvous/STUN design; do not claim it works until both peers exchange packets successfully.
4. If a relay is needed, test it as a separate transport mode and label the relay explicitly. Measure relay overhead against the GitHub artifact-service baseline.
5. For every successful path, transfer a deterministic payload with a SHA-256 check. Record connection setup time, first-byte time, sustained throughput, RTT samples, jitter, retransmissions or packet loss where observable, and CPU use.
6. Add QUIC only after a reproducible endpoint/rendezvous path exists. Compare TCP and QUIC using the same payload, duration, runner class, and path classification.

**Security:** never expose an unauthenticated general-purpose file server on a public runner. Use a random per-run token, bind only for the benchmark lifetime, restrict the listener to the required port, and shut it down even on failure. Do not place credentials or tokens in workflow logs or artifacts.

The first deliverable for this stage is a reachability/path-classification result, not a headline bandwidth number. If the runner network prevents direct inbound connections, the correct outcome is a documented NAT limitation plus a separately measured relay path—not a mislabeled "direct" benchmark.


## Authenticated TCP reachability probe

The **MatrixFlow Peer TCP Reachability Probe** workflow launches two independent Ubuntu runners. Peer A creates a temporary random token and port, publishes a short-lived descriptor artifact, and waits for one authenticated inbound TCP connection. Peer B retrieves the descriptor through the current workflow run and attempts the connection. On success, the peers transfer a deterministic payload and compare SHA-256 digests. On failure, the client reports the connection error and does not report bandwidth.

Launch: [MatrixFlow Peer TCP Reachability Probe](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-peer-tcp-probe.yml).

The token is generated per run and never printed. The descriptor artifact is private to the workflow's authenticated artifact access and expires after one day. The listener is temporary and accepts one connection only. This is a reachability experiment, not a production file service.

**Important path caveat:** the advertised address is Peer A's public egress IPv4. A successful inbound connection to that address/port is evidence of reachability, but does not by itself prove that packets traversed a unique public route rather than shared infrastructure. Confirm with observed peer addresses and packet-level/network-path evidence before labelling a result direct. GitHub-hosted runner NAT/firewall policy may prevent inbound reachability entirely.


## 2026-12-27 peer TCP probe findings and correction

The first manual two-runner reachability run (run 52099019919) established that both GitHub-hosted Ubuntu 24.04 runners could start, publish and retrieve the private rendezvous artifact, but Peer B's inbound TCP connect to Peer A's advertised public egress IPv4 timed out after 12.0121 seconds. The descriptor and artifact transfer succeeded; the failure occurred specifically at the public inbound socket connect. This is consistent with runner-side NAT/firewall isolation and is not evidence of a MatrixFlow FP4 framing or compute defect.

The initial probe incorrectly turned this expected negative network result into a red workflow: Peer B exited with code 2, while Peer A waited up to 300 seconds for a connection. The workflow was corrected in commit 4507170662789c3f161cd423febfd1b0b36776b4:

- Expected inbound-unreachable outcomes now print `DIRECT_TCP_UNAVAILABLE` and complete successfully as a diagnostic result; protocol, authentication, and checksum errors still fail.
- Peer A's no-connection wait is reduced to 45 seconds.
- Authentication tokens, acknowledgements, and fixed-size headers use exact-length TCP reads rather than assuming one `recv()` returns a complete message.
- The client uses `sendall()` for the payload.

The corrected workflow has not yet been dispatched at the time of this documentation update. The original run is a network-path finding, not a throughput result; no direct-link bandwidth should be reported from it.

## Reuse the existing relay work before building another transport

The repository already contains two relevant relay-oriented lines of work:

- `.github/workflows/plain-tcp-fp4-baseline.yml` on branch `matrixflow-two-runner-fabric-v2` exposes a plain TCP coordinator through a temporary Pinggy reverse SSH tunnel. Its paired worker connects outbound to the published endpoint and executes a framed FP4 workload with SHA-256 checks, a fixed 64-task in-flight window, RTT percentiles, worker compute time, and bidirectional throughput. This is the closest existing apples-to-apples TCP relay baseline.
- `.github/workflows/matrixflow-petals-four-peer.yml` explicitly requires relay circuits for four CPU peers and verifies that each peer has an inbound relay circuit before distributed BLOOM-560M inference. It is the existing multi-peer relay architecture to compare against.

The next communication investigation should therefore compare, using the same deterministic payload and workload:

1. Direct inbound TCP (expected to be unavailable on ordinary hosted runners).
2. The existing Pinggy reverse TCP tunnel.
3. Petals/libp2p relay circuits for four peers.
4. GitHub Actions artifact handoff as a control-plane/storage relay baseline, not as a live transport.

For every path, report connection establishment, RTT p50/p95, payload throughput, CPU time, integrity, and whether every worker performed assigned computation. Keep transport success separate from useful distributed speedup: a working relay does not prove that splitting a model across workers improves tokens per second.


## Existing four-peer relay validation

The successful four-peer Petals run on 2026-12-27 (run 52086956293) is an important control result:

- All four peer jobs completed successfully and reported relay circuits: peer-0=7, peer-1=5, peer-2=6, peer-3=7.
- The client reported `REMOTE_BLOCK_COVERAGE=24/24`, `REMOTE_WORKER_COUNT=4`, and `DISTRIBUTED_PETALS_FORWARD=PASS`.
- Eight decode RPC steps completed and `TOKEN_GENERATION=PASS new_tokens=8`.

This proves that the existing relay-based four-peer inference path is functional. It does not by itself prove that it is faster than a single worker; the run should be paired with a same-model, same-token-count single-runner baseline and explicit per-peer compute/transfer timing.

The `matrixflow-two-cpu-messaging-lab.yml` workflow should not be confused with a live inter-runner TCP test: its Runner A to Runner B and B to A tile exchange is performed through GitHub Actions artifacts. Its local coordinator/package probes are separate from that artifact handoff. The Pinggy-backed `plain-tcp-fp4-baseline.yml` is the existing experiment that actually gives the second runner an outbound connection to a live TCP coordinator through a reverse tunnel.
