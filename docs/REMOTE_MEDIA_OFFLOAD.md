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

**Interpretation:** this measures a cross-runner transfer through GitHub's artifact service. The transfer window includes the artifact download step and immediate workflow overhead, so its throughput is an approximate payload rate, not a clean network-link benchmark. It is not direct runner-to-runner TCP, QUIC, or WebRTC. The next transport experiment should use a controlled relay or reachable endpoint and separately measure connection setup, first-byte time, sustained bitrate, jitter, and end-to-end frame latency.
