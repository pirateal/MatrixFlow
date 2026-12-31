# MatrixFlow AI Swarm Workstation v2

**Branch:** `matrixflow-ai-swarm-workstation-v2`  
**Base:** `matrixflow-mobile-swarm-console-v1`  
**Main remains untouched.**

## Eight service experiments

The new qualification workflow assigns one service profile per independent Ubuntu runner:

| Runner | Architecture | Service | Candidate |
|---|---|---|---|
| ai-worker-1 | x86-64 | General LLM | Ollama + Qwen 2.5 1.5B |
| ai-worker-2 | x86-64 | General LLM | Ollama + Gemma 3 1B |
| ai-worker-3 | x86-64 | Coding LLM | Ollama + Qwen 2.5 Coder 1.5B |
| ai-worker-4 | x86-64 | Speech-to-text | faster-whisper tiny.en |
| ai-worker-5 | ARM64 | Text-to-speech | Piper |
| ai-worker-6 | ARM64 | Image understanding | Ollama + Moondream |
| ai-worker-7 | ARM64 | Image generation | Diffusers + Segmind Tiny-SD |
| ai-worker-8 | ARM64 | Lightweight agent model | Ollama + Qwen 2.5 0.5B |

Each job performs an install/import/model-load or inference smoke test and uploads a machine-readable JSON report. The workflow is intentionally fail-fast disabled so one model's incompatibility does not hide the other seven results. CPU inference speed and peak RAM must be measured before assigning permanent roles.

## Important architecture boundary

This is the first service qualification layer, not yet the final multi-model API gateway. The models/services are installed and tested inside their own ephemeral GitHub runner jobs, and Ollama binds to loopback. They are not publicly exposed and are not yet reachable from the existing mobile page. The current pool-control MuxTunnel accepts only the authenticated pool-control stream and deliberately rejects worker-initiated inbound service streams. The next integration step is to add a narrowly scoped, authenticated model-service RPC/stream broker to the existing MatrixFlow fabric, plus service registration/health/queueing in the controller. Do not expose raw Ollama, SSH, shell, or arbitrary TCP ports through Cloudflare.

The existing dashboard's AI Lab BYO endpoint was a prototype convenience, not an installed MatrixFlow model. V2 will replace that assumption with a controller-owned service registry and same-origin model gateway once that transport extension is qualified.

## Planned workstation pages

- **AI Chat:** automatic service discovery, model selection, streamed responses, session history.
- **Voice:** microphone upload → STT → LLM → TTS playback.
- **Vision:** upload an image for model description, OCR-style questions and visual analysis.
- **Image Studio:** text-to-image jobs, queue/progress, generated image retrieval.
- **Files:** bounded upload/download, SHA-256, text/PDF/image analysis, retention controls.
- **Agents:** task plans, tool permissions, execution trace, cancellation and audit.
- **Fleet:** worker inventory, per-model memory/CPU, service health, warm/cold status and queue depth.
- **MatrixFlow Lab:** existing FP4 tools, games and cache/circuit experiments.

## Security and file handling requirements

- Browser talks only to the controller's same-origin API.
- Model endpoints stay loopback-only on workers; authenticated streams are explicitly allow-listed per service.
- File transfer is bidirectional but bounded by size/type, streamed, hashed, scanned/validated, and stored in a per-session workspace. No arbitrary path access.
- Agent tools are permissioned and audited. No unauthenticated shell.
- Cloudflare is only the outer HTTPS entry point; it does not expose worker service ports.
- Secrets are never written into reports or committed to the repository.

## Qualification caveats

The workflow uses GitHub-hosted ephemeral runners. Model caches and running processes disappear when the jobs finish; this is a compatibility/performance experiment, not persistent deployment. Some model downloads or CPU image generation may exceed the runner time budget. Failures are reported individually rather than represented as successful services.
