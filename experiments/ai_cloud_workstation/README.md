# MatrixFlow AI Cloud Workstation

A temporary browser-accessible Ubuntu workstation launched by GitHub Actions. It provides a local Ollama model, browser chat, browser speech recognition/synthesis, and an explicitly approved Linux terminal.

## Launch
1. Open Actions → MatrixFlow AI Cloud Workstation → Run workflow.
2. Choose a session length (maximum 60 minutes) and model.
3. Wait for Ollama to download the model, the web server to start, and Cloudflare Quick Tunnel to publish a temporary HTTPS URL.
4. Open the URL in the workflow summary and enter the one-time access token from that same summary.
5. Talk/type to the assistant. Use the terminal panel to execute commands; each command requires an explicit approval checkbox.

The runner is temporary. It shuts down automatically; a workspace artifact is uploaded at shutdown for recovery.

## Components
- server.py: Python standard-library HTTP server, bearer-token authentication, local Ollama chat, bounded command execution.
- index.html: mobile-first chat, terminal, browser speech-to-text and text-to-speech.
- Ollama: local Qwen 2.5 model selected in workflow inputs.
- OpenCode: installed as an optional terminal coding agent; local-model compatibility should be verified in the live session.
- Cloudflare Quick Tunnel: temporary HTTPS ingress; no fixed hostname is configured.

## Security and limitations
- A random per-run bearer token is generated. The browser sends it in an Authorization header, not in the URL.
- Do not publish the session URL/token. Anyone with both can access the workstation until it expires.
- Every terminal command requires an explicit approval checkbox. Selected destructive/privileged patterns are blocked. This is a prototype, not a hardened multi-user shell service.
- Commands have a 120-second timeout; output is truncated to 20 KiB.
- Session duration is capped at 60 minutes.
- Browser speech APIs vary by browser and may require microphone permission. Speech recognition may use a browser vendor service, not the runner's local model.
- Do not put long-lived secrets or production credentials on this ephemeral runner.
- Runner availability, Actions quotas, model download time, and tunnel availability are external dependencies.
