# MatrixFlow Ollama Rolling Web Chat

A single GitHub Actions workflow launches Ollama on an Ubuntu CPU runner and exposes an authenticated browser chat through a Cloudflare Tunnel.

## Required repository secrets

Add these under **Settings → Secrets and variables → Actions → Repository secrets**:

- `CLOUDFLARE_TUNNEL_TOKEN`: token for a Cloudflare Tunnel whose public hostname routes to `http://localhost:8080`.
- `CHAT_ACCESS_PASSWORD`: a strong password used by the web chat login.

Configure Cloudflare Zero Trust Access on the hostname as an additional access layer. The application password is still required.

## Launch

1. Add the two repository secrets above.
2. Open **Actions → MatrixFlow Ollama Rolling Web Chat**.
3. Select **Run workflow**. Default model: `llama3.2:3b`.
4. Open the hostname configured on the Cloudflare Tunnel.
5. Enter `CHAT_ACCESS_PASSWORD`.

A push affecting this workflow or `runner-chat/**` also starts the workflow.

## Behaviour

- Ollama runs on the GitHub-hosted Ubuntu CPU runner; no GPU is required.
- Model is pulled once and preloaded with `keep_alive: -1`.
- Streaming responses are sent to the browser.
- The browser retains the full rolling message history and sends it on each turn.
- The model remains resident for the life of the runner job.
- GitHub-hosted runners are temporary; the session ends when the job is stopped or reaches its time limit (about 6 hours here).

## Security

Do not expose Ollama's port 11434 directly. The only public route should be the Cloudflare Tunnel to the password-protected web application. Use Cloudflare Access as an additional identity gate. Never put tunnel tokens or chat passwords in source files or workflow logs.
