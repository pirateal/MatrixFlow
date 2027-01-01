# MatrixFlow AI Cloud Workstation

A temporary browser-accessible Ubuntu workstation launched by GitHub Actions. This is an **open, unauthenticated test instance**: no password, token, API key, or sign-in is required.

## Launch

1. Open **Actions → MatrixFlow AI Cloud Workstation → Run workflow**.
2. Select 30, 45, or 60 minutes and a Qwen 2.5 model.
3. Open the workflow's **Summary** tab and follow the temporary HTTPS URL.
4. The dashboard appears before model setup finishes. Wait for the local model status to change to **AI model ready** before testing chat.

Commits to this feature branch do not automatically launch or restart a session. Launch manually when ready. The runner and Cloudflare Quick Tunnel are temporary; the URL stops working when the workflow ends or is cancelled.

## What is available

- Live CPU thread count, RAM availability, disk space, runner uptime, and session countdown.
- Local Ollama chat with Qwen 2.5.
- Read-only Linux diagnostics from a strict command allowlist: `pwd`, `whoami`, `id`, `hostname`, `date`, `uptime`, `nproc`, `free -h`, `df -h`, `lscpu`, `uname -a`, `python3 --version`, and basic `ls`.
- Workspace file browser/editor: create, read, update, and delete small text files under the temporary workspace (128 KB per file).
- Browser speech recognition and text-to-speech where supported.
- Workspace and diagnostic logs exported as a GitHub Actions artifact when the session ends.

## Public test safety boundary

The temporary URL is public. **Anyone who knows it can use the interface, send prompts to the local model, and create, edit, or delete files in the temporary workspace.** Do not enter private information, upload sensitive files, or use production credentials.

To make password-free testing safer, the server does not expose an unrestricted shell. The terminal API executes only exact read-only diagnostic commands from a fixed allowlist; it does not invoke a shell, run scripts, install packages, use sudo, or accept pipes/command chaining. API requests are size-limited and rate-limited. This remains a prototype, not a hardened public service.

## Local checks

Run the unit tests on Ubuntu/Python 3.11+:

```bash
python3 -m unittest discover -s experiments/ai_cloud_workstation -p 'test_*.py' -v
python3 -m py_compile experiments/ai_cloud_workstation/server.py
```

## Browser test checklist

1. Confirm the dashboard loads on desktop and Android.
2. Check CPU, RAM, disk, uptime, and remaining session values.
3. Run `pwd`, `ls -la`, `lscpu`, `free -h`, and `df -h`.
4. Try an arbitrary command such as `echo hello`; it should be rejected.
5. Wait for Ollama to report **AI model ready**.
6. Ask the AI: "Explain what CPU and RAM this runner has."
7. Create `hello.txt`, save it, reload it, edit it, and delete it.
8. Try microphone input and spoken output if the browser supports them.
9. Refresh the page and confirm status and file listing reload.
10. Cancel or allow the session to expire and confirm the temporary URL stops responding.

## Components

- `server.py`: Python standard-library HTTP server, Ollama chat, system metrics, safe diagnostics, workspace file API.
- `index.html`: responsive browser dashboard, chat, voice controls, diagnostics, file editor, checklist.
- `test_server.py`: unit tests for the diagnostic allowlist and workspace path confinement.
- `matrixflow-ai-cloud-workstation.yml`: manually dispatched GitHub Actions runner and temporary Cloudflare Quick Tunnel.
