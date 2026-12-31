# Claude Code 3D Website End-to-End Test

## Goal

Qualify a CPU-only local language model running through Ollama as the model behind Claude Code, then give Claude Code a real task: create a responsive 3D cube website, run it locally, and expose the static site through a temporary public HTTPS URL.

This is a disposable experiment on `matrixflow-claude-code-3d-web-v1`. It does not modify or merge into `main`.

## Previous failure diagnosis

The earlier harness comparison (run [52918419030](https://github.com/pirateal/MatrixFlow/actions/runs/52918419030)) did install Claude Code and connect it to Ollama, but all three Claude Code coding tasks failed independent verification.

Inspection of the Ling/LFM Claude Code artifact showed:

- Claude Code 2.1.358 sent an initial prompt that was truncated by the local Ollama server.
- Ollama logged `truncating input prompt`, with an 11,289-token prompt reduced to 4,099 tokens.
- The model consequently received an incomplete prompt and replied with a generic greeting rather than creating files.
- Claude Code logged an unrecognized-model warning for the raw Ollama model name.
- Native Ollama tool-call support alone did not prove that Claude Code's larger agent prompt could be processed.

## Changes in this test

- Use the previously qualified `maternion/ling-3.0-tiny:8b` model.
- Set Ollama's service context to 32,768 tokens instead of the earlier 8K configuration.
- Copy the model to the Claude-compatible alias `claude-sonnet-4-5` and invoke Claude Code using that alias.
- Require Claude Code to create four actual files: HTML, CSS, JavaScript, and README.
- Require the agent to start a local HTTP server itself.
- Independently verify the generated files, 3D CSS, six faces, controls, reduced-motion support, JavaScript syntax, and local HTTP response.
- Publish only the generated static-site directory using a Cloudflare Quick Tunnel. The tunnel does not expose the repository or Ollama API.
- Keep the runner and tunnel alive for 15 minutes after successful publication so the user can open the URL.

## Acceptance criteria

The test passes only if Claude Code creates the site, starts the local server, and the independent verifier confirms all required properties. A successful GitHub Actions job alone is not enough.

The public URL is temporary and expires when the runner job ends. A later milestone should deploy the generated static site to persistent Cloudflare Pages hosting, with credentials supplied through GitHub Actions secrets.

## Safety boundaries

- No repository write token is provided to the agent.
- The public tunnel exposes only `agent-workspace/site/` through the local static HTTP server.
- The Ollama API and repository workspace are not routed through the tunnel.
- The agent is limited to one generated website task and an 18-turn budget.
- No changes to `main`; no Copilot.
