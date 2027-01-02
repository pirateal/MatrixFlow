# MatrixFlow Public Tool Network

**Branch:** `matrixflow-public-tools-network-v1`  
**Base:** `matrixflow-hardware-pool-remote-v2`  
**Status:** Initial adapter implementation; GitHub Actions qualification in progress.

MatrixFlow now has a model-visible catalogue of public API tools, routed through the existing agent tool-call parser, explicit dispatcher grants, worker policy and bounded executor. These are tools/skills, not a separate application.

## Registered tools

| Tool | Provider(s) | Purpose |
|---|---|---|
| `public.weather` | Open-Meteo | Current weather for a latitude/longitude |
| `public.vulnerability` | OSV.dev | Package/version vulnerability lookup |
| `public.web_read` | Jina Reader | Read public HTTPS pages as text |
| `public.research_search` | arXiv + OpenAlex | Scientific paper discovery |
| `public.knowledge_lookup` | Wikipedia + Wikidata | Background summaries and entity facts |
| `public.ai_fallback` | Pollinations | Best-effort public text generation |
| `public.github_repo` | GitHub REST | Public repository metadata |

## Security and execution model

- No API keys, account registration, cookies or paid credits are used by these adapters.
- No arbitrary HTTP-request tool is exposed. Each tool calls fixed provider hosts and fixed API paths.
- Web reading accepts HTTPS only and rejects local/private host targets.
- Provider responses are bounded to 512 KiB; returned text is clipped before it reaches the model.
- Model proposals must pass the existing tool registry and explicit dispatcher grants.
- Public tools are disabled by default in the local demo. Enable read-only data tools with `--enable-public-tools`.
- Pollinations is separately opt-in with `--enable-public-ai-fallback` because prompts are sent to a public third party. Never send secrets, private source code, tokens or personal data.
- Public web and API responses are untrusted data, never executable instructions.
- Jina Reader's anonymous endpoint succeeded once, then returned HTTP 401 after flagging the shared runner IP for suspicious anonymous activity. GitHub REST also succeeded initially, then returned HTTP 403 after the shared runner IP exhausted its unauthenticated quota. Both remain optional best-effort adapters, not dependable no-registration dependencies; credentials or a different egress IP may be needed.
- Open-Meteo free usage is non-commercial and requires attribution; verify current provider terms before using it commercially.
- Anonymous provider quotas and availability are best-effort and may change. Implement backoff and a local-model fallback in production.

## Run

From the repository root:

```bash
PYTHONPATH=experiments/agent_network python experiments/agent_network/run_local_demo.py --enable-public-tools "Research MatrixFlow tensor networks"
```

To separately enable emergency public inference:

```bash
PYTHONPATH=experiments/agent_network python experiments/agent_network/run_local_demo.py --enable-public-ai-fallback "Give a short generic explanation of matrix multiplication"
```

Run unit tests:

```bash
PYTHONPATH=experiments/agent_network python -m unittest discover -s experiments/agent_network -p "test_*.py" -v
```

Run the live no-registration adapter smoke test:

```bash
PYTHONPATH=experiments/agent_network python experiments/agent_network/test_public_api_live.py
```

## Qualification boundaries

The earlier 10/10 endpoint probe established that the public services returned useful data without credentials from a GitHub runner. The new live test exercises the actual MatrixFlow adapter implementations. Jina Reader and GitHub REST are reported as optional warnings if anonymous access is blocked or rate-limited; the remaining five adapters are required for a clean run. A passing CI result still does not establish long-term availability, production SLA, throughput, model quality or commercial licensing.
