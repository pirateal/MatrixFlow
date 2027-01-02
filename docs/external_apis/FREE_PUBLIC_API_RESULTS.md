# MatrixFlow: no-registration public API probe results

**Test date:** 2027-01-02  
**Git branch:** `matrixflow-free-public-api-probe-v1`  
**GitHub Actions run:** [53246613781](https://github.com/pirateal/MatrixFlow/actions/runs/53246613781)  
**Result:** 10/10 endpoint/payload checks passed.  
**Credentials:** none. No account registration, API key, cookies, paid credits, or provider secrets were used.

This is an endpoint reachability and response-shape smoke test, not a stress test, SLA guarantee, or proof that every downstream feature is unrestricted. Public quotas and terms can change.

| Service | Result | Observed latency | MatrixFlow capability |
|---|---:|---:|---|
| Open-Meteo | PASS | 205 ms | Weather and environmental context for simulations and agents. Free tier is non-commercial and requires attribution; check terms before commercial use. |
| OSV.dev | PASS | 539 ms | Software supply-chain and vulnerability checks by package/version. |
| Wikipedia REST | PASS | 122 ms | General reference retrieval and article summaries. |
| Wikidata entity API | PASS | 398 ms | Structured entity lookup and knowledge-graph facts. |
| GitHub REST (public rate-limit endpoint) | PASS | 110 ms | Public repository and development-agent operations. Unauthenticated REST quota is limited; inspect response headers/rate endpoint. |
| arXiv API | PASS | 145 ms | Research-paper search and metadata. Respect service usage guidance and avoid high-frequency polling. |
| Jina Reader | PASS | 400 ms | Convert public web pages into model-friendly text. Anonymous access works but has lower limits than keyed access. |
| Pollinations text API | PASS | 546 ms | **Actual no-key text generation worked** in this probe. Treat as best-effort community/public inference, not a guaranteed quota or production SLA. |
| Hugging Face model catalogue | PASS | 138 ms | Discover public model metadata. **This only proves catalogue access; it does not prove free, anonymous model inference.** |
| OpenAlex | PASS | 300 ms | Scholarly works, authors, institutions, references and citation discovery. |

## Recommended MatrixFlow skill adapters

1. **Research skill:** arXiv + OpenAlex + Wikipedia + Wikidata. Search, normalize, deduplicate, and cite research and background sources.
2. **Web-reading skill:** Jina Reader. Fetch a URL and return readable text to an agent; add domain allowlists, size limits, and per-host rate limiting.
3. **Software-security skill:** OSV.dev. Check dependencies and versions during repository inspection and before accepting generated code.
4. **Public-code skill:** GitHub REST. Inspect public repositories, releases, issues and source metadata; use unauthenticated quotas conservatively.
5. **Environment skill:** Open-Meteo. Add current conditions and forecasts to simulations; preserve attribution and the non-commercial restriction.
6. **Free-inference adapter:** Pollinations. Keep it behind a provider interface with strict timeouts, output limits, retries/backoff and a local-model fallback. Do not send secrets or private code to an unauthenticated public inference service.
7. **Model-discovery skill:** Hugging Face catalogue. Use it to discover model cards and metadata only; inference requires a separate endpoint/runtime and may require credentials.

## Important separation

- **No-registration services that returned useful data:** Open-Meteo, OSV.dev, Wikipedia, Wikidata, GitHub public REST, arXiv, Jina Reader, OpenAlex.
- **No-registration AI generation:** Pollinations text endpoint generated a response successfully once.
- **No-registration model discovery only:** Hugging Face catalogue. This is not a free inference endpoint test.
- This run did **not** test sustained throughput, concurrency, rate-limit exhaustion, reliability over time, model quality, privacy guarantees, or commercial licensing.

## Reproduction

Run:

`python3 experiments/external_apis/free_public_api_probe.py`

The script writes `free-api-probe.json` and `free-api-probe.md`. The GitHub Actions workflow uploads both as a 30-day artifact. It uses Python's standard library and no credentials.

