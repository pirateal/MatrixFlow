# MatrixFlow Open Archives API — initial experiment

Branch: `matrixflow-open-archives-api-v1`

This experiment builds a standard-library Python discovery API and probes live public endpoints from GitHub Actions on Ubuntu x86-64 and ARM64.

## Included public connectors

- Internet Archive Advanced Search API — metadata discovery; item file access and rights must be checked separately.
- Wikipedia, Wikisource and Wikibooks — MediaWiki Action API search.
- Open Library — book catalogue/search API; not a bulk backend. Its current guidance asks clients to identify themselves, cache results and use monthly dumps for bulk use. Unidentified default limit is 1 request/second; identified clients are documented at 3 requests/second.
- Project Gutenberg via Gutendex — book metadata and available ebook format links; territorial copyright status still matters.
- arXiv — Atom search API for preprints and papers.
- OpenAlex — scholarly works metadata and OA status; casual no-key queries work, while a free API key increases daily allowance and enables cursor paging.
- Library of Congress — JSON search API.
- Zenodo — public records API.

## Sources requiring separate onboarding / credentials

The first runner experiment does not call these automatically because a valid key or institutional access is needed for reliable testing:
- Trove API: request an API key from the National Library of Australia.
- Europeana API: register for an API key; public read access is free.
- CORE API: API key required for the API.
- DOAJ: use its documented API access and confirm current key/usage terms before production integration.

## Unified API

`experiments/open_archives/archive_api.py` exposes `search(query, sources=None, limit=5)` and a CLI. Each upstream is isolated: an outage/schema change at one provider does not abort other results. Records normalize source, title, URL, identifier, authors, date, description and an access/rights hint.

Example:
```bash
python -m experiments.open_archives.archive_api "FPGA architecture" --limit 5
```

This is a discovery layer, not a universal content mirror. It deliberately returns source URLs and metadata; it does not bypass access controls, copyright, lending restrictions, API rate limits or provider terms. Do not use GitHub-hosted runners to bulk-download whole archives. Cache small search results and retrieve full text only where the source explicitly permits it.

## Qualification

The workflow runs live probes independently on x86-64 and ARM64, writes JSON result artifacts and tests that at least six of the nine unauthenticated public connectors respond. A green run is evidence of endpoint reachability at that time, not a permanent availability guarantee or proof that every record is freely downloadable.

## Next steps after the runner report

1. Add keyed adapters for Trove, Europeana and CORE after credential provisioning.
2. Add explicit licence/rights extraction per provider, rather than relying on generic access hints.
3. Add normalized pagination, deduplication (DOI, ISBN, IA identifier, Wikidata QID), caching and per-host rate limits.
4. Add a retrieval layer for permitted full text, with provenance and licence metadata retained alongside each downloaded object.
5. Consider a small FastAPI service only after the connector layer is validated; keep the initial client dependency-free.
