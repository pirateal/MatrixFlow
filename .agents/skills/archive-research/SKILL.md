---
name: archive-research
description: Search public digital libraries and archives, retrieve metadata and permitted sample content, validate downloads, and preserve reproducible results for MatrixFlow research workflows.
---

# Archive Research Skill

## Purpose

Use this skill when MatrixFlow needs to discover books, historical documents, encyclopedic material, research about people or topics, or archival audio/video. Run network retrieval from an isolated GitHub Actions Ubuntu runner so the experiment is reproducible and does not depend on the assistant's local network.

## Operating principles

- Keep experiments on a dedicated branch. Do not modify or merge to `main` without explicit approval.
- The GitHub Actions runner performs HTTP requests and downloads. The assistant configures workflows, reviews logs, and interprets artifacts.
- Start with catalogue search and metadata. Retrieve only the specific content needed for the research task.
- Respect copyright, licence terms, archive access restrictions, and rate limits. A file being hosted by an archive does not mean it is public domain.
- Download full books or media only when the source clearly permits it (for example, public domain or a compatible Creative Commons licence), or when the user has supplied the rights/authorization. Otherwise retain bibliographic metadata, permitted excerpts, and links.
- Do not bypass paywalls, access controls, DRM, or throttling. Use a descriptive User-Agent and conservative request rates.
- Record failures accurately: HTTP 429 is rate limiting/quota, timeout is inconclusive, and metadata success is not proof of content retrieval.

## Supported discovery sources

### Internet Archive

- Advanced Search: `https://archive.org/advancedsearch.php`
- Item metadata and file listing: `https://archive.org/metadata/{identifier}`
- File download pattern: `https://archive.org/download/{identifier}/{filename}`
- Query with explicit fields such as `identifier,title,creator,year,mediatype,licenseurl,rights`.
- Inspect item metadata and each candidate file before downloading. Prefer small text samples for initial tests.

### Open Library

- Search: `https://openlibrary.org/search.json?q={query}`
- Retrieve a work record using its returned key, for example `https://openlibrary.org/works/OL...W.json`.
- Use for bibliographic discovery and work/edition metadata, not as an unrestricted bulk-download backend. Follow its published rate limits and API guidance.

### Wikipedia / MediaWiki

- Search and extract via the MediaWiki API:
  `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={query}&format=json`
- Retrieve plain introductory extracts with `prop=extracts&explaintext=1&exintro=1`.
- Respect rate limits; a 429 should be retried later with backoff rather than hammered.

### Wikidata

- Use the Wikidata API or SPARQL endpoint for entity labels, descriptions, identifiers, and structured relationships.
- Preserve entity IDs and source URLs in the result manifest.

### Project Gutenberg / Gutendex

- Gutendex API: `https://gutendex.com/books/?search={query}`
- Gutenberg text files may be available at item-specific URLs, e.g. `https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt`.
- Confirm the applicable country-specific copyright status and Gutenberg terms before redistributing downloaded files. A successful download is not a universal determination of public-domain status.

### Google Books

- Books API: `https://www.googleapis.com/books/v1/volumes?q={query}`
- A 429 may indicate quota exhaustion. Record the response and use other catalogues; do not interpret it as proof that the book does not exist.

## Retrieval procedure

1. **Define the subject and scope.** Record topic terms, date range, desired formats, and whether the user wants metadata, extracts, or complete files.
2. **Search multiple catalogues.** Start with Internet Archive and Open Library for books; Wikipedia/Wikidata for contextual and structured information; Gutenberg for eligible public-domain texts; use other relevant catalogues when appropriate.
3. **Capture provenance.** For each result record source, canonical URL, identifier, title, creator, publication date, media type, query, retrieval timestamp, HTTP status, and licence/rights metadata.
4. **Inspect item metadata.** For Internet Archive items, inspect the metadata JSON and file list. Do not infer a file's licence from the collection title.
5. **Choose a permitted file.** Prefer text formats for books and small preview clips for audiovisual tests. Check the item-level rights statement and, where possible, file-level metadata.
6. **Download conservatively.** Set connection/read timeouts and explicit maximum byte limits. Use bounded retries with exponential backoff for transient errors. Never download an entire collection by default.
7. **Validate.** Check HTTP status, content type, byte count, non-empty content, file signature where practical, and SHA-256. Reject HTML error pages saved with a media extension.
8. **Preserve results.** Write a machine-readable JSON manifest and a concise human-readable summary. Upload both plus permitted sample files as a GitHub Actions artifact.
9. **Report honestly.** Separate search matches, metadata retrieved, excerpts retrieved, complete files downloaded, and files rejected/not downloaded due to rights or technical problems.

## MatrixFlow runner implementation

- Use GitHub Actions on Ubuntu-hosted runners for reproducible CPU-only retrieval.
- Keep credentials out of source code and logs. Prefer public endpoints that do not require keys.
- Use Python standard-library `urllib`, `json`, `hashlib`, and `pathlib` for a minimal dependency footprint.
- Store outputs in a dedicated directory such as `archive_results/`.
- Upload artifacts with `actions/upload-artifact@v4` and a bounded retention period.
- For future distributed retrieval, treat each catalogue request/download as a bounded task. Store completed objects by SHA-256 and retain a manifest linking hashes to source identifiers and licence metadata. Verify hashes after transfer between nodes.
- Keep network discovery separate from MatrixFlow compute benchmarks; do not claim cache acceleration or distributed speedup based solely on successful HTTP retrieval.

## Result schema

Each source record should include, where available:

- `source`, `query`, `canonical_url`, `identifier`
- `title`, `creator`, `publication_year`, `media_type`
- `http_status`, `retrieved_at_utc`
- `license_url`, `rights_statement`, `download_permission_basis`
- `file_name`, `content_type`, `bytes`, `sha256`
- `download_status`, `failure_reason`

## Acceptance criteria

A probe is successful only when it distinguishes the following:

- **Discovery:** a catalogue returned matching records.
- **Metadata retrieval:** a selected record's metadata was fetched and parsed.
- **Content retrieval:** actual text/media bytes were downloaded and validated.
- **Rights review:** a documented permission basis exists for retaining or redistributing the downloaded file.

A successful workflow run alone is not sufficient. Review its job logs and artifact contents before reporting completion.
