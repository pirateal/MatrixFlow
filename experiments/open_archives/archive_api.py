"""Unified, respectful search client for free public digital archives.

This is a discovery API: it returns metadata and source URLs, not a promise
that every linked item is downloadable or in the public domain.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any


USER_AGENT = "MatrixFlow-OpenArchives/0.1 (research integration; https://github.com/pirateal/MatrixFlow)"
TIMEOUT = 25


@dataclass
class Record:
    source: str
    title: str
    url: str
    identifier: str = ""
    description: str = ""
    authors: list[str] | None = None
    date: str = ""
    access: str = "unknown"
    raw: dict[str, Any] | None = None


def _get_json(url: str, headers: dict[str, str] | None = None) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as response:
        payload = response.read(8 * 1024 * 1024 + 1)
        if len(payload) > 8 * 1024 * 1024:
            raise ValueError("response exceeded 8 MiB safety limit")
        return json.loads(payload.decode("utf-8"))


def _get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as response:
        return response.read(2 * 1024 * 1024).decode("utf-8", "replace")


def _record(source: str, title: str, url: str, **kw: Any) -> Record:
    return Record(source=source, title=title or "(untitled)", url=url or "", **kw)


def search_internet_archive(query: str, limit: int = 5) -> list[Record]:
    params = urllib.parse.urlencode({"q": query, "fl[]": ["identifier", "title", "description", "date"], "rows": limit, "output": "json"}, doseq=True)
    data = _get_json("https://archive.org/advancedsearch.php?" + params)
    docs = data.get("response", {}).get("docs", [])
    return [_record("internet_archive", d.get("title", ""), "https://archive.org/details/" + d.get("identifier", ""),
                    identifier=d.get("identifier", ""), description=str(d.get("description", ""))[:1200],
                    date=str(d.get("date", "")), access="check_item_rights_and_files", raw=d) for d in docs]


def _mediawiki_search(source: str, host: str, query: str, limit: int) -> list[Record]:
    params = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "srlimit": limit, "format": "json"})
    data = _get_json(f"https://{host}/w/api.php?{params}")
    return [_record(source, x.get("title", ""), f"https://{host}/wiki/" + urllib.parse.quote(x.get("title", "").replace(" ", "_")),
                    identifier=str(x.get("pageid", "")), description=x.get("snippet", "")) for x in data.get("query", {}).get("search", [])]


def search_wikipedia(query: str, limit: int = 5) -> list[Record]:
    return _mediawiki_search("wikipedia", "en.wikipedia.org", query, limit)


def search_wikisource(query: str, limit: int = 5) -> list[Record]:
    return _mediawiki_search("wikisource", "en.wikisource.org", query, limit)


def search_wikibooks(query: str, limit: int = 5) -> list[Record]:
    return _mediawiki_search("wikibooks", "en.wikibooks.org", query, limit)


def search_open_library(query: str, limit: int = 5) -> list[Record]:
    params = urllib.parse.urlencode({"q": query, "limit": limit})
    data = _get_json("https://openlibrary.org/search.json?" + params)
    out = []
    for d in data.get("docs", []):
        key = d.get("key", "")
        out.append(_record("open_library", d.get("title", ""), "https://openlibrary.org" + key,
                           identifier=key, authors=d.get("author_name", [])[:8],
                           date=str(d.get("first_publish_year", "")), access="catalogue_and_readability_check"))
    return out


def search_gutenberg(query: str, limit: int = 5) -> list[Record]:
    params = urllib.parse.urlencode({"search": query, "languages": "en"})
    data = _get_json("https://gutendex.com/books/?" + params)
    out = []
    for d in data.get("results", [])[:limit]:
        formats = d.get("formats", {})
        preferred = formats.get("text/plain; charset=utf-8") or formats.get("text/plain")
        out.append(_record("project_gutenberg", d.get("title", ""), d.get("url") or f"https://www.gutenberg.org/ebooks/{d.get('id')}",
                           identifier=str(d.get("id", "")), authors=[a.get("name", "") for a in d.get("authors", [])],
                           date=str(d.get("copyright", "")), access="public_domain_status_varies_by_country",
                           description=preferred or "Ebook formats listed by Gutenberg"))
    return out


def search_arxiv(query: str, limit: int = 5) -> list[Record]:
    params = urllib.parse.urlencode({"search_query": "all:" + query, "start": 0, "max_results": limit})
    xml = _get_text("https://export.arxiv.org/api/query?" + params)
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in root.findall("a:entry", ns):
        title = " ".join((e.findtext("a:title", default="", namespaces=ns)).split())
        url = e.findtext("a:id", default="", namespaces=ns)
        authors = [a.findtext("a:name", default="", namespaces=ns) for a in e.findall("a:author", ns)]
        out.append(_record("arxiv", title, url, identifier=url.rsplit("/", 1)[-1], authors=authors,
                           date=e.findtext("a:published", default="", namespaces=ns),
                           description=" ".join(e.findtext("a:summary", default="", namespaces=ns).split())[:1200],
                           access="open_preprint"))
    return out


def search_openalex(query: str, limit: int = 5) -> list[Record]:
    params = urllib.parse.urlencode({"search": query, "per-page": limit, "select": "id,doi,title,publication_year,authorships,open_access,biblio"})
    data = _get_json("https://api.openalex.org/works?" + params)
    out = []
    for d in data.get("results", []):
        oa = d.get("open_access") or {}
        authors = [a.get("author", {}).get("display_name", "") for a in d.get("authorships", [])[:8]]
        out.append(_record("openalex", d.get("title", ""), d.get("doi") and ("https://doi.org/" + d["doi"].removeprefix("https://doi.org/")) or d.get("id", ""),
                           identifier=d.get("id", ""), authors=authors, date=str(d.get("publication_year", "")),
                           access="open_access" if oa.get("is_oa") else "metadata_only_or_check_landing_page",
                           description="OA status: " + str(oa.get("oa_status", "unknown"))))
    return out


def search_library_of_congress(query: str, limit: int = 5) -> list[Record]:
    params = urllib.parse.urlencode({"q": query, "fo": "json", "c": limit})
    data = _get_json("https://www.loc.gov/search/?" + params)
    out = []
    for d in data.get("results", []):
        out.append(_record("library_of_congress", d.get("title", ""), d.get("id", ""),
                           identifier=d.get("id", ""), date=str(d.get("date", "")),
                           description=str(d.get("description", ""))[:1200],
                           access="check_item_rights_and_formats"))
    return out


def search_zenodo(query: str, limit: int = 5) -> list[Record]:
    params = urllib.parse.urlencode({"q": query, "size": limit})
    data = _get_json("https://zenodo.org/api/records/?" + params)
    out = []
    for d in data.get("hits", {}).get("hits", []):
        md = d.get("metadata", {})
        links = d.get("links", {})
        out.append(_record("zenodo", md.get("title", ""), links.get("html", ""),
                           identifier=str(d.get("id", "")), date=str(md.get("publication_date", "")),
                           authors=[a.get("name", "") for a in md.get("creators", [])[:8]],
                           description=str(md.get("description", ""))[:1200],
                           access="check_record_license_and_file_access"))
    return out


SOURCES = {
    "internet_archive": search_internet_archive,
    "wikipedia": search_wikipedia,
    "wikisource": search_wikisource,
    "wikibooks": search_wikibooks,
    "open_library": search_open_library,
    "project_gutenberg": search_gutenberg,
    "arxiv": search_arxiv,
    "openalex": search_openalex,
    "library_of_congress": search_library_of_congress,
    "zenodo": search_zenodo,
}


def search(query: str, sources: list[str] | None = None, limit: int = 5) -> dict[str, Any]:
    """Search selected sources independently; one provider failure won't abort others."""
    if not query.strip():
        raise ValueError("query must not be empty")
    if not 1 <= limit <= 20:
        raise ValueError("limit must be between 1 and 20")
    selected = sources or list(SOURCES)
    results: dict[str, Any] = {}
    for name in selected:
        if name not in SOURCES:
            results[name] = {"status": "unsupported_source", "records": []}
            continue
        started = time.monotonic()
        try:
            records = SOURCES[name](query, limit)
            results[name] = {"status": "ok", "count": len(records),
                             "elapsed_ms": round((time.monotonic() - started) * 1000),
                             "records": [asdict(r) for r in records]}
        except Exception as exc:  # isolate upstream outages and schema changes
            results[name] = {"status": "error", "count": 0,
                              "elapsed_ms": round((time.monotonic() - started) * 1000),
                              "error": f"{type(exc).__name__}: {exc}", "records": []}
    return {"query": query, "results": results}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Search free public archives")
    parser.add_argument("query")
    parser.add_argument("--sources", default=",".join(SOURCES))
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(search(args.query, args.sources.split(","), args.limit), indent=2, ensure_ascii=False))
