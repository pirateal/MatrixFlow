"""Read-only Hugging Face Hub model discovery using the public JSON API."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


API = "https://huggingface.co/api/models"


def search_models(
    query: str = "",
    *,
    task: str | None = None,
    limit: int = 20,
    timeout: float = 20.0,
) -> list[dict[str, Any]]:
    """Search model metadata; does not download weights or execute model code."""
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    params: dict[str, str | int] = {"limit": limit, "full": "true"}
    if query:
        params["search"] = query
    if task:
        params["pipeline_tag"] = task
    url = f"{API}?{urlencode(params)}"
    request = Request(url, headers={"User-Agent": "HyperCloud-AI/0.1"})
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Unexpected Hugging Face API response")
    models = []
    for item in payload:
        if not isinstance(item, dict) or not item.get("modelId"):
            continue
        models.append({
            "model_id": item.get("modelId"),
            "pipeline_tag": item.get("pipeline_tag"),
            "library_name": item.get("library_name"),
            "tags": item.get("tags", []),
            "downloads": item.get("downloads"),
            "likes": item.get("likes"),
            "last_modified": item.get("lastModified"),
            "gated": item.get("gated", False),
            "private": item.get("private", False),
            "sha": item.get("sha"),
            "safetensors": item.get("safetensors"),
            "url": "https://huggingface.co/" + quote(item["modelId"], safe="/"),
        })
    return models
