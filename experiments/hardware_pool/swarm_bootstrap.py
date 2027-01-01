#!/usr/bin/env python3
"""Small, tested boot helpers shared by the MatrixFlow swarm workflow."""
from __future__ import annotations
import re

_QUICK_TUNNEL_URL = re.compile(
    r"https://[A-Za-z0-9][A-Za-z0-9.-]*\.trycloudflare\.com(?=$|[/\s])"
)

def extract_quick_tunnel_url(log_text: str) -> str | None:
    """Extract the first Quick Tunnel URL from cloudflared's startup banner."""
    if not isinstance(log_text, str):
        raise TypeError("cloudflared log text must be a string")
    match = _QUICK_TUNNEL_URL.search(log_text)
    return match.group(0) if match else None
