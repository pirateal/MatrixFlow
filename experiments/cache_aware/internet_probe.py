#!/usr/bin/env python3
"""Small, bounded outbound-network probe for a GitHub-hosted Linux runner."""
import socket
import time
import urllib.error
import urllib.request

TARGETS = [
    ("github.com", "https://github.com/"),
    ("api.github.com", "https://api.github.com/"),
    ("pypi.org", "https://pypi.org/"),
    ("huggingface.co", "https://huggingface.co/"),
    ("example.com", "https://example.com/"),
]

print("MatrixFlow GitHub runner internet probe")
print("No credentials are read or transmitted; each HTTPS response is capped at 512 bytes.")
print("Proxy configured:", bool(__import__("os").environ.get("HTTPS_PROXY") or __import__("os").environ.get("https_proxy")))
passed = 0
for host, url in TARGETS:
    dns_start = time.perf_counter()
    try:
        socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        dns_ms = (time.perf_counter() - dns_start) * 1000
        dns_result = "PASS"
    except Exception as exc:
        dns_ms = (time.perf_counter() - dns_start) * 1000
        dns_result = f"FAIL ({type(exc).__name__}: {exc})"
    http_start = time.perf_counter()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "MatrixFlow-Runner-Network-Probe/1.0"})
        with urllib.request.urlopen(req, timeout=8) as response:
            response.read(512)
            status = response.status
        http_ms = (time.perf_counter() - http_start) * 1000
        http_result = f"PASS HTTP {status}"
        passed += 1
    except urllib.error.HTTPError as exc:
        http_ms = (time.perf_counter() - http_start) * 1000
        # An HTTP response proves DNS, TCP and TLS connectivity even if access is denied.
        http_result = f"REACHABLE HTTP {exc.code}"
        passed += 1
    except Exception as exc:
        http_ms = (time.perf_counter() - http_start) * 1000
        http_result = f"FAIL ({type(exc).__name__}: {exc})"
    print(f"{host}: DNS {dns_result} {dns_ms:.1f} ms | HTTPS {http_result} {http_ms:.1f} ms")

print(f"HTTPS endpoints reachable: {passed}/{len(TARGETS)}")
if passed == 0:
    raise SystemExit("No tested public HTTPS endpoint was reachable.")
