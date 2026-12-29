#!/usr/bin/env python3
"""Safe dynamic-DNS updater for MatrixFlow controller endpoints.

Providers:
  cloudflare : existing A/AAAA record via scoped DNS API token
  duckdns    : DuckDNS update endpoint
  desec      : deSEC authenticated IP update endpoint
  noip       : No-IP DDNS-key update endpoint

Credentials are read only from environment variables. Never put credentials in
command-line arguments or log URLs. This module updates DNS records only; it
does not create NAT mappings, public reachability, tunnel ingress, or TLS.
"""
from __future__ import annotations

import argparse
import base64
import ipaddress
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Callable


USER_AGENT = "MatrixFlow-DynamicDNS/0.1"
PUBLIC_IP_ENDPOINTS = {
    4: (
        "https://api.ipify.org",
        "https://checkip.amazonaws.com",
        "https://ipv4.icanhazip.com",
    ),
    6: (
        "https://api6.ipify.org",
        "https://ipv6.icanhazip.com",
    ),
}
HTTP_TIMEOUT = 8.0


class DDNSError(RuntimeError):
    """A bounded, credential-safe dynamic DNS error."""


@dataclass(frozen=True)
class UpdateResult:
    provider: str
    hostname: str
    record_type: str
    address: str
    status: str
    changed: bool
    detail: str


def _open(request: urllib.request.Request, timeout: float = HTTP_TIMEOUT) -> bytes:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read(65536)
    except urllib.error.HTTPError as exc:
        # Do not include request.full_url: DuckDNS credentials are query args.
        raise DDNSError(f"provider returned HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DDNSError(f"provider request failed: {type(exc).__name__}") from None


def _text_request(url: str, headers: dict[str, str] | None = None,
                  method: str = "GET", data: bytes | None = None) -> str:
    request = urllib.request.Request(
        url, data=data, headers={"User-Agent": USER_AGENT, **(headers or {})},
        method=method,
    )
    return _open(request).decode("utf-8", errors="replace").strip()


def validate_address(value: str, version: int | None = None) -> str:
    try:
        address = ipaddress.ip_address(value.strip())
    except ValueError as exc:
        raise DDNSError("address source did not return a valid IP address") from exc
    if version is not None and address.version != version:
        raise DDNSError(f"expected IPv{version} address")
    if not address.is_global:
        raise DDNSError("refusing to publish a non-global/private IP address")
    return str(address)


def detect_public_ip(version: int = 4, fetch: Callable[[str], str] | None = None) -> str:
    """Require two independent IP-check services to agree before an update."""
    if version not in PUBLIC_IP_ENDPOINTS:
        raise DDNSError("IP version must be 4 or 6")
    fetch = fetch or (lambda url: _text_request(url))
    answers: list[str] = []
    errors: list[str] = []
    for url in PUBLIC_IP_ENDPOINTS[version]:
        try:
            candidate = validate_address(fetch(url), version)
            if candidate not in answers:
                answers.append(candidate)
        except DDNSError as exc:
            errors.append(str(exc))
        except Exception as exc:
            errors.append(type(exc).__name__)
    if len(answers) == 1:
        # Require two distinct resolvers, not simply two identical results
        # from the same endpoint; fetch loop stores unique IPs, track successes.
        successes = 0
        for url in PUBLIC_IP_ENDPOINTS[version][:2]:
            try:
                validate_address(fetch(url), version)
                successes += 1
            except Exception:
                pass
        if successes == 2:
            return answers[0]
    if len(answers) > 1:
        raise DDNSError("public IP checkers disagree; refusing DNS update")
    raise DDNSError("could not obtain a verified public IP: " +
                    (errors[0] if errors else "no valid answers"))


def _record_type(address: str) -> str:
    return "A" if ipaddress.ip_address(address).version == 4 else "AAAA"


def _cloudflare_update(hostname: str, address: str, env: dict[str, str],
                       request_text: Callable[..., str] = _text_request) -> UpdateResult:
    token = env.get("CF_API_TOKEN", "")
    zone_id = env.get("CF_ZONE_ID", "")
    record_id = env.get("CF_RECORD_ID", "")
    if not all((token, zone_id, record_id)):
        raise DDNSError("Cloudflare requires CF_API_TOKEN, CF_ZONE_ID and CF_RECORD_ID")
    rtype = _record_type(address)
    base = (f"https://api.cloudflare.com/client/v4/zones/"
            f"{urllib.parse.quote(zone_id, safe='')}/dns_records/"
            f"{urllib.parse.quote(record_id, safe='')}")
    headers = {"Authorization": "Bearer " + token, "Accept": "application/json"}
    try:
        current = json.loads(request_text(base, headers=headers))
    except (ValueError, TypeError):
        raise DDNSError("Cloudflare returned invalid JSON") from None
    if not current.get("success") or not isinstance(current.get("result"), dict):
        raise DDNSError("Cloudflare record lookup failed")
    record = current["result"]
    if record.get("name", "").lower().rstrip(".") != hostname.lower().rstrip("."):
        raise DDNSError("Cloudflare record ID does not match the requested hostname")
    if record.get("type") != rtype:
        raise DDNSError("Cloudflare record type does not match the IP version")
    if record.get("content") == address:
        return UpdateResult("cloudflare", hostname, rtype, address,
                            "unchanged", False, "record already contains this IP")
    payload = json.dumps({"content": address, "ttl": 120}).encode("utf-8")
    patched = json.loads(request_text(
        base, headers={**headers, "Content-Type": "application/json"},
        method="PATCH", data=payload,
    ))
    if not patched.get("success") or not isinstance(patched.get("result"), dict):
        raise DDNSError("Cloudflare rejected the DNS record update")
    result = patched["result"]
    if (result.get("name", "").lower().rstrip(".") != hostname.lower().rstrip(".")
            or result.get("type") != rtype or result.get("content") != address):
        raise DDNSError("Cloudflare update response did not match the requested record")
    return UpdateResult("cloudflare", hostname, rtype, address,
                        "updated", True, "existing record updated and API-verified")


def _duckdns_update(hostname: str, address: str, env: dict[str, str],
                    request_text: Callable[..., str] = _text_request) -> UpdateResult:
    token = env.get("DUCKDNS_TOKEN", "")
    if not token:
        raise DDNSError("DuckDNS requires DUCKDNS_TOKEN")
    name = hostname.lower().rstrip(".")
    suffix = ".duckdns.org"
    if name.endswith(suffix):
        name = name[:-len(suffix)]
    if not name or "." in name or not all(c.isalnum() or c == "-" for c in name):
        raise DDNSError("DuckDNS hostname must be a single DuckDNS subdomain")
    rtype = _record_type(address)
    params = {"domains": name, "token": token, "verbose": "true"}
    params["ip" if rtype == "A" else "ipv6"] = address
    url = "https://www.duckdns.org/update?" + urllib.parse.urlencode(params)
    # Never log this URL: the DuckDNS token is in its query string by design.
    body = request_text(url)
    first = body.splitlines()[0].strip().upper() if body else ""
    if not (first.startswith("OK") or first.startswith("KO")):
        raise DDNSError("DuckDNS returned an unrecognised response")
    if first.startswith("KO"):
        raise DDNSError("DuckDNS rejected the update")
    return UpdateResult("duckdns", hostname, rtype, address,
                        "updated_or_unchanged", True, "provider acknowledged update")


def _desec_update(hostname: str, address: str, env: dict[str, str],
                  request_text: Callable[..., str] = _text_request) -> UpdateResult:
    token = env.get("DESEC_TOKEN", "")
    if not token:
        raise DDNSError("deSEC requires DESEC_TOKEN")
    rtype = _record_type(address)
    params = {"hostname": hostname, "myipv4": "preserve", "myipv6": "preserve"}
    params["myipv4" if rtype == "A" else "myipv6"] = address
    url = "https://update.dedyn.io/?" + urllib.parse.urlencode(params)
    body = request_text(url, headers={"Authorization": "Token " + token})
    # deSEC's dynDNS endpoint reports "good" after an accepted update.
    first = body.splitlines()[0].strip().lower() if body else ""
    if first not in ("good", "nochg"):
        raise DDNSError("deSEC did not confirm the dynamic DNS update")
    return UpdateResult("desec", hostname, rtype, address,
                        "updated" if first == "good" else "unchanged",
                        first == "good", "deSEC acknowledged the update")


def _noip_update(hostname: str, address: str, env: dict[str, str],
                 request_text: Callable[..., str] = _text_request) -> UpdateResult:
    username = env.get("NOIP_DDNS_USERNAME", "")
    password = env.get("NOIP_DDNS_PASSWORD", "")
    user_agent = env.get("NOIP_USER_AGENT", "")
    if not all((username, password, user_agent)):
        raise DDNSError("No-IP requires DDNS username, DDNS password and NOIP_USER_AGENT")
    token = base64.b64encode((username + ":" + password).encode()).decode("ascii")
    params = urllib.parse.urlencode({"hostname": hostname, "myip": address})
    url = "https://dynupdate.no-ip.com/nic/update?" + params
    body = request_text(url, headers={
        "Authorization": "Basic " + token,
        "User-Agent": user_agent,
    })
    pieces = body.split()
    if not pieces or pieces[0].lower() not in ("good", "nochg"):
        code = pieces[0].lower() if pieces else "empty"
        raise DDNSError("No-IP rejected the update (" + code[:32] + ")")
    rtype = _record_type(address)
    return UpdateResult("noip", hostname, rtype, address,
                        "updated" if pieces[0].lower() == "good" else "unchanged",
                        pieces[0].lower() == "good", "No-IP acknowledged the update")


PROVIDERS = {
    "cloudflare": _cloudflare_update,
    "duckdns": _duckdns_update,
    "desec": _desec_update,
    "noip": _noip_update,
}


def update(provider: str, hostname: str, address: str,
           env: dict[str, str] | None = None) -> UpdateResult:
    provider = provider.lower()
    if provider not in PROVIDERS:
        raise DDNSError("unsupported provider; choose cloudflare, duckdns, desec or noip")
    if not hostname or len(hostname) > 253 or any(ch.isspace() for ch in hostname):
        raise DDNSError("invalid hostname")
    checked = validate_address(address)
    return PROVIDERS[provider](hostname, checked, env or os.environ)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True, choices=sorted(PROVIDERS))
    parser.add_argument("--hostname", required=True)
    parser.add_argument("--ip", default=None, help="explicit public IP; otherwise use two IP checkers")
    parser.add_argument("--version", type=int, choices=(4, 6), default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        address = validate_address(args.ip, args.version) if args.ip else detect_public_ip(args.version)
        if args.dry_run:
            result = UpdateResult(args.provider, args.hostname, _record_type(address),
                                  address, "dry_run", False,
                                  "validated public IP; no DNS provider request sent")
        else:
            result = update(args.provider, args.hostname, address)
        print(json.dumps(asdict(result), sort_keys=True))
        return 0
    except DDNSError as exc:
        print(json.dumps({"status": "error", "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
