#!/usr/bin/env python3
"""Allocate one-click browser session links and keep their private grant active."""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

URL_RE = re.compile(
    r"https://(?:[A-Za-z0-9.-]+\.(?:free\.pinggy\.net|run\.pinggy-free\.link)"
    r"|[A-Za-z0-9-]+\.app\.lhr\.life)"
)
RESOLVERS = {
    "cloudflare": "https://cloudflare-dns.com/dns-query",
    "google": "https://dns.google/resolve",
}
SERVICES = {
    "dashboard": {"port": 8080, "marker": b"MatrixFlow Unified Workstation"},
    "desktop": {"port": 8081, "marker": None},
    "code": {"port": 8082, "marker": None},
}

ACCESS_COOKIE = "matrixflow_access"
ACCESS_TOKEN_HEX_LENGTH = 48


def validate_access_token(access_token: str) -> None:
    if not isinstance(access_token, str) or len(access_token) != ACCESS_TOKEN_HEX_LENGTH:
        raise ValueError("A 48-character session access token is required.")
    try:
        int(access_token, 16)
    except ValueError as exc:
        raise ValueError("Session access token must be hexadecimal.") from exc


def build_access_url(base_url: str, access_token: str) -> str:
    """Build a one-click URL that exchanges the grant for an HttpOnly cookie."""
    validate_access_token(access_token)
    parts = urlsplit(base_url)
    if parts.scheme != "https" or not parts.netloc or parts.username or parts.password:
        raise ValueError("Session endpoint must be an HTTPS origin without embedded credentials.")
    return base_url.rstrip("/") + "/?" + urlencode({"access": access_token})


def launch_tunnel(name: str, port: int, provider: str, log_dir: Path):
    options = [
        "ssh", "-T", "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=10",
        "-o", "ServerAliveCountMax=3",
    ]
    if provider == "pinggy":
        command = options + ["-p", "443", "-R0:127.0.0.1:" + str(port), "free.pinggy.io"]
    elif provider == "localhost.run":
        command = options + ["-R", "80:127.0.0.1:" + str(port), "nokey@localhost.run"]
    else:
        raise ValueError("Unknown ingress provider.")
    log_path = log_dir / (name + "-" + provider.replace(".", "-") + ".log")
    stream = open(log_path, "ab", buffering=0)
    try:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        stream.close()
    return process, log_path


def stop_process(process) -> None:
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def collect_urls(process, log_path: Path, timeout: int = 120) -> list[str]:
    deadline = time.monotonic() + timeout
    urls: list[str] = []
    last_new_url = None
    while time.monotonic() < deadline:
        try:
            content = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            content = ""
        found = URL_RE.findall(content)
        for url in found:
            if url not in urls:
                urls.append(url.rstrip(".,)"))
                last_new_url = time.monotonic()
                print("INGRESS_CANDIDATE " + urls[-1], flush=True)
        if process.poll() is not None:
            break
        if urls and last_new_url is not None and time.monotonic() - last_new_url >= 3:
            break
        time.sleep(0.5)
    if not urls:
        try:
            diagnostic = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
        except OSError:
            diagnostic = "No tunnel log was created."
        raise RuntimeError("Tunnel did not announce a URL: " + diagnostic[-800:])
    return urls


def doh_has_address(host: str, endpoint: str) -> bool:
    for record in ("A", "AAAA"):
        url = endpoint + "?" + urlencode({"name": host, "type": record})
        request = Request(url, headers={
            "accept": "application/dns-json",
            "user-agent": "MatrixFlow-Workstation-Session/1",
        })
        try:
            with urlopen(request, timeout=8) as response:
                payload = json.loads(response.read(65536).decode("utf-8"))
            if payload.get("Status") == 0 and any(
                item.get("type") in (1, 28) for item in (payload.get("Answer") or [])
            ):
                return True
        except Exception:
            pass
    return False


def public_probe(url: str, name: str, access_token: str) -> tuple[bool, str]:
    validate_access_token(access_token)
    headers = {
        "User-Agent": "MatrixFlow-Unified-Workstation/1.0",
        "X-Pinggy-No-Screen": "1",
        "Cookie": ACCESS_COOKIE + "=" + access_token,
    }
    request = Request(url + "/", headers=headers)
    try:
        with urlopen(request, timeout=15) as response:
            body = response.read(512 * 1024)
            if response.status != 200:
                return False, "HTTP_" + str(response.status)
            marker = SERVICES[name]["marker"]
            if marker and marker not in body:
                return False, "HTTP_200_WRONG_DASHBOARD_PAGE"
            return True, "HTTP_200_PASS"
    except Exception as exc:
        return False, type(exc).__name__ + ": " + str(exc)[:180]


def qualify(urls: list[str], name: str, access_token: str, timeout: int = 120) -> str:
    last = "DNS or HTTPS not ready"
    for url in urls:
        host = urlsplit(url).hostname
        if not host:
            continue
        deadline = time.monotonic() + timeout
        attempt = 0
        while time.monotonic() < deadline:
            attempt += 1
            dns = {
                provider: doh_has_address(host, endpoint)
                for provider, endpoint in RESOLVERS.items()
            }
            if all(dns.values()):
                ok, detail = public_probe(url, name, access_token)
                if ok:
                    print("SESSION_ENDPOINT_PASS service=" + name + " url=" + url,
                          flush=True)
                    return url
                last = detail
            else:
                last = (
                    "DNS_GATE cloudflare=" + str(int(dns["cloudflare"]))
                    + " google=" + str(int(dns["google"]))
                )
            if attempt in (1, 10, 20, 30):
                print(
                    "SESSION_ENDPOINT_CHECK service=" + name
                    + " attempt=" + str(attempt) + " result=" + last,
                    flush=True,
                )
            time.sleep(2)
    raise RuntimeError(name + " public HTTPS qualification failed: " + last)


def encrypted_access_token(access_token: str, public_key: str) -> str:
    result = subprocess.run([
        "openssl", "pkeyutl", "-encrypt", "-pubin", "-inkey", public_key,
        "-pkeyopt", "rsa_padding_mode:oaep", "-pkeyopt", "rsa_oaep_md:sha256",
    ], input=access_token.encode("ascii"), capture_output=True, check=True)
    return base64.b64encode(result.stdout).decode("ascii")


def start_session(args) -> None:
    access_token = args.access_token
    validate_access_token(access_token)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    state_path = Path(args.state_file)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    bundle_path = Path(args.bundle_file)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    processes = {}
    preserve = False
    try:
        urls = {}
        providers = {}
        for name, meta in SERVICES.items():
            last_error = None
            for provider in ("pinggy", "localhost.run"):
                process, log_path = launch_tunnel(name, meta["port"], provider, log_dir)
                processes[name] = process
                try:
                    candidates = collect_urls(process, log_path)
                    print(
                        "SESSION_CANDIDATES service=" + name + " provider=" + provider
                        + " count=" + str(len(candidates)),
                        flush=True,
                    )
                    urls[name] = qualify(candidates, name, access_token)
                    providers[name] = provider
                    break
                except Exception as exc:
                    last_error = exc
                    stop_process(process)
                    print(
                        "SESSION_PROVIDER_FALLBACK service=" + name
                        + " provider=" + provider + " error=" + str(exc)[:220],
                        flush=True,
                    )
            else:
                raise RuntimeError("No public HTTPS ingress for " + name + ": " + str(last_error))

        # Rewrite dashboard links on the runner to the external, qualified endpoints.
        index_path = Path(__file__).with_name("index.html")
        page = index_path.read_text(encoding="utf-8")
        page = page.replace("http://127.0.0.1:3001", build_access_url(urls["desktop"], access_token))
        page = page.replace("http://127.0.0.1:8443", build_access_url(urls["code"], access_token))
        index_path.write_text(page, encoding="utf-8")

        ciphertext = encrypted_access_token(access_token, args.public_key)
        run_id = os.environ.get("GITHUB_RUN_ID", "unknown")
        bundle = {
            "service": "MatrixFlow Unified Workstation",
            "run_id": run_id,
            "access": "passwordless-click-to-open",
            "access_token_ciphertext_rsa_oaep_sha256": ciphertext,
            "endpoints": {
                name: {"url": urls[name], "provider": providers[name]}
                for name in SERVICES
            },
            "warning": "Temporary GitHub-hosted runner. Free ingress may expire after approximately 60 minutes.",
        }
        bundle_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        os.chmod(bundle_path, 0o644)
        state = {
            "run_id": run_id,
            "urls": urls,
            "providers": providers,
            "pids": {name: process.pid for name, process in processes.items()},
        }
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        os.chmod(state_path, 0o600)

        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a", encoding="utf-8") as handle:
                handle.write("# MatrixFlow Unified Workstation — live runner\n\n")
                handle.write("| Service | Provider | HTTPS endpoint |\n|---|---|---|\n")
                for name in SERVICES:
                    handle.write(
                        "| " + name.capitalize() + " | " + providers[name]
                        + " | " + urls[name] + " |\n"
                    )
                handle.write(
                    "\n**Login:** no username or password. Open the private one-click links; session grants are not printed in public logs.\n"
                )
                handle.write(
                    "All endpoints passed Cloudflare DoH + Google DoH and external HTTPS checks.\n"
                )
                handle.write(
                    "This temporary runner is not a permanent worker node or stable hostname.\n"
                )
        for name in SERVICES:
            print("SESSION_URL " + name + "=" + urls[name], flush=True)
        print("SESSION_LOGIN passwordless-click-to-open", flush=True)
        print("ACCESS_TOKEN_ENCRYPTED_IN_PRIVATE_HANDOFF=true", flush=True)
        print("SESSION_HANDOFF_ARTIFACT=" + str(bundle_path), flush=True)
        preserve = True
    finally:
        if not preserve:
            for process in processes.values():
                stop_process(process)


def keepalive_session(args) -> None:
    access_token = args.access_token
    validate_access_token(access_token)
    state = json.loads(Path(args.state_file).read_text(encoding="utf-8"))
    pids = state["pids"]
    urls = state["urls"]
    until = time.monotonic() + args.duration
    count = 0
    while time.monotonic() < until:
        time.sleep(min(60, max(1, until - time.monotonic())))
        count += 1
        for name in SERVICES:
            pid = int(pids[name])
            try:
                os.kill(pid, 0)
            except OSError as exc:
                raise RuntimeError("Ingress process exited for " + name) from exc
            ok, detail = public_probe(urls[name], name, access_token)
            if not ok:
                raise RuntimeError("Public keepalive failed for " + name + ": " + detail)
        if count % 5 == 0:
            print(
                "SESSION_KEEPALIVE_PASS checks=" + str(count * 3)
                + " services=dashboard,desktop,code",
                flush=True,
            )
    print("SESSION_DURATION_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--start-only", action="store_true")
    group.add_argument("--keepalive", action="store_true")
    parser.add_argument("--access-token", default=os.environ.get("SESSION_ACCESS_TOKEN"))
    parser.add_argument("--public-key")
    parser.add_argument("--state-file", required=True)
    parser.add_argument("--bundle-file")
    parser.add_argument("--log-dir", default="/tmp/matrixflow-unified-tunnels")
    parser.add_argument("--duration", type=int, default=2400)
    args = parser.parse_args()

    if args.start_only:
        if not args.public_key or not args.bundle_file:
            parser.error("--start-only requires --public-key and --bundle-file")
        start_session(args)
    else:
        if not 60 <= args.duration <= 2700:
            parser.error("duration must be between 60 and 2700 seconds")
        keepalive_session(args)


if __name__ == "__main__":
    main()
