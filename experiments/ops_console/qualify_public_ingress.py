#!/usr/bin/env python3
"""Qualify temporary public HTTPS ingress for the MatrixFlow Operations Console.

This is a deployment qualification harness, not the MatrixFlow private worker
router. It tests Cloudflare Quick Tunnel, Pinggy HTTP mode, then localhost.run.
A provider is accepted only after an external HTTPS request returns the page.
"""
from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

PROVIDER_ORDER = ("cloudflare", "pinggy", "localhost.run")


PAGE_MARKER = b"MatrixFlow Operations Console"
URL_PATTERNS = {
    "cloudflare": re.compile(r"https://[A-Za-z0-9-]+\.trycloudflare\.com"),
    # Pinggy free SSH currently advertises both free.pinggy.net and
    # run.pinggy-free.link endpoints; accept either published HTTPS host.
    "pinggy": re.compile(r"https://(?:[A-Za-z0-9.-]*\.free\.pinggy\.net|[A-Za-z0-9.-]*\.run\.pinggy-free\.link)"),
    # localhost.run currently announces a rotating app.lhr.life tunnel hostname.
    # Do not mistake documentation links such as admin.localhost.run for a tunnel.
    "localhost.run": re.compile(r"https://(?:[A-Za-z0-9-]+\.app\.lhr\.life|(?!admin\.)[A-Za-z0-9-]+\.localhost\.run)"),
}


def command_for(provider: str) -> list[str]:
    if provider == "cloudflare":
        return [
            "cloudflared", "tunnel", "--no-autoupdate", "--loglevel", "info",
            "--url", "http://127.0.0.1:8080",
        ]
    if provider == "pinggy":
        # HTTP mode is the default Pinggy mode. Do NOT use tcp@ here: that
        # produces a raw TCP endpoint, not the browser HTTPS URL we need.
        return [
            "ssh", "-T", "-p", "443",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3",
            "-R0:127.0.0.1:8080", "free.pinggy.io",
        ]
    if provider == "localhost.run":
        return [
            "ssh", "-T",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3",
            "-R", "80:127.0.0.1:8080", "nokey@localhost.run",
        ]
    raise ValueError("unsupported provider: " + provider)


def _reader(pipe, output: queue.Queue[str | None], provider: str) -> None:
    try:
        for line in iter(pipe.readline, ""):
            line = line.rstrip("\r\n")
            print(f"[{provider}] {line}", flush=True)
            output.put(line)
    finally:
        output.put(None)


def launch(provider: str) -> tuple[subprocess.Popen[str], queue.Queue[str | None]]:
    cmd = command_for(provider)
    print(f"Starting {provider}: {' '.join(cmd)}", flush=True)
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    output: queue.Queue[str | None] = queue.Queue()
    assert process.stdout is not None
    threading.Thread(
        target=_reader, args=(process.stdout, output, provider),
        daemon=True, name=f"{provider}-output",
    ).start()
    return process, output


def stop_process(process: subprocess.Popen[str] | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def wait_for_url(
    provider: str,
    process: subprocess.Popen[str],
    output: queue.Queue[str | None],
    timeout: int = 120,
) -> str:
    deadline = time.monotonic() + timeout
    url = None
    registered = provider != "cloudflare"
    while time.monotonic() < deadline:
        if process.poll() is not None and output.empty():
            raise RuntimeError(f"{provider} process exited before publishing a URL")
        try:
            line = output.get(timeout=0.5)
        except queue.Empty:
            continue
        if line is None:
            if process.poll() is not None:
                break
            continue
        if provider == "cloudflare" and "Registered tunnel connection" in line:
            registered = True
        match = URL_PATTERNS[provider].search(line)
        if match:
            url = match.group(0).rstrip(".,)")
        if url and registered:
            print(f"{provider} announced a usable candidate: {url}", flush=True)
            return url
    raise TimeoutError(f"{provider} did not announce its public URL within {timeout}s")


def wait_for_candidate_urls(
    provider: str,
    process: subprocess.Popen[str],
    output: queue.Queue[str | None],
    timeout: int = 120,
) -> list[str]:
    """Collect every provider-issued endpoint, not documentation URLs."""
    deadline = time.monotonic() + timeout
    candidates: list[str] = []
    first_seen = None
    while time.monotonic() < deadline:
        if process.poll() is not None and output.empty():
            break
        wait = 0.5 if first_seen is None else min(0.5, max(0.05, first_seen + 3 - time.monotonic()))
        try:
            line = output.get(timeout=wait)
        except queue.Empty:
            if first_seen is not None and time.monotonic() >= first_seen + 3:
                break
            continue
        if line is None:
            if process.poll() is not None:
                break
            continue
        match = URL_PATTERNS[provider].search(line)
        if match:
            url = match.group(0).rstrip(".,)")
            if url not in candidates:
                candidates.append(url)
                first_seen = first_seen or time.monotonic()
    if not candidates:
        raise TimeoutError(f"{provider} did not announce a usable tunnel endpoint within {timeout}s")
    for url in candidates:
        print(f"{provider} announced tunnel candidate: {url}", flush=True)
    return candidates


def wait_for_urls(
    provider: str,
    process: subprocess.Popen[str],
    output: queue.Queue[str | None],
    timeout: int = 120,
    settle_seconds: float = 2.5,
    maximum: int = 4,
) -> list[str]:
    """Collect all distinct tunnel URLs announced by an SSH provider."""
    deadline = time.monotonic() + timeout
    urls: list[str] = []
    last_candidate_at = None
    while time.monotonic() < deadline:
        if process.poll() is not None and output.empty():
            if urls:
                break
            raise RuntimeError(f"{provider} process exited before publishing a tunnel URL")
        remaining = deadline - time.monotonic()
        if urls and last_candidate_at is not None:
            remaining = min(remaining, max(0.05, settle_seconds - (time.monotonic() - last_candidate_at)))
        try:
            line = output.get(timeout=min(0.5, max(0.05, remaining)))
        except queue.Empty:
            if urls and last_candidate_at is not None and time.monotonic() - last_candidate_at >= settle_seconds:
                break
            continue
        if line is None:
            if process.poll() is not None:
                break
            continue
        match = URL_PATTERNS[provider].search(line)
        if not match:
            continue
        url = match.group(0).rstrip(".,)")
        if url not in urls:
            urls.append(url)
            last_candidate_at = time.monotonic()
            print(f"{provider} announced tunnel candidate {len(urls)}: {url}", flush=True)
            if len(urls) >= maximum:
                break
    if not urls:
        raise TimeoutError(f"{provider} did not announce a recognised tunnel URL within {timeout}s")
    print(f"{provider} candidate URLs: {json.dumps(urls)}", flush=True)
    return urls


def _doh_query(endpoint: str, host: str, record_type: str) -> dict:
    params = urlencode({"name": host, "type": record_type})
    request = Request(
        endpoint + "?" + params,
        headers={"accept": "application/dns-json", "user-agent": "MatrixFlow-Ingress-Qualification/1"},
    )
    with urlopen(request, timeout=5) as response:
        payload = json.loads(response.read().decode("utf-8"))
    answer = payload.get("Answer") or []
    return {
        "status": payload.get("Status"),
        "answers": [f'{item.get("type")}:{item.get("data")}' for item in answer],
    }


def dns_diagnostics(host: str) -> dict:
    queries = []
    for provider, endpoint in (
        ("cloudflare", "https://cloudflare-dns.com/dns-query"),
        ("google", "https://dns.google/resolve"),
    ):
        for record_type in ("A", "AAAA", "CNAME"):
            queries.append((provider, record_type, endpoint))
    result: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            pool.submit(_doh_query, endpoint, host, record_type): (provider, record_type)
            for provider, record_type, endpoint in queries
        }
        for future, key in futures.items():
            provider, record_type = key
            try:
                result[f"{provider}_{record_type}"] = future.result(timeout=7)
            except Exception as exc:
                result[f"{provider}_{record_type}"] = {
                    "error": type(exc).__name__ + ": " + str(exc)[:140]
                }
    print("DNS_DIAGNOSTICS " + json.dumps(result, sort_keys=True), flush=True)
    try:
        addresses = sorted({item[4][0] for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})
        print("SYSTEM_RESOLVER " + json.dumps({"host": host, "addresses": addresses}), flush=True)
    except OSError as exc:
        print("SYSTEM_RESOLVER " + json.dumps({
            "host": host, "error": type(exc).__name__ + ": " + str(exc)[:180]
        }), flush=True)
    return result


def probe_once(url: str, timeout: float = 6, provider: str | None = None) -> tuple[bool, str]:
    headers = {
        "user-agent": "MatrixFlow-Operations-Console-Qualification/1",
        "accept": "text/html",
    }
    if provider == "pinggy":
        # Bypass Pinggy's free-tier browser screening page for this synthetic
        # HTTP-client probe, so the test reaches the dashboard origin.
        headers["X-Pinggy-No-Screen"] = "1"
    request = Request(url + "/", headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read(512 * 1024)
            if response.status != 200:
                return False, f"HTTP_{response.status}"
            if PAGE_MARKER not in body:
                sample = " ".join(body[:220].decode("utf-8", errors="replace").split())
                return False, (
                    f"HTTP_200_WRONG_PAGE content_type={response.headers.get('Content-Type', 'unknown')} "
                    f"final_url={response.geturl()} sample={sample[:140]}"
                )
            return True, "HTTP_200_PAGE_MARKER_PASS"
    except HTTPError as exc:
        return False, f"HTTP_{exc.code}"
    except (URLError, OSError, TimeoutError, socket.gaierror) as exc:
        reason = getattr(exc, "reason", exc)
        return False, type(reason).__name__ + ": " + str(reason)[:180]


def _resolver_has_address(diagnostics: dict, resolver: str) -> bool:
    """Require an A or AAAA answer from the named independent DoH resolver."""
    for record_type in ("A", "AAAA"):
        item = diagnostics.get(f"{resolver}_{record_type}", {})
        if item.get("status") != 0:
            continue
        for answer in item.get("answers", []):
            rrtype, _, _value = answer.partition(":")
            if rrtype in ("1", "28"):
                return True
    return False


def verify_public(url: str, provider: str, timeout: int = 120) -> bool:
    host = urlsplit(url).hostname
    if not host:
        raise ValueError("invalid public URL: " + url)
    print(f"Beginning external HTTPS qualification for {provider}: {url}", flush=True)
    deadline = time.monotonic() + timeout
    attempt = 0
    last_error = "public DNS has not returned an address"
    dns_ok = {"cloudflare": False, "google": False}
    while time.monotonic() < deadline:
        attempt += 1
        if attempt == 1 or attempt % 10 == 0:
            diagnostics = dns_diagnostics(host)
            dns_ok["cloudflare"] = _resolver_has_address(diagnostics, "cloudflare")
            dns_ok["google"] = _resolver_has_address(diagnostics, "google")
            print(
                f"DNS_GATE host={host} Cloudflare={int(dns_ok['cloudflare'])} "
                f"Google={int(dns_ok['google'])}",
                flush=True,
            )
        if not all(dns_ok.values()):
            last_error = (
                f"DNS_NOT_READY Cloudflare={int(dns_ok['cloudflare'])} "
                f"Google={int(dns_ok['google'])}"
            )
        else:
            ok, detail = probe_once(
                url,
                timeout=min(8, max(1, deadline - time.monotonic())),
                provider=provider,
            )
            last_error = detail
            if ok:
                print(f"EXTERNAL_HTTPS_PASS provider={provider} url={url}", flush=True)
                return True
        if attempt == 1 or attempt % 10 == 0:
            print(
                f"HTTPS_CHECK provider={provider} attempt={attempt} host={host} result={last_error}",
                flush=True,
            )
        time.sleep(min(2, max(0, deadline - time.monotonic())))
    print(
        f"EXTERNAL_HTTPS_FAIL provider={provider} host={host} "
        f"attempts={attempt} last_error={last_error}",
        flush=True,
    )
    return False


def qualify_cloudflare() -> tuple[subprocess.Popen[str], str] | None:
    first = None
    second = None
    keep_second = False
    try:
        process1, output1 = launch("cloudflare")
        first = process1
        url1 = wait_for_url("cloudflare", process1, output1)
        if not verify_public(url1, "cloudflare"):
            return None
        print("CLOUDFLARE_GENERATION_1_PASS", flush=True)
        stop_process(process1)
        time.sleep(2)

        process2, output2 = launch("cloudflare")
        second = process2
        url2 = wait_for_url("cloudflare", process2, output2)
        if url1 == url2:
            print("CLOUDFLARE_REPLACEMENT_FAIL same hostname reused", flush=True)
            return None
        if not verify_public(url2, "cloudflare"):
            return None
        print(f"CLOUDFLARE_REPLACEMENT_PASS old={url1} new={url2}", flush=True)
        keep_second = True
        return process2, url2
    finally:
        # The first generation is always retired. The replacement is retained
        # only when it is returned to the caller.
        stop_process(first)
        if second is not None and not keep_second:
            stop_process(second)


def qualify_ssh_provider(provider: str) -> tuple[subprocess.Popen[str], str] | None:
    process = None
    keep_process = False
    try:
        process, output = launch(provider)
        urls = wait_for_urls(provider, process, output)
        for url in urls:
            print(f"Testing {provider} HTTPS candidate: {url}", flush=True)
            if verify_public(url, provider):
                print(f"{provider.upper().replace('.', '_')}_HTTPS_PASS url={url}", flush=True)
                keep_process = True
                return process, url
            print(f"{provider.upper().replace('.', '_')}_CANDIDATE_NOT_QUALIFIED url={url}", flush=True)
        return None
    finally:
        if process is not None and not keep_process:
            stop_process(process)
def update_preview_pointer(content: str, message: str) -> None:
    """Update the pointer branch using the current file SHA."""
    sha = subprocess.check_output(
        [
            "gh", "api",
            "repos/pirateal/MatrixFlow/contents/OPS_CONSOLE_PREVIEW.md?ref=matrixflow-ops-console-preview-pointer",
            "--jq", ".sha",
        ],
        text=True,
        timeout=20,
    ).strip()
    encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
    subprocess.run(
        [
            "gh", "api", "--method", "PUT",
            "repos/pirateal/MatrixFlow/contents/OPS_CONSOLE_PREVIEW.md",
            "-f", "message=" + message,
            "-f", "content=" + encoded,
            "-f", "sha=" + sha,
            "-f", "branch=matrixflow-ops-console-preview-pointer",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _run_url() -> str:
    return (
        os.environ.get("GITHUB_SERVER_URL", "https://github.com")
        + "/" + os.environ.get("GITHUB_REPOSITORY", "pirateal/MatrixFlow")
        + "/actions/runs/" + os.environ.get("GITHUB_RUN_ID", "unknown")
    )


def publish_pointer(provider: str, url: str) -> bool:
    content = (
        "# MatrixFlow Operations Console — verified temporary preview\n\n"
        f"- Provider: {provider}\n"
        f"- URL: {url}\n"
        "- Verification: independent public DNS and external HTTPS returned the actual Operations Console page.\n"
        f"- GitHub Actions run: {_run_url()}\n"
        "- Lifetime: only while this hosted runner and tunnel remain alive.\n"
        "- Scope: static read-only dashboard; not routed through the MatrixFlow worker overlay.\n"
    )
    try:
        update_preview_pointer(content, "Publish externally verified Operations Console preview")
        print("PUBLISHED_VERIFIED_PREVIEW_POINTER provider=" + provider, flush=True)
    except Exception as exc:
        print("WARNING: could not update preview pointer: " + str(exc)[:240], flush=True)
        return False

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as summary:
            summary.write(
                "## Verified MatrixFlow Operations Console preview\n\n"
                f"- Provider: **{provider}**\n"
                f"- URL: {url}\n"
                "- External DNS and HTTPS page-content check: **PASS**\n"
                "- This URL is temporary and exists only while this runner and tunnel are alive.\n"
            )
    return True


def withdraw_pointer(reason: str) -> bool:
    content = (
        "# MatrixFlow Operations Console — live preview status\n\n"
        "**NO VERIFIED LIVE URL**\n\n"
        "The previously verified temporary preview is withdrawn because its runner/tunnel is no longer active.\n\n"
        f"- Reason: {reason}\n"
        f"- Last qualification run: {_run_url()}\n"
        "- A new URL will be published only after external DNS and HTTPS page-content checks pass.\n"
    )
    try:
        update_preview_pointer(content, "Withdraw inactive Operations Console preview")
        print("WITHDREW_PREVIEW_POINTER reason=" + reason[:160], flush=True)
        return True
    except Exception as exc:
        print("WARNING: could not withdraw preview pointer: " + str(exc)[:240], flush=True)
        return False


def self_test() -> None:
    assert URL_PATTERNS["cloudflare"].search("url https://abc-def.trycloudflare.com")
    assert URL_PATTERNS["pinggy"].search("https://sqtru-20-118-31-196.free.pinggy.net")
    assert URL_PATTERNS["pinggy"].search("https://xwhjt-20-118-31-196.run.pinggy-free.link")
    assert URL_PATTERNS["localhost.run"].search("https://46825b5628a808.app.lhr.life")
    assert not URL_PATTERNS["localhost.run"].search("https://admin.localhost.run")
    assert "tcp@" not in " ".join(command_for("pinggy"))
    assert "free.pinggy.io" in command_for("pinggy")
    assert "nokey@localhost.run" in command_for("localhost.run")
    assert "-R0:127.0.0.1:8080" in command_for("pinggy")
    assert "80:127.0.0.1:8080" in command_for("localhost.run")

    # A broken provider must be treated as a failed candidate so the next
    # provider can still be attempted.
    sequence = []
    def broken_provider():
        sequence.append("broken")
        raise OSError("simulated SSH startup failure")
    def working_provider():
        sequence.append("working")
        return ("fake-process", "https://working.example")
    assert attempt_provider("broken", broken_provider) is None
    assert attempt_provider("working", working_provider) == (
        "fake-process", "https://working.example"
    )
    assert sequence == ["broken", "working"]
    assert _resolver_has_address({
        "cloudflare_A": {"status": 0, "answers": ["5:alias.example.", "1:192.0.2.1"]},
        "google_A": {"status": 3, "answers": []},
    }, "cloudflare")
    assert not _resolver_has_address({
        "cloudflare_A": {"status": 3, "answers": []},
        "cloudflare_AAAA": {"status": 0, "answers": []},
    }, "cloudflare")
    class FakeProcess:
        def __init__(self, alive=True):
            self.alive = alive
        def poll(self):
            return None if self.alive else 0

    assert next_warm_standby(
        "pinggy",
        PROVIDER_ORDER,
        {"cloudflare": FakeProcess(), "localhost.run": FakeProcess()},
    ) == "localhost.run"
    # After Pinggy fails, localhost.run is preferred; the selector wraps
    # around to Cloudflare if that is the only remaining live tunnel.
    assert next_warm_standby(
        "pinggy",
        PROVIDER_ORDER,
        {"cloudflare": FakeProcess(), "localhost.run": FakeProcess(False)},
    ) == "cloudflare"
    assert next_warm_standby(
        "pinggy",
        PROVIDER_ORDER,
        {"cloudflare": FakeProcess(False), "localhost.run": FakeProcess(False)},
    ) is None
    assert next_warm_standby(
        "cloudflare",
        PROVIDER_ORDER,
        {"pinggy": FakeProcess(), "localhost.run": FakeProcess()},
    ) == "pinggy"

    standby_processes = {
        "cloudflare": FakeProcess(),
        "localhost.run": FakeProcess(),
    }
    standby_urls = {
        "cloudflare": "https://cloudflare.example",
        "localhost.run": "https://localhost.example",
    }
    seen = []
    def verify_standby(url, provider):
        seen.append(provider)
        return provider == "cloudflare"
    assert find_verified_standby(
        "pinggy", PROVIDER_ORDER, standby_processes, standby_urls, verify_standby
    ) == "cloudflare"
    assert seen == ["localhost.run", "cloudflare"]

    seen.clear()
    def verify_all(url, provider):
        seen.append(provider)
        return True
    assert verified_warm_standbys(
        "pinggy", PROVIDER_ORDER, standby_processes, standby_urls, verify_all
    ) == ["localhost.run", "cloudflare"]
    assert seen == ["localhost.run", "cloudflare"]

    seen.clear()
    def reject_all(url, provider):
        seen.append(provider)
        return False
    assert verified_warm_standbys(
        "pinggy", PROVIDER_ORDER, standby_processes, standby_urls, reject_all
    ) == []
    assert seen == ["localhost.run", "cloudflare"]
    print("PUBLIC_INGRESS_QUALIFIER_SELF_TEST_PASS")
def _handle_termination(_signum, _frame) -> None:
    raise KeyboardInterrupt


def next_warm_standby(
    current_provider: str,
    provider_order: tuple[str, ...],
    processes: dict[str, subprocess.Popen[str]],
) -> str | None:
    """Return the next already-qualified provider with a live tunnel process."""
    if current_provider not in provider_order:
        raise ValueError("current provider is not in provider order")
    start = provider_order.index(current_provider)
    for offset in range(1, len(provider_order)):
        candidate = provider_order[(start + offset) % len(provider_order)]
        process = processes.get(candidate)
        if process is not None and process.poll() is None:
            return candidate
    return None


def find_verified_standby(
    current_provider: str,
    provider_order: tuple[str, ...],
    processes: dict[str, subprocess.Popen[str]],
    candidates: dict[str, str],
    verifier,
) -> str | None:
    """Return the next live standby whose public endpoint passes verification."""
    if current_provider not in provider_order:
        raise ValueError("current provider is not in provider order")
    start = provider_order.index(current_provider)
    for offset in range(1, len(provider_order)):
        provider = provider_order[(start + offset) % len(provider_order)]
        process = processes.get(provider)
        url = candidates.get(provider)
        if process is None or process.poll() is not None or not url:
            continue
        if verifier(url, provider):
            return provider
    return None


def verified_warm_standbys(
    current_provider: str,
    provider_order: tuple[str, ...],
    processes: dict[str, subprocess.Popen[str]],
    candidates: dict[str, str],
    verifier,
) -> list[str]:
    """Return every live standby that passes fresh public verification."""
    if current_provider not in provider_order:
        raise ValueError("current provider is not in provider order")
    start = provider_order.index(current_provider)
    verified: list[str] = []
    for offset in range(1, len(provider_order)):
        provider = provider_order[(start + offset) % len(provider_order)]
        process = processes.get(provider)
        url = candidates.get(provider)
        if process is None or process.poll() is not None or not url:
            continue
        if verifier(url, provider):
            verified.append(provider)
    return verified


def attempt_provider(provider: str, runner) -> tuple[subprocess.Popen[str], str] | None:
    """Treat one provider's startup/probe exception as a failed candidate.

    A failed or unavailable provider must never prevent the next configured
    provider from being attempted.
    """
    try:
        result = runner()
    except Exception as exc:
        print(
            f"PROVIDER_QUALIFICATION_EXCEPTION provider={provider} "
            f"error={type(exc).__name__}: {str(exc)[:200]}",
            flush=True,
        )
        return None
    if result is None:
        print(f"PROVIDER_NOT_QUALIFIED provider={provider}", flush=True)
    return result


def main() -> int:
    signal.signal(signal.SIGTERM, _handle_termination)
    if "--self-test" in sys.argv:
        self_test()
        return 0

    processes: dict[str, subprocess.Popen[str]] = {}
    candidates: dict[str, str] = {}
    selected: str | None = None
    pointer_published = False
    withdraw_pointer("A new qualification runner has started; prior URL is not assumed live")
    try:
        # Acquire and qualify every available provider. Successful alternatives
        # remain alive as warm standbys instead of being shut down immediately.
        tests = (
            ("cloudflare", qualify_cloudflare),
            ("pinggy", lambda: qualify_ssh_provider("pinggy")),
            ("localhost.run", lambda: qualify_ssh_provider("localhost.run")),
        )
        for provider, runner in tests:
            result = attempt_provider(provider, runner)
            if result:
                processes[provider] = result[0]
                candidates[provider] = result[1]

        selected = next(
            (name for name in PROVIDER_ORDER if name in candidates),
            None,
        )
        if selected is None:
            raise RuntimeError("No tested provider passed external HTTPS page-content qualification")

        selected_url = candidates[selected]
        print(f"SELECTED_PROVIDER={selected}", flush=True)
        print(f"VERIFIED_PREVIEW_URL={selected_url}", flush=True)
        pointer_published = publish_pointer(selected, selected_url)

        failures = 0
        while True:
            process = processes.get(selected)
            if process is None or process.poll() is not None:
                detail = "selected tunnel process exited"
                failures = 3
            else:
                ok, detail = probe_once(
                    candidates[selected],
                    timeout=8,
                    provider=selected,
                )
                if ok:
                    failures = 0
                    print(f"KEEPALIVE_HTTPS_PASS provider={selected}", flush=True)
                else:
                    failures += 1
                    print(
                        f"KEEPALIVE_HTTPS_FAIL provider={selected} "
                        f"detail={detail} failures={failures}",
                        flush=True,
                    )

            if failures >= 3:
                failed_provider = selected
                failed_process = processes.pop(failed_provider, None)
                stop_process(failed_process)
                print(
                    f"ACTIVE_PROVIDER_FAILED provider={failed_provider}; searching warm standbys",
                    flush=True,
                )

                def verify_standby(url, provider):
                    print(
                        f"VERIFYING_WARM_STANDBY provider={provider} url={url}",
                        flush=True,
                    )
                    return verify_public(url, provider, timeout=60)

                verified_standbys = verified_warm_standbys(
                    failed_provider,
                    PROVIDER_ORDER,
                    processes,
                    candidates,
                    verify_standby,
                )
                promoted = verified_standbys[0] if verified_standbys else None
                # Retire only the standbys which failed re-verification. Keep
                # every healthy one running for the next promotion.
                for provider in list(processes):
                    if provider not in verified_standbys:
                        stop_process(processes.pop(provider, None))
                        candidates.pop(provider, None)

                if promoted is not None:
                    selected = promoted
                    failures = 0
                    print(
                        f"INGRESS_PROVIDER_FAILOVER from={failed_provider} to={selected}",
                        flush=True,
                    )
                    pointer_published = publish_pointer(selected, candidates[selected])
                    continue

                # No qualified warm standby remains. Withdraw the stale link,
                # then reacquire providers. The loop continues instead of
                # leaving a dead URL published.
                withdraw_pointer(
                    f"{failed_provider} failed and no warm standby passed verification"
                )
                pointer_published = False
                for provider, runner in tests:
                    if provider in processes and processes[provider].poll() is None:
                        continue
                    result = attempt_provider(provider, runner)
                    if result:
                        processes[provider] = result[0]
                        candidates[provider] = result[1]
                        if verify_public(result[1], provider, timeout=60):
                            selected = provider
                            pointer_published = publish_pointer(selected, result[1])
                            failures = 0
                            print(
                                f"INGRESS_PROVIDER_REACQUIRED provider={selected}",
                                flush=True,
                            )
                            break
                        stop_process(processes.pop(provider, None))
                        candidates.pop(provider, None)
                if not pointer_published:
                    print("NO_QUALIFIED_INGRESS_AVAILABLE; retrying acquisition", flush=True)
                    time.sleep(15)
                    # Restart selection from the first provider next cycle.
                    selected = PROVIDER_ORDER[-1]
                    continue
            time.sleep(30)

    except KeyboardInterrupt:
        print("Ingress qualification interrupted.", flush=True)
        return 130
    except Exception as exc:
        print("PUBLIC_INGRESS_QUALIFICATION_FAILED: " + str(exc), flush=True)
        return 1
    finally:
        if pointer_published:
            withdraw_pointer("GitHub Actions runner is stopping; temporary tunnel is being shut down")
        for process in list(processes.values()):
            stop_process(process)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
