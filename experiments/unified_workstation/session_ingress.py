#!/usr/bin/env python3
"""Launch and qualify three authenticated Pinggy HTTP ingress endpoints."""
"""Launch authenticated public HTTP endpoints with free-provider fallback."""
import argparse
import base64
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

URL_RE = re.compile(r"https://(?:[A-Za-z0-9.-]+\.(?:free\.pinggy\.net|run\.pinggy-free\.link)|[A-Za-z0-9-]+\.app\.lhr\.life)")
RESOLVERS = {
    "cloudflare": "https://cloudflare-dns.com/dns-query",
    "google": "https://dns.google/resolve",
}
SERVICES = {
    "dashboard": {"port": 8080, "marker": b"MatrixFlow Unified Workstation"},
    "desktop": {"port": 8081, "marker": None},
    "code": {"port": 8082, "marker": None},
}


def read_stream(pipe, output, name):
    try:
        for raw in iter(pipe.readline, ""):
            line = raw.rstrip("\r\n")
            print("[" + name + "] " + line, flush=True)
            for match in URL_RE.findall(line):
                output.put(match.rstrip(".,)"))
    finally:
        output.put(None)


def launch_tunnel(name, port, provider):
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
    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    urls = queue.Queue()
    threading.Thread(target=read_stream, args=(proc.stdout, urls, name + "/" + provider),
                     daemon=True, name="ingress-" + name).start()
    return proc, urls


def stop_process(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def collect_urls(proc, output, timeout=120):
    deadline = time.monotonic() + timeout
    urls = []
    last_seen = None
    while time.monotonic() < deadline:
        if proc.poll() is not None and output.empty():
            break
        wait = 0.5
        if urls and last_seen is not None:
            wait = min(wait, max(0.05, 3.0 - (time.monotonic() - last_seen)))
        try:
            value = output.get(timeout=wait)
        except queue.Empty:
            if urls and last_seen is not None and time.monotonic() - last_seen >= 3:
                break
            continue
        if value is None:
            continue
        if value not in urls:
            urls.append(value)
            last_seen = time.monotonic()
    if not urls:
        raise RuntimeError("Pinggy did not announce an HTTP URL.")
    return urls


def doh_has_address(host, endpoint):
    for record in ("A", "AAAA"):
        url = endpoint + "?" + urlencode({"name": host, "type": record})
        request = Request(url, headers={"accept": "application/dns-json",
                                        "user-agent": "MatrixFlow-Workstation-Session/1"})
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


def public_probe(url, name, password):
    headers = {
        "User-Agent": "MatrixFlow-Unified-Workstation/1.0",
        "X-Pinggy-No-Screen": "1",
        "Authorization": "Basic " + base64.b64encode(
            ("operator:" + password).encode("utf-8")
        ).decode("ascii"),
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


def qualify(urls, name, password, timeout=120):
    last = "DNS or HTTPS not ready"
    for url in urls:
        host = urlsplit(url).hostname
        if not host:
            continue
        deadline = time.monotonic() + timeout
        attempt = 0
        while time.monotonic() < deadline:
            attempt += 1
            dns = {provider: doh_has_address(host, endpoint)
                   for provider, endpoint in RESOLVERS.items()}
            if all(dns.values()):
                ok, detail = public_probe(url, name, password)
                if ok:
                    print("SESSION_ENDPOINT_PASS service=" + name + " url=" + url,
                          flush=True)
                    return url
                last = detail
            else:
                last = "DNS_GATE cloudflare=" + str(int(dns["cloudflare"])) +                        " google=" + str(int(dns["google"]))
            if attempt in (1, 10, 20, 30):
                print("SESSION_ENDPOINT_CHECK service=" + name +
                      " attempt=" + str(attempt) + " result=" + last, flush=True)
            time.sleep(2)
    raise RuntimeError(name + " public HTTPS qualification failed: " + last)


def encrypted_password(password, public_key):
    result = subprocess.run([
        "openssl", "pkeyutl", "-encrypt", "-pubin", "-inkey", public_key,
        "-pkeyopt", "rsa_padding_mode:oaep", "-pkeyopt", "rsa_oaep_md:sha256"
    ], input=password.encode("utf-8"), capture_output=True, check=True)
    return base64.b64encode(result.stdout).decode("ascii")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--password", default=os.environ.get("SESSION_PASSWORD"))
    parser.add_argument("--public-key", required=True)
    parser.add_argument("--duration", type=int, default=2400)
    args = parser.parse_args()
    if not args.password or len(args.password) < 32:
        parser.error("A 32-character session password is required.")
    if not 60 <= args.duration <= 2700:
        parser.error("duration must be between 60 and 2700 seconds.")

    processes = {}
    try:
        # Qualify each endpoint with Pinggy first, then localhost.run fallback.
        urls = {}
        providers = {}
        for name, meta in SERVICES.items():
            last_error = None
            for provider in ("pinggy", "localhost.run"):
                process, output = launch_tunnel(name, meta["port"], provider)
                processes[name] = process
                try:
                    candidates = collect_urls(process, output)
                    print("SESSION_CANDIDATES service=" + name + " provider=" + provider +
                          " count=" + str(len(candidates)), flush=True)
                    urls[name] = qualify(candidates, name, args.password)
                    providers[name] = provider
                    break
                except Exception as exc:
                    last_error = exc
                    stop_process(process)
                    print("SESSION_PROVIDER_FALLBACK service=" + name +
                          " provider=" + provider + " error=" + str(exc)[:220], flush=True)
            else:
                raise RuntimeError("No public HTTPS ingress for " + name + ": " + str(last_error))

        # Replace local-only links with the independently qualified remote endpoints.
        from pathlib import Path
        index_path = Path(__file__).with_name("index.html")
        page = index_path.read_text(encoding="utf-8")
        page = page.replace("http://127.0.0.1:3001", urls["desktop"])
        page = page.replace("http://127.0.0.1:8443", urls["code"])
        index_path.write_text(page, encoding="utf-8")
        ciphertext = encrypted_password(args.password, args.public_key)
        print("ACCESS_PASSWORD_CIPHERTEXT=" + ciphertext, flush=True)
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a", encoding="utf-8") as handle:
                handle.write("# MatrixFlow Unified Workstation — live runner\n\n")
                handle.write("| Service | Authenticated HTTPS URL |\n|---|---|\n")
                for name, url in urls.items():
                    handle.write("| " + name.capitalize() + " | " + url + " |\n")
                handle.write("\n**Login:** operator. The shared session password is supplied separately in the private handoff.\n")
                handle.write("All three endpoints passed Cloudflare DoH + Google DoH and HTTPS checks.\n")
                handle.write("The dashboard, desktop and editor are protected by HTTP Basic Authentication; the desktop and editor also retain their application login.\n")
                handle.write("This free runner session is temporary. Pinggy may impose a 60-minute session limit; the runner keepalive is bounded.\n")
        print("SESSION_URL dashboard=" + urls["dashboard"], flush=True)
        print("SESSION_URL desktop=" + urls["desktop"], flush=True)
        print("SESSION_URL code=" + urls["code"], flush=True)
        print("SESSION_LOGIN username=operator", flush=True)

        until = time.monotonic() + args.duration
        count = 0
        while time.monotonic() < until:
            time.sleep(min(60, max(1, until - time.monotonic())))
            count += 1
            for name, process in processes.items():
                if process.poll() is not None:
                    raise RuntimeError("Ingress process exited for " + name)
                ok, detail = public_probe(urls[name], name, args.password)
                if not ok:
                    raise RuntimeError("Public keepalive failed for " + name + ": " + detail)
            if count % 5 == 0:
                print("SESSION_KEEPALIVE_PASS checks=" + str(count * 3),
                      "services=dashboard,desktop,code", flush=True)
        print("SESSION_DURATION_COMPLETE", flush=True)
    finally:
        for process in processes.values():
            stop_process(process)


if __name__ == "__main__":
    main()
