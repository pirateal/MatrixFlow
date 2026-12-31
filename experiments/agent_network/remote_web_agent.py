#!/usr/bin/env python3
"""Persistent issue-polled MatrixFlow web agent demo.
The model proposes a complete index.html; this process writes only that file.
"""
import json, os, re, time, urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("MATRIXFLOW_WEB_ROOT", "remote-web-project")).resolve()
INDEX = ROOT / "index.html"
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.environ.get("MATRIXFLOW_MODEL", "qwen2.5-coder:3b")
TOKEN = os.environ["GITHUB_TOKEN"]
REPO = os.environ.get("GITHUB_REPOSITORY", "pirateal/MatrixFlow")
ISSUE = int(os.environ.get("MATRIXFLOW_CONTROL_ISSUE", "575"))
PREVIEW_URL = os.environ.get("MATRIXFLOW_PREVIEW_URL", "")
POLL_SECONDS = int(os.environ.get("MATRIXFLOW_POLL_SECONDS", "12"))
API = f"https://api.github.com/repos/{REPO}/issues/{ISSUE}/comments"
HEADERS = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json",
           "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "MatrixFlow-Remote-Web-Agent-Demo"}
SYSTEM = """You are the web-development language model inside a MatrixFlow remote agent.
Return ONLY a complete, self-contained HTML document for index.html. Use inline CSS
and JavaScript. Preserve existing identity and features when modifying. Make a
polished, responsive, accessible interface. Do not use external dependencies,
remote scripts, iframes, forms that submit data, or network calls. Never include secrets.
This is a public read-only demo."""

def request(url, method="GET", payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers=HEADERS, method=method)
    with urllib.request.urlopen(req, timeout=45) as response:
        raw = response.read()
        return json.loads(raw) if raw else {}

def post_comment(body):
    request(API, "POST", {"body": body[:60000]})

def ask_model(prompt, current=None):
    user = prompt
    if current:
        user += "\n\nCURRENT index.html (modify this existing page and preserve everything not asked to change):\n" + current
    payload = {"model": MODEL, "stream": False,
               "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
               "options": {"temperature": 0.25, "num_ctx": 8192}}
    req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=900) as response:
        result = json.loads(response.read())
    html = result.get("message", {}).get("content", "").strip()
    html = re.sub(r"^\s*```(?:html)?\s*", "", html, flags=re.I)
    html = re.sub(r"\s*```\s*$", "", html)
    if "<html" not in html.lower() or "</html>" not in html.lower():
        raise ValueError("Model did not return a complete HTML document")
    if len(html.encode()) > 1500000:
        raise ValueError("Generated page exceeds the 1.5 MB safety limit")
    return html

def generate(prompt):
    current = INDEX.read_text(encoding="utf-8") if INDEX.exists() else None
    html = ask_model(prompt, current)
    ROOT.mkdir(parents=True, exist_ok=True)
    temp = INDEX.with_suffix(".html.tmp")
    temp.write_text(html, encoding="utf-8")
    temp.replace(INDEX)
    return len(html.encode())

def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    initial = os.environ.get("MATRIXFLOW_INITIAL_TASK",
        "Build a polished MatrixFlow demonstration dashboard with a dark technical theme, "
        "MatrixFlow title, navigation, CPU and worker status cards, a simple animated CPU "
        "utilisation chart, and a label that this is an experimental demo. Use self-contained HTML.")
    size = generate(initial)
    post_comment("## Website is live\n\nPreview: " + PREVIEW_URL +
        "\n\nThe local model **" + MODEL + "** created the initial website (" + str(size) +
        " bytes). The same runner and agent are now polling this issue for further changes.\n\n"
        "To request an update, add a comment beginning with TASK: .")
    comments = request(API + "?per_page=100")
    last_id = max((int(c["id"]) for c in comments), default=0)
    print(f"AGENT_READY issue={ISSUE} preview={PREVIEW_URL} last_comment={last_id}", flush=True)
    while True:
        try:
            comments = request(API + "?per_page=100")
            for comment in sorted(comments, key=lambda c: int(c["id"])):
                cid = int(comment["id"])
                if cid <= last_id:
                    continue
                last_id = cid
                body = comment.get("body", "").strip()
                if not body.upper().startswith("TASK:"):
                    continue
                author = comment.get("user", {}).get("login", "unknown")
                task = body[5:].strip()
                if not task:
                    post_comment("Task comment " + str(cid) + " was empty.")
                    continue
                try:
                    size = generate(task)
                    post_comment("## Website updated\n\nTask comment: " + str(cid) +
                        " (requested by @" + author + ")\n\nUpdated the existing index.html using **" +
                        MODEL + "**. New file size: " + str(size) + " bytes.\n\n" +
                        "[Open the live preview](" + PREVIEW_URL + ")")
                    print(f"TASK_DONE comment={cid} bytes={size}", flush=True)
                except Exception as exc:
                    post_comment("## Task failed\n\nComment " + str(cid) + ": " +
                                 type(exc).__name__ + ": " + str(exc)[:1200])
                    print(f"TASK_FAILED comment={cid} error={exc}", flush=True)
        except Exception as exc:
            print(f"POLL_ERROR {type(exc).__name__}: {exc}", flush=True)
        time.sleep(POLL_SECONDS)

if __name__ == "__main__":
    main()
