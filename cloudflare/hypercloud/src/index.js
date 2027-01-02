const REPO = "pirateal/MatrixFlow";
const WORKFLOW = "matrixflow-hypercloud-ai-task.yml";
const TASKS = new Set(["matrixflow.health_check", "matrixflow.fp4_truth_table", "matrixflow.cpu_benchmark"]);
const ARCHES = new Set(["x86_64", "aarch64"]);
const json = (value, status = 200) => new Response(JSON.stringify(value), {
  status, headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", "x-content-type-options": "nosniff" }
});
const b64url = (bytes) => btoa(String.fromCharCode(...new Uint8Array(bytes))).replace(/=/g, "").replace(/\+/g, "-").replace(/\//g, "_");
const enc = (s) => new TextEncoder().encode(s);
async function readJson(request, maxBytes) {
  const declared = Number(request.headers.get("content-length") || 0);
  if (declared > maxBytes) throw new Error("body_too_large");
  const text = await request.text();
  if (enc(text).length > maxBytes) throw new Error("body_too_large");
  return JSON.parse(text);
}
async function sha256(s) {
  const digest = await crypto.subtle.digest("SHA-256", enc(s));
  return [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2, "0")).join("");
}
async function auth(request, db, scope) {
  const header = request.headers.get("authorization") || "";
  if (!header.startsWith("Bearer ") || header.length > 512) return null;
  const tokenHash = await sha256(header.slice(7));
  const row = await db.prepare("SELECT identity, scopes_json FROM identities WHERE token_sha256=? AND enabled=1 AND (expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP)").bind(tokenHash).first();
  if (!row) return null;
  const scopes = JSON.parse(row.scopes_json);
  if (!scopes.includes(scope)) return { forbidden: true, identity: row.identity };
  return { identity: row.identity, scopes };
}
function validPayload(type, payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return false;
  if (type === "matrixflow.health_check" || type === "matrixflow.fp4_truth_table") return Object.keys(payload).length === 0;
  if (type !== "matrixflow.cpu_benchmark") return false;
  if (Object.keys(payload).some(k => !["benchmark", "iterations", "size"].includes(k))) return false;
  if (!["fp4_truth_table", "matrix_multiply"].includes(payload.benchmark)) return false;
  const iterations = payload.iterations ?? 1, size = payload.size ?? 32;
  return Number.isInteger(iterations) && iterations >= 1 && iterations <= 10000 &&
    Number.isInteger(size) && size >= 1 && size <= 32 &&
    (payload.benchmark !== "matrix_multiply" || iterations <= 3);
}
function derLength(length) {
  if (length < 128) return Uint8Array.of(length);
  const bytes = [];
  while (length) { bytes.unshift(length & 255); length >>>= 8; }
  return Uint8Array.of(0x80 | bytes.length, ...bytes);
}
function der(tag, body) {
  return Uint8Array.of(tag, ...derLength(body.length), ...body);
}
function pemBytes(pem) {
  const match = pem.match(/-----BEGIN ([A-Z ]+)-----([\s\S]+?)-----END \1-----/);
  if (!match) throw new Error("github_app_private_key_pem_invalid");
  const body = match[2].replace(/\s/g, "");
  const key = Uint8Array.from(atob(body), c => c.charCodeAt(0));
  if (match[1] === "PRIVATE KEY") return key;
  if (match[1] !== "RSA PRIVATE KEY") throw new Error("github_app_private_key_type_unsupported");
  // GitHub App downloads commonly use PKCS#1; WebCrypto imports PKCS#8.
  const algorithm = Uint8Array.of(0x30, 0x0d, 0x06, 0x09, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01, 0x05, 0x00);
  const privateKey = der(0x04, key);
  return der(0x30, Uint8Array.of(0x02, 0x01, 0x00, ...algorithm, ...privateKey));
}
async function githubInstallationToken(env) {
  const now = Math.floor(Date.now() / 1000);
  const header = b64url(enc(JSON.stringify({ alg: "RS256", typ: "JWT" })));
  const claims = b64url(enc(JSON.stringify({ iat: now - 30, exp: now + 8 * 60, iss: env.GITHUB_APP_ID })));
  const unsigned = header + "." + claims;
  const key = await crypto.subtle.importKey("pkcs8", pemBytes(env.GITHUB_APP_PRIVATE_KEY),
    { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" }, false, ["sign"]);
  const signature = await crypto.subtle.sign("RSASSA-PKCS1-v1_5", key, enc(unsigned));
  const jwt = unsigned + "." + b64url(signature);
  const response = await fetch("https://api.github.com/app/installations/" + env.GITHUB_INSTALLATION_ID + "/access_tokens", {
    method: "POST", headers: { authorization: "Bearer " + jwt, accept: "application/vnd.github+json",
      "x-github-api-version": "2022-11-28", "user-agent": "MatrixFlow-HyperCloud" }
  });
  if (!response.ok) throw new Error("github_app_token_failed_" + response.status);
  return (await response.json()).token;
}
async function dispatchTask(env, task) {
  const token = await githubInstallationToken(env);
  const response = await fetch("https://api.github.com/repos/" + REPO + "/actions/workflows/" + WORKFLOW + "/dispatches", {
    method: "POST", headers: { authorization: "Bearer " + token, accept: "application/vnd.github+json",
      "x-github-api-version": "2022-11-28", "content-type": "application/json", "user-agent": "MatrixFlow-HyperCloud" },
    body: JSON.stringify({ ref: "main", inputs: {
      task_id: task.task_id, task_type: task.task_type, architecture: task.architecture,
      task_payload: JSON.stringify(task.payload)
    }})
  });
  if (!response.ok) throw new Error("github_dispatch_failed_" + response.status);
}
export default {
  async scheduled(controller, env, ctx) {
    // GitHub-hosted runners are ephemeral. Mark tasks with no callback after
    // the eight-minute runner deadline plus queue/dispatch margin as failed,
    // so they do not occupy an AI identity's concurrency quota forever.
    const result = await env.DB.prepare(
      "UPDATE tasks SET state='failed', result_json=?, updated_at=CURRENT_TIMESTAMP " +
      "WHERE state IN ('queued','running') AND created_at < datetime('now','-15 minutes')"
    ).bind(JSON.stringify({ error: "task_timeout", message: "No runner result arrived before the task deadline." })).run();
    return result.meta.changes;
  },
  async fetch(request, env) {
    const url = new URL(request.url), path = url.pathname, method = request.method;
    if (method === "GET" && path === "/healthz") return json({ service: "matrixflow-hypercloud", status: "ok" });
    if (method === "POST" && path === "/internal/result") {
      if (!env.CALLBACK_SECRET || request.headers.get("authorization") !== "Bearer " + env.CALLBACK_SECRET)
        return json({ error: "unauthorized" }, 401);
      let body;
      try { body = await readJson(request, 65536); } catch (error) { return json({ error: error.message === "body_too_large" ? "request_too_large" : "invalid_json" }, error.message === "body_too_large" ? 413 : 400); }
      if (!body || typeof body.task_id !== "string" || !/^[a-f0-9-]{36}$/.test(body.task_id) ||
          !["succeeded", "failed"].includes(body.state) || !body.result || typeof body.result !== "object")
        return json({ error: "invalid_result" }, 400);
      const resultText = JSON.stringify(body.result);
      if (resultText.length > 32768) return json({ error: "result_too_large" }, 413);
      const update = await env.DB.prepare("UPDATE tasks SET state=?, result_json=?, updated_at=CURRENT_TIMESTAMP WHERE task_id=? AND state='running'")
        .bind(body.state, resultText, body.task_id).run();
      if (!update.meta.changes) return json({ error: "task_not_running" }, 409);
      return json({ ok: true });
    }
    if (method === "POST" && path === "/v1/tasks") {
      const principal = await auth(request, env.DB, "tasks:submit");
      if (!principal) return json({ error: "unauthorized" }, 401);
      if (principal.forbidden) return json({ error: "insufficient_scope" }, 403);
      let body;
      try { body = await readJson(request, 8192); } catch (error) {
        return json({ error: error.message === "body_too_large" ? "request_too_large" : "invalid_json" },
          error.message === "body_too_large" ? 413 : 400);
      }
      if (!body || Object.keys(body).sort().join(",") !== "architecture,payload,task_type" ||
          !TASKS.has(body.task_type) || !ARCHES.has(body.architecture) || !validPayload(body.task_type, body.payload))
        return json({ error: "task_request_not_allowed" }, 400);
      const task = { task_id: crypto.randomUUID(), identity: principal.identity,
        task_type: body.task_type, architecture: body.architecture, payload: body.payload };
      // Enforce the per-identity limit in the INSERT itself to avoid a
      // check-then-insert race when concurrent API requests arrive.
      const inserted = await env.DB.prepare(
        "INSERT INTO tasks(task_id,identity,task_type,architecture,payload_json,state) " +
        "SELECT ?,?,?,?,?, 'queued' WHERE (SELECT COUNT(*) FROM tasks WHERE identity=? AND state IN ('queued','running')) < 3"
      ).bind(task.task_id, task.identity, task.task_type, task.architecture,
        JSON.stringify(task.payload), task.identity).run();
      if (!inserted.meta.changes) return json({ error: "identity_concurrency_limit" }, 429);
      await env.DB.prepare("UPDATE tasks SET state='running', updated_at=CURRENT_TIMESTAMP WHERE task_id=?").bind(task.task_id).run();
      try {
        await dispatchTask(env, task);
      } catch (error) {
        await env.DB.prepare("UPDATE tasks SET state='failed', result_json=?, updated_at=CURRENT_TIMESTAMP WHERE task_id=?")
          .bind(JSON.stringify({ error: String(error).slice(0, 180) }), task.task_id).run();
        return json({ error: "runner_dispatch_failed", task_id: task.task_id }, 502);
      }
      return json({ task_id: task.task_id, state: "running", architecture: task.architecture }, 202);
    }
    if (method === "GET" && path === "/v1/status") {
      const principal = await auth(request, env.DB, "status:read");
      if (!principal) return json({ error: "unauthorized" }, 401);
      if (principal.forbidden) return json({ error: "insufficient_scope" }, 403);
      return json({ service: "MatrixFlow HyperCloud", status: "online", identity: principal.identity,
        runner_model: "ephemeral-github-actions", supported_architectures: [...ARCHES],
        task_types: [...TASKS], max_concurrent_tasks: 3 });
    }
    const match = path.match(/^\/v1\/tasks\/([a-f0-9-]{36})$/);
    if (method === "GET" && match) {
      const principal = await auth(request, env.DB, "tasks:read");
      if (!principal) return json({ error: "unauthorized" }, 401);
      if (principal.forbidden) return json({ error: "insufficient_scope" }, 403);
      const row = await env.DB.prepare("SELECT task_id,task_type,architecture,state,result_json,created_at,updated_at FROM tasks WHERE task_id=? AND identity=?")
        .bind(match[1], principal.identity).first();
      if (!row) return json({ error: "task_not_found" }, 404);
      return json({ ...row, result: row.result_json ? JSON.parse(row.result_json) : null, result_json: undefined });
    }
    if (method === "POST" && path === "/v1/admin/identities") {
      if (!env.PROVISIONING_SECRET || request.headers.get("authorization") !== "Bearer " + env.PROVISIONING_SECRET)
        return json({ error: "unauthorized" }, 401);
      let body;
      try { body = await readJson(request, 8192); } catch (error) {
        return json({ error: error.message === "body_too_large" ? "request_too_large" : "invalid_json" },
          error.message === "body_too_large" ? 413 : 400);
      }
      if (!body || typeof body.identity !== "string" || !/^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$/.test(body.identity))
        return json({ error: "invalid_identity" }, 400);
      const allowed = ["status:read", "tasks:submit", "tasks:read"];
      const scopes = Array.isArray(body.scopes) ? [...new Set(body.scopes)] : allowed;
      const expiryHours = body.expiry_hours ?? 168;
      if (!scopes.length || scopes.some(s => !allowed.includes(s)) ||
          !Number.isInteger(expiryHours) || expiryHours < 1 || expiryHours > 720)
        return json({ error: "invalid_scopes_or_expiry" }, 400);
      const token = "mfai_" + b64url(crypto.getRandomValues(new Uint8Array(36)));
      try {
        await env.DB.prepare("INSERT INTO identities(identity,token_sha256,scopes_json,enabled,expires_at) VALUES(?,?,?,1,datetime('now', ?))")
          .bind(body.identity, await sha256(token), JSON.stringify(scopes), "+" + expiryHours + " hours").run();
      } catch { return json({ error: "identity_exists_or_database_error" }, 409); }
      return json({ identity: body.identity, scopes, expires_in_hours: expiryHours, token,
        warning: "Copy this token now; it cannot be recovered." }, 201);
    }
    if (method === "DELETE" && path.startsWith("/v1/admin/identities/")) {
      if (!env.PROVISIONING_SECRET || request.headers.get("authorization") !== "Bearer " + env.PROVISIONING_SECRET)
        return json({ error: "unauthorized" }, 401);
      const identity = decodeURIComponent(path.slice("/v1/admin/identities/".length));
      const result = await env.DB.prepare("UPDATE identities SET enabled=0 WHERE identity=?").bind(identity).run();
      return json({ revoked: result.meta.changes > 0 });
    }
    return json({ error: "not_found" }, 404);
  }
};
