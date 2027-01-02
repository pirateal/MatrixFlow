import test from "node:test";
import assert from "node:assert/strict";
import worker from "../src/index.js";

const db = {
  prepare() {
    return {
      bind() {
        return {
          async first() { return null; },
          async run() { return { meta: { changes: 0 } }; }
        };
      }
    };
  }
};

test("public health endpoint reports service status", async () => {
  const response = await worker.fetch(new Request("https://hypercloud.test/healthz"), { DB: db });
  assert.equal(response.status, 200);
  assert.equal((await response.json()).status, "ok");
});

test("protected status endpoint rejects missing/unknown AI credentials", async () => {
  const response = await worker.fetch(new Request("https://hypercloud.test/v1/status"), { DB: db });
  assert.equal(response.status, 401);
});

test("admin endpoint rejects oversized request bodies before parsing", async () => {
  const response = await worker.fetch(new Request("https://hypercloud.test/v1/admin/identities", {
    method: "POST",
    headers: { authorization: "Bearer test-provisioning-secret", "content-length": "8193" },
    body: "{}"
  }), { DB: db, PROVISIONING_SECRET: "test-provisioning-secret" });
  assert.equal(response.status, 413);
  assert.equal((await response.json()).error, "request_too_large");
});

test("internal callback rejects oversized request bodies", async () => {
  const response = await worker.fetch(new Request("https://hypercloud.test/internal/result", {
    method: "POST",
    headers: { authorization: "Bearer test-callback-secret", "content-length": "65537" },
    body: "{}"
  }), { DB: db, CALLBACK_SECRET: "test-callback-secret" });
  assert.equal(response.status, 413);
  assert.equal((await response.json()).error, "request_too_large");
});

test("unknown routes return JSON 404", async () => {
  const response = await worker.fetch(new Request("https://hypercloud.test/not-a-route"), { DB: db });
  assert.equal(response.status, 404);
  assert.equal((await response.json()).error, "not_found");
});
