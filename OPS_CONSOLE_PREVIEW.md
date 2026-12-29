# MatrixFlow Operations Console — live preview status

**NO VERIFIED LIVE URL**

The previous temporary Cloudflare Quick Tunnel preview has been withdrawn because its GitHub-hosted runner stopped and its hostname no longer resolves.

A replacement link is not published until a test from the public internet verifies that HTTPS returns HTTP 200 and the actual MatrixFlow Operations Console page marker.

Current multi-provider qualification:
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52553744039
- Branch: `matrixflow-ops-ingress-reliability-v1`
- Providers tested in order: Cloudflare Quick Tunnel (including replacement generation if generation 1 passes), Pinggy HTTP mode, then localhost.run.
- The preflight passed; public ingress testing is still in progress.

Confirmed prior Cloudflare failure:
- Run #52552177053 allocated a Quick Tunnel hostname and logged `Registered tunnel connection`, but neither Cloudflare nor Google DNS-over-HTTPS returned an A/AAAA answer in 30 checks. External HTTPS failed with `Could not resolve host`.

Confirmed Pinggy capability:
- Run #52541205539 passed authenticated MatrixFlow worker WebSocket and pinned-TLS checks through Pinggy TCP mode. This is not a public website test.

Do not use the old temporary hostname or infer that an announced tunnel URL is ready.