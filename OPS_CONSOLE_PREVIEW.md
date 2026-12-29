# MatrixFlow Operations Console — live preview status

**NO VERIFIED LIVE URL**

The previously verified Pinggy preview has been withdrawn because GitHub Actions cancelled its runner and the temporary tunnel stopped. Do not reuse its hostname.

Latest static-site qualification:
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52559052851
- Branch: `matrixflow-ops-ingress-reliability-v1`
- Local dashboard and MatrixFlow ingress preflight: **PASS**.
- Cloudflare Quick Tunnel: **FAIL** — registered with the edge, but the generated hostname returned NXDOMAIN from Cloudflare and Google DoH.
- Pinggy HTTP: **PASS** — DNS through both public DoH resolvers; external HTTPS returned HTTP 200 and the Operations Console page marker. Multiple keepalive HTTPS checks passed before runner cancellation.
- localhost.run: **PASS** — actual `*.app.lhr.life` address parsed, DNS through both public DoH resolvers, and external HTTPS returned the Operations Console page marker.
- Selected provider: Pinggy, by configured preference order.
- Final status: **CANCELLED AFTER PASS** — the runner/tunnels stopped, so no address from this run remains live.

The Pinggy free tunnel announced a 60-minute expiry; in this run it ended earlier when the runner was cancelled. A new URL will be published only after a new runner passes DNS and page-content checks and remains active.
