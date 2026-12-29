# MatrixFlow Operations Console — live preview status

**NO VERIFIED LIVE URL**

No public dashboard URL is currently published. Do not reuse any earlier Quick Tunnel or Pinggy hostname after its GitHub Actions tunnel process has stopped.

Current static dashboard qualification:
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52555072180
- Branch: `matrixflow-ops-ingress-reliability-v1`
- Preflight: **PASS**.
- Public ingress: **IN PROGRESS**.
- Providers: Cloudflare Quick Tunnel, Pinggy HTTP aliases, then localhost.run.

Confirmed Cloudflare result:
- Run #52553744039 allocated a Quick Tunnel and registered with the Cloudflare edge.
- Cloudflare's own network checks passed, but Cloudflare DoH and Google DoH returned NXDOMAIN (status 3) for A, AAAA and CNAME; the runner resolver also failed. The external page was unreachable.

Confirmed MatrixFlow transport result:
- Run #52555257973 passed Pinggy HTTP-mode public WSS and the MatrixFlow inner pinned-TLS handshake. The deliberately incorrect pin was rejected.
- That run tested the controller ingress endpoint, not the Operations Console website. Its temporary tunnel has stopped and its URL must not be reused.

A website URL will be published here only after an external HTTPS request returns HTTP 200 with the actual MatrixFlow Operations Console page marker, and the selected tunnel remains alive.
