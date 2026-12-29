# MatrixFlow Operations Console — live preview status

**NO VERIFIED LIVE URL**

No public dashboard URL is currently published. Do not reuse earlier temporary Cloudflare, Pinggy or localhost.run hostnames after their GitHub Actions tunnel has stopped.

Current static dashboard qualification:
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52559052851
- Branch: `matrixflow-ops-ingress-reliability-v1`
- Change under test: multi-alias Pinggy probing, Pinggy screening bypass, correct localhost.run allocated-host parsing, and independent Cloudflare/Google DNS gates.
- A URL will be published only when public DNS resolves through both independent DoH resolvers and external HTTPS returns HTTP 200 with the real Operations Console page marker.

Confirmed results:
- Cloudflare Quick Tunnel has registered with its edge in multiple runs, but its generated hostnames returned NXDOMAIN at Cloudflare and Google DoH.
- Pinggy HTTP mode has passed MatrixFlow public WSS plus the controller's pinned inner-TLS handshake (run #52555257973). This does not prove the static dashboard website path.
- The previous static-site run #52555072180 did not verify a dashboard URL: the Pinggy probe did not try all aliases, and localhost.run's documentation URL was mistaken for the allocated endpoint. The new test corrects both issues.

No hostname from a completed runner is safe to reuse.
