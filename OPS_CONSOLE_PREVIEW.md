# MatrixFlow Operations Console — live preview status

**NO VERIFIED LIVE URL**

The previous Pinggy preview passed its public HTTPS qualification but its GitHub Actions runner was cancelled, stopping the temporary tunnel. Do not reuse its hostname.

Current qualification:
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52560471921
- Branch: `matrixflow-ops-ingress-reliability-v1`
- Tests include Cloudflare Quick Tunnel, Pinggy HTTP aliases and localhost.run.
- The provider harness now catches one provider's startup/probe exception and continues to the next provider.
- SSH forwarding uses explicit `127.0.0.1` targets, matching the local dashboard server bind.
- The last completed static-site run #52559052851 proved that Pinggy and localhost.run can both serve the actual dashboard over HTTPS, but its tunnel was withdrawn after the runner was cancelled.

A new URL will be published only after both public DNS-over-HTTPS resolvers return an A/AAAA answer and external HTTPS returns HTTP 200 with the real Operations Console page marker, then the runner keeps the tunnel alive.
