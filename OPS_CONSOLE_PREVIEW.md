# MatrixFlow Operations Console — verified temporary preview

**Provider: Pinggy HTTP**

- URL: https://uvnrh-52-250-49-184.free.pinggy.net
- Qualification: [GitHub Actions run #52559052851](https://github.com/pirateal/MatrixFlow/actions/runs/52559052851)
- Verification: public HTTPS returned HTTP 200 and the actual MatrixFlow Operations Console page marker.
- DNS: Cloudflare DNS-over-HTTPS and Google Public DNS-over-HTTPS both returned usable A/AAAA answers before publication.
- Scope: static read-only dashboard. Browser traffic is forwarded by Pinggy HTTP ingress; it is not routed through the MatrixFlow worker overlay.
- Keepalive: the GitHub Actions runner remains active and periodically checks the public page.

**Lifetime warning:** the Pinggy free-tunnel session announced a 60-minute expiry. The URL is temporary and may stop working at that limit even while the GitHub Actions runner remains active. The keepalive detects loss; it does not renew the free session or create a permanent hostname. Do not rely on this address as a durable service identity.

No desktop, terminal, worker control API or private telemetry is exposed through this preview.
