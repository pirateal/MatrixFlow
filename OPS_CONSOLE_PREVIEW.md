# MatrixFlow live preview status

<status>NO VERIFIED LIVE URL</status>

The previous temporary Cloudflare Quick Tunnel preview is withdrawn because its GitHub-hosted runner stopped and its hostname no longer resolves.

A replacement URL will be published here only after the live-preview workflow verifies:
- DNS through Cloudflare DNS-over-HTTPS;
- DNS independently through Google Public DNS-over-HTTPS;
- an external HTTPS request returning the MatrixFlow Operations Console page.

Current qualification run: https://github.com/pirateal/MatrixFlow/actions/runs/52552177053

The previous qualification (#52551707543) received a Quick Tunnel hostname but external DNS did not resolve it through either Cloudflare or Google DNS during the test window. A replacement URL is not published until a registration-gated run passes external DNS and HTTPS checks.

Do not use or reuse the previous hostname.
