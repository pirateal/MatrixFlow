# Reverse-controller GitHub runner retest

This marker records the 2026-12-26 retest of the MatrixFlow MFC1 reverse network controller across independent GitHub Actions Linux runners.

Acceptance targets:
- Two-runner binary message delivery and acknowledgement.
- Eight-runner all-to-all bidirectional exchange: 56 directed messages acknowledged.
- Outbound-only worker connections through the temporary public HTTPS reverse tunnel; no Tailscale dependency.
