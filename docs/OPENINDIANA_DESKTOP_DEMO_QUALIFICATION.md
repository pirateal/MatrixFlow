# OpenIndiana Desktop Demonstration Qualification

## Scope

This branch qualifies a real OpenIndiana Hipster 2026.10 graphical live environment under QEMU TCG before MatrixFlow desktop integration begins. The intended desktop is the supported MATE environment with the OpenSolaris-inspired Nimbus theme.

This is a bounded demonstration gate, not a claim that every illumos facility has been qualified. The earlier minimal-image console boot and Linux reference preflight are useful groundwork, but they do not establish that the GUI boots or that Firefox can reach MatrixFlow services.

## Test lanes

The workflow runs one isolated x86-64 QEMU guest and records:

1. **GUI boot:** boot the official OpenIndiana GUI Live ISO and inspect the VNC framebuffer.
2. **Desktop identity:** capture visible desktop evidence and preserve serial/kernel logs. Desktop identity is marked confirmed only when screenshot evidence visibly identifies the MATE session; OCR is supporting evidence, not authoritative visual inspection.
3. **Display capture:** save a VNC screenshot as a workflow artifact.
4. **Guest networking:** expose a harmless local HTTP test page through QEMU user-mode networking and forward host TCP port 18080 to guest-visible `10.0.2.2:8080`.
5. **Browser:** use the VNC console to attempt to launch Firefox against that page; preserve a second screenshot and OCR output.

## Safety and resource limits

- Uses the official OpenIndiana GUI ISO and verifies its published SHA-256 sidecar before boot.
- QEMU TCG only; no KVM assumptions and no performance comparisons.
- 4 GiB guest RAM, two emulated CPUs, no persistent guest disk required for the live session.
- Bounded boot/test duration; no credentials, secrets, or public ingress.
- HTTP endpoint is a local test page only. This does not expose MatrixFlow or Cloudflare.
- Workflow artifacts contain logs and screenshots and should be inspected before marking GUI/browser acceptance as passed.

## Acceptance interpretation

- **PASS:** evidence directly demonstrates the criterion.
- **PARTIAL:** guest starts but desktop/browser evidence is incomplete.
- **INCONCLUSIVE:** QEMU starts but no reliable guest evidence is captured.
- **NOT RUN:** a stage was not attempted.
- A green Actions job means the evidence collection workflow completed; it does not automatically mean all five acceptance criteria passed.

## Next step after qualification

Only after inspecting the screenshots should we integrate the existing MatrixFlow Swarm Deck as a browser-based control surface. Reuse its existing APIs and MatrixFlow authenticated networking. Do not fork or replace the worker fabric, and do not modify `main` without explicit approval.
