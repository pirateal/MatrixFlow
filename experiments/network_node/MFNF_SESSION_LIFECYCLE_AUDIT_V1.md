# MFNF Session Lifecycle Audit v1

Base: `matrixflow-hypercloud-virtualization-v1` at `d76649305d7a87239328ece05ffc5be2bf0d693e`.

## Motivation

The 2027-01-01 HyperCloud overlay run 53175444337 reached a real overlay test on worker-03: it reported TCP reachability to the other three virtual peers with nonzero payloads and SHA-256 values. However, the controller failed with only two of four peer reports, while the other workers repeatedly saw `cluster is already in ready state` or `peer closed`.

This is stronger evidence than the earlier TUN-only tests, but it is not a successful four-worker qualification. No artifact was retained by that run.

## Milestone

The offline lifecycle auditor checks event ordering across authentication, controller readiness, welcome delivery, and overlay-link establishment. It reports post-ready retries and incomplete worker sets rather than counting worker-job success as fabric readiness.

This is a diagnostic utility only. It does not change the live controller, open sockets, start a tunnel, or assert that the HyperCloud run passed. It must be wired to sanitized controller events before it can diagnose production traces.

## Reconciliation

MFNF's authenticated relay and tile envelope remain the transport-independent base. The HyperCloud TUN/Mux path is a distinct overlay transport. The successful worker-03 peer probes are overlay TCP reachability through the Mux-backed virtual network, not direct host-to-host TCP. The old two-runner direct-TCP experiment remains unqualified.

## Safety

Offline-only CI. No public service, tunnel, cost, credentials, desktop-session changes, or main-branch updates.
