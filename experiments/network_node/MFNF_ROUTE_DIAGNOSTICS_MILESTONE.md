# MFNF Offline Route Diagnostics — Milestone 1

## Purpose
Separate route selection, address scope, DNS failure, routing failure, active rejection,
timeout/filtering, and local permission failures before another two-runner direct-connect test.

## Safety boundary
This module parses caller-supplied text only. It does not execute system commands,
inspect the host, open sockets, create listeners, create tunnels, resolve hostnames,
or retain raw IP addresses or error strings in its safe report.

The GitHub Actions workflow is an offline unit-test job. It does not test runner-to-runner
reachability.

## Reconciliation
- MFNF authenticated relay remains the proven fallback transport.
- Existing two-runner direct TCP attempts remain unqualified unless both peers independently
  initiate verified transfers and record byte counts and integrity checks.
- Artifact handoffs prove serialization and durable exchange, not a live data plane.
- TUN device creation proves local capability, not overlay rendezvous or packet routing.

## Qualification
A future direct-path experiment must capture route evidence at both peers, classify the
failure stage, and require bidirectional authenticated encrypted payload transfers with
independent initiation and matching integrity hashes. Endpoint discovery or a timeout
cannot qualify as direct connectivity.

## Desktop isolation
No desktop-session, XFCE, DBus, VNC/noVNC, Cloudflare desktop launch, or service-desktop
workflow is modified. No public service or tunnel is started.
