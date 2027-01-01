# Embodied Relay Protocol Soak Qualification

## Purpose

Run a bounded, two-hour synthetic qualification of the existing embodied-intelligence
relay on both Ubuntu x86-64 and Ubuntu ARM64 GitHub-hosted runners. This is a
reliability test of the current protocol implementation, not a live DayZ session.

## Scope

The test harness uses loopback WebSocket connections and synthetic frame payloads.
It exercises:

- Agent, vision-worker, and spatial-worker role registration.
- The current protocol-v1 registration response.
- A synthetic frame through vision and spatial stages.
- Frame acceptance and completed-result delivery.
- Duplicate frame-ID rejection.
- The configured pending-frame limit and backpressure response.
- Expired-frame cleanup and failed-frame accounting.
- Existing screen-space tracker unit tests.

The workflow repeats the full test suite for up to 120 minutes on each architecture.
Logs and runner environment details are uploaded as run artifacts.

## Safety and isolation

- No DayZ client, live game session, external tunnel, or model download is used.
- No session bearer URL, OIDC token, or other credential is created or published.
- The relay is bound to loopback inside the runner.
- Synthetic test worker authentication is stubbed only inside the test process.
- The production observer remains read-only. This work adds no game input, memory
  access, file modification, anti-cheat bypass, or remote command functionality.
- No changes are made to `main`.

## Interpretation

A passing soak means the tested protocol paths remained stable under repeated
synthetic local tests on the reported runner architecture. It does not prove
production Internet reliability, model accuracy, real-time DayZ perception,
world-space tracking, or stable-tunnel operation.

Failures should be preserved in the uploaded logs and converted into narrowly
scoped follow-up fixes. The next implementation milestones remain explicit
capability negotiation, bounded per-role queues, frame-stage deadlines,
worker heartbeat/reconnect generations, idempotency, and structured metrics.
