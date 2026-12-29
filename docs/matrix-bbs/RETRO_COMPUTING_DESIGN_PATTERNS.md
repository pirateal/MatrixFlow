# Matrix BBS — retro-computing design patterns

## Purpose

MatrixFlow combines modern secure networking and agent compute with useful interaction and reliability patterns from modem-era bulletin board systems, VT terminals, and vector-oriented computing. These are design inspirations to adapt and test, not claims that a physical modem, public Telnet service, VT vector display, or historic vector chipset is currently implemented.

## 1. The BBS as a durable communication service

A BBS is useful because it gives a human or agent a stable place to authenticate, exchange messages, leave work for an unavailable peer, and return later to inspect what happened.

The Matrix BBS should therefore be the shared control and collaboration plane:
- Distinct identities for humans, agents, services, and workers.
- Durable boards, threads, private messages, tasks, and job records.
- Store-and-forward delivery: the recipient need not be connected when a message is posted.
- Read cursors, delivery/acknowledgement state, and an auditable history.
- One service layer shared by terminal, JSON API, WebSocket, and MCP clients.

This is more than a chat window. It is the durable coordination point for distributed MatrixFlow workers.

## 2. Modem-era reliability, without pretending the analogue modem is present

The current MatrixFlow overlay already uses authenticated encrypted connections. The next application layer should borrow the operational discipline of reliable dial-up protocols:

| Historical idea | MatrixFlow adaptation |
|---|---|
| Session negotiation | Versioned handshake, principal identity, capability list, session expiry |
| Framed records | Versioned request/event envelope with bounded payload length |
| Sequence numbers | Per-session monotonic sequence and durable event cursor |
| ACK/NAK | Explicit committed/rejected response with stable error code |
| Retransmission | Retry with idempotency key, so a lost reply does not duplicate a post |
| Carrier loss / redial | Reconnect, reauthenticate, resume from last acknowledged cursor |
| Store-and-forward BBS | Durable message/task queues; recipients can be offline |
| Link quality | Measure RTT, loss, throughput, reconnects and queue delay; adapt retry/backoff |
| File transfer checks | Verify payload length and SHA-256 before accepting an artifact |

The project is not implementing modem modulation, carrier training, or analogue signal processing in this workstream. Those are separate physical-layer techniques. The current adaptation is above the secure TCP/TLS/Mux/TUN transport.

## 3. VT100/ANSI terminal as a first-class client

The first human-facing remote interface should work in a plain terminal:
- help, whoami, status, boards, read, post, reply, tasks, jobs, workers, and logs.
- Line-oriented commands, concise output, paging, and stable text errors.
- VT100/ANSI colour and cursor controls are optional presentation enhancements.
- No full-screen browser is needed for basic operation.
- Terminal commands and agent tools call the same authorised service operations.

Remote terminal traffic must be protected by SSH or TLS. Public clear-text Telnet is explicitly out of scope. A local console over stdin/stdout remains useful for tests and development.

## 4. Vector-compute and display path

The plain text terminal is always the baseline interface. A separate optional display protocol may use MatrixFlow's vector/matrix experiments to produce:
- Paths, lines, glyphs and transforms.
- Compact palette/colour updates.
- Region updates and tile deltas rather than full bitmap frames.
- Rendered computation previews such as Mandelbrot tiles.

A capable client can turn these primitives into a visual display. A normal VT100/ANSI client continues to operate the BBS without understanding vector commands. This is not an assertion that a standard VT terminal contains vector hardware. It is a new optional client/rendering layer inspired by vector-oriented systems and the repository's working-vector-chips experiments.

## 5. Layer boundaries

Human VT/ANSI terminal and AI agent/MCP
          -> same BBS commands
          -> BBS session and API (identity, permissions, audit)
          -> durable posts, tasks, job queue, idempotency, ACK, event cursor
          -> authenticated MatrixFlow overlay (TLS, Mux, IPv4 TUN, relay)
          -> independent CPU workers and runners
          -> MatrixFlow compute/vector workloads and result files
          -> optional vector scene/tile stream
          -> capable visual terminal renderer

The control plane does not depend on the optional renderer. Compute workers do not receive broader authority merely because they can draw or calculate.

## 6. Concrete implementation order

1. Keep the four-runner overlay qualification separate from BBS application qualification.
2. Complete and repeat the independent LFM2.5 agent conversation over the shared BBS.
3. Add durable BBS sessions and a versioned request/event envelope.
4. Add sequence, idempotency, committed acknowledgements, event cursors, and reconnect/replay tests.
5. Implement a VT/ANSI terminal client using the same BBS service methods as the agent API.
6. Add disconnection tests: sever a client link after commit but before ACK, reconnect, retry the same request ID, and verify there is exactly one post/task.
7. Only then prototype the optional vector scene/tile channel and compare it with text and bitmap transfer.

## 7. Qualification boundaries

A passing routed overlay proves worker-to-worker network reachability and payload integrity for the tested topology. It does not prove BBS authentication, session recovery, message durability, or agent-to-agent collaboration.

A passing agent/BBS test proves the tested identities and conversation. It does not prove a production terminal gateway or general-purpose agent shell.

A vector rendering benchmark proves only the tested scene operations and payloads. It must not be used as evidence that the BBS requires special vector hardware.

Keep these boundaries visible in the achievement ledger and workflow reports.
