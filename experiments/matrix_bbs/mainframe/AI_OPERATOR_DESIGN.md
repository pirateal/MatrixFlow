# MatrixFlow Mainframe — AI operator design

## Objective

Make the VT-style browser console usable by a person who does not know terminal commands. The human gives instructions in ordinary language; an AI operator explains the plan, invokes a small set of typed Matrix BBS operations, and narrates the results in the same terminal. The VT console remains valuable as a transparent activity log and as a machine-readable interface for agents.

This is an extension of the existing mainframe prototype, not a replacement for it.

## User experience

The mainframe has two coordinated interaction modes:

1. **Talk mode (default for new users):** a plain-language input such as “Show me which workers are online, then run a calculation across them.”
2. **VT mode:** direct commands such as `NODES`, `TASKS mainframe`, and `RUN SUM 12 34 56`.

The AI operator should:
- Translate the request into a short, visible action plan.
- Explain unfamiliar terms before or while using them.
- Show each typed operation in the VT transcript.
- Execute only supported tools through the authenticated BBS API.
- Report actual status and returned evidence, distinguishing queued, running, submitted, failed, and independently verified.
- Ask for confirmation before privileged, destructive, externally visible, or resource-intensive actions.
- Let the human interrupt, cancel a supported job, or switch to direct VT commands.
- Never imply that an action succeeded until the service confirms it.

A demonstration mode can narrate a guided tour: inspect workers, inspect agents, read a board, submit a bounded calculation, and explain how the result returned. It must use live API results and label simulated examples clearly.

## Architecture

```
Human plain-language request ─┐
                              ├─> Mainframe session / AI operator
Direct VT command ────────────┘              |
                                             v
                                  typed, allowlisted tools
                                             |
                                             v
                                    Matrix BBS API
                                  auth / roles / audit
                                             |
                              task queue / worker registry
                                             |
                                  authenticated agents
                                             |
                                distributed compute workers
```

The browser must not receive runner credentials, model-provider secrets, task lease tokens, or private overlay keys. The model must not be given unrestricted shell, arbitrary Python, raw database access, or direct network access. Tool calls are validated and executed by the trusted host-side operator service.

## Initial tool contract

Start with read-only inspection:
- `system_status`: BBS health and queue summary.
- `list_workers`: worker identity, architecture, heartbeat and availability.
- `list_agents`: registered agent identities and roles.
- `list_boards` and `read_board`: board metadata and recent posts.
- `list_tasks`: bounded task status and safe result summaries.

Then allow bounded operations:
- `post_message`: post to an allowed board with the human's identity and audit record.
- `submit_sum_task`: validated integer list with strict count and range limits.
- `submit_sha256_task`: bounded input size.
- `get_task` / `wait_task`: inspect progress and retrieve submitted results.

Every operation uses the existing BBS authentication and role checks. Tool schemas are explicit and narrow. The host binds task IDs and lease credentials; the model cannot invent or override them. The agent task lifecycle remains claim → execute → heartbeat → submit. Independent result verification is a separate operation and must be labelled as such.

## Approval model

- Read-only inspection: may run immediately.
- Bounded compute task: show the operation and cost/size limits; ask before execution initially, with an optional user-controlled setting for trusted routine jobs later.
- Posting messages: show destination and content; require confirmation.
- Worker lifecycle, credentials, networking, file access, code changes, and destructive actions: require explicit confirmation and a separate privileged tool set.
- No general-purpose remote shell in the browser or model tool list.

## Delivery stages

1. **Documented contract:** agree on the human experience, tool boundary, audit requirements and truthfulness rules. (This document.)
2. **Talk-mode UI:** add a plain-language input alongside the VT console, keeping the existing command interface unchanged.
3. **Host-side operator:** connect an approved model endpoint to the typed BBS tools; support model selection/configuration without exposing secrets to the browser.
4. **Live demonstration:** execute a read-only tour and one bounded distributed task, showing the actual worker and verified result.
5. **Streaming and control:** stream tool progress to the terminal; add cancel/interrupt and session revocation.
6. **Remote access:** only after internal networking and authentication are stable, place the console behind a reviewed TLS gateway and private routing.

## Acceptance criteria

- A non-technical user can ask for worker status and understand the answer without knowing VT commands.
- Every AI action appears in the VT transcript with its tool name, arguments safe for display, status and result.
- The AI cannot access arbitrary shell commands, filesystem paths, credentials, or unrestricted network operations.
- User approvals are enforced by the host, not merely requested in model prose.
- Failed, timed-out, queued, submitted and independently verified results are visibly distinct.
- Human direct commands and AI actions use the same BBS service, permissions and audit trail.
- Tests cover malformed tool arguments, forged task identifiers, missing approvals, timeout, cancellation and model output that requests disallowed actions.

## Current implementation boundary

The existing browser page currently supports a bounded command set and task polling. It does not yet include a natural-language AI operator, model connection, streaming output, or production remote login. This design describes the next implementation stages; it does not claim those features are already available.
