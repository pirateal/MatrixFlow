# MFNF bounded binary protocol increment

Date: 2027-01-02  
Branch: `mf-network-fabric-research`

## Binary record and worker ticket

`mfnf_protocol.py` defines a version-1 binary record:

- 16-byte fixed header: magic, version, kind, flags, sequence, payload length.
- Explicit 8 MiB maximum payload; exact record length required.
- HMAC-SHA256 authentication over header and payload.
- Fixed message-kind allowlist.
- No JSON/base64 expansion in the binary protocol data path.
- Run-bound worker tickets with a maximum 15-minute lifetime, worker allowlist, expiry checks and HMAC integrity.
- A session-local monotonic sequence guard; durable replay protection across reconnects remains a coordinator responsibility.

The ticket secret must be at least 256 bits and must be delivered out-of-band (for example, a GitHub Actions secret). Do not commit it or print tickets. A deployment should mint a distinct secret/ticket set per workflow run and discard it when the run ends.

## TLS context policy

`mfnf_tls.py` provides explicit TLS context constructors:

- Client contexts require a supplied CA file, certificate verification and hostname checking.
- Server contexts require an explicit certificate/private-key pair.
- Both sides require TLS 1.2 or newer and disable TLS compression.
- The server context does not request client certificates: worker authorization is expected to use the short-lived application ticket after the TLS channel is established.

The TLS helper is tested with an ephemeral self-signed localhost identity generated inside GitHub Actions. The private key is created under the runner temporary directory and is not committed or uploaded as an artifact.

## Security boundary and integration status

HMAC provides message integrity and possession authentication; it is not encryption and does not replace TLS. The new TLS context helpers and binary stream framing are currently tested together on a local TLS connection, but the existing four-worker loopback relay still uses its older JSON/base64 demonstration protocol. The helpers are not yet integrated into that relay's coordinator/worker state machine.

Ticket verification rejects malformed base64 and malformed claim types as protocol errors. Production issuance still needs a trusted coordinator/secret source, durable ticket-consumption tracking, one-time worker registration, duplicate-session rejection and secret rotation. The relay must also enforce per-run session quotas, timeouts, queue limits and reconnect policy.

## Validation

The workflow compiles the protocol, TLS helper and test modules; runs protocol tests plus a TLS-protected binary-frame round trip; and separately runs the existing four-worker TCP loopback proof.

The TLS test proves local certificate trust/hostname validation and binary framing over TLS. The four-worker proof remains a single-runner loopback test. Neither is evidence of cross-runner or Internet/NAT reachability.

## Next step

Integrate ticket verification and bounded binary frame reads/writes into the coordinator/worker session implementation, including atomic ticket consumption and duplicate-session handling. Only after that should a separate-runner workflow be wired to a relay URL and per-run secrets. No public endpoint or credentials are assumed here.
