# MFNF bounded binary protocol increment

Date: 2026-12-28  
Branch: `mf-network-fabric-research`

## Added in this increment

`mfnf_protocol.py` defines a version-1 binary record:

- 16-byte fixed header: magic, version, kind, flags, sequence, payload length.
- Explicit 8 MiB maximum payload; exact record length required.
- HMAC-SHA256 authentication over header and payload.
- Fixed message-kind allowlist.
- No JSON/base64 expansion in the data plane.
- Run-bound worker tickets with a maximum 15-minute lifetime, worker allowlist, expiry checks and HMAC integrity.

The ticket secret must be at least 256 bits and must be delivered out-of-band (for example, a GitHub Actions secret). Do not commit it or print tickets. A deployment should mint a distinct secret/ticket set per workflow run and discard it when the run ends.

## Security boundary

The HMAC layer provides message integrity and possession authentication only. It is not encryption and does not replace TLS. The relay must use a TLS server context and workers must use a client context that validates the relay certificate and hostname. The existing loopback relay remains bound to `127.0.0.1`; this increment does not expose it.

The ticket is intentionally a small primitive, not a complete credential issuer. Verification now rejects malformed base64 and malformed claim types as protocol errors rather than leaking parser/type exceptions. Production issuance still needs a trusted coordinator/secret source, replay/session tracking, one-time worker registration, and secret rotation. The relay must also enforce duplicate-session rejection and per-run session quotas.

## Validation

The workflow runs compile checks, focused unit tests, and the pre-existing four-session loopback proof. The loopback proof is still a single-runner test; it is not evidence of cross-runner reachability.

## Next step

Integrate ticket verification and bounded frame reads/writes into the coordinator/worker stream implementation, then add a local TLS integration test with a generated ephemeral CA. Only after that should the separate-runner workflow be wired to a relay URL and per-run secrets. No public endpoint or credentials are assumed here.
