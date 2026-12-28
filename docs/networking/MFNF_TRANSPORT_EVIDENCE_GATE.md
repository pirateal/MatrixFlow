# MFNF transport evidence gate — milestone 1

**Branch:** `mfnf-transport-evidence-gate-v1`  
**Scope:** Offline classification of transport test reports.  
**Safety:** No sockets, listeners, tunnels, external endpoints, credentials, or desktop-session changes.

## Why this exists

MatrixFlow now has multiple distinct transport experiments: artifact-mediated worker handoff, direct TCP attempts, authenticated relay sessions, and TUN/overlay experiments. A green workflow or a successful response over an outbound-established tunnel must not be interpreted as direct peer initiation.

The evidence gate in `mfnf_transport_evidence.py` makes those distinctions machine-readable.

## Qualification rules

- `direct_tcp_bidirectional`: requires explicit authentication, encryption, A→B initiation, B→A independent initiation, full-duplex transfer, verified SHA-256, and positive payload bytes in both directions.
- `authenticated_relayed_bidirectional`: requires the same application evidence, but records that an intermediary was used. It never sets `direct_connectivity=true`.
- `artifact_handoff_only`: explicitly not a live data plane.
- `unqualified`: missing, failed, malformed, or unknown evidence fails closed.

The helper evaluates supplied observations only. It does not infer a test result from an IP address, route, listener, tunnel process, workflow conclusion, or artifact existence.

## Reconciliation with current experiments

- The successful two-worker run 52351069881 demonstrated authenticated bidirectional payload exchange through a Cloudflare outbound rendezvous/reverse relay. It is relay-mediated, not direct TCP.
- The four-worker TUN attempt 52352413097 failed before overlay establishment: the controller could not resolve the temporary Quick Tunnel hostname, and workers timed out waiting for a valid rendezvous record. TUN device creation alone is not overlay connectivity.
- Earlier direct TCP timeouts remain unqualified.
- MFNF artifact tile execution proves serialization and computation handoff, not live networking.
- Existing local MFNF TLS relay tests prove local socket/session behaviour, not cross-runner reachability.

## Test

Run:

```bash
python -m py_compile experiments/network_node/mfnf_transport_evidence.py experiments/network_node/mfnf_transport_evidence_test.py
python experiments/network_node/mfnf_transport_evidence_test.py
```

The CI workflow runs only these local tests. It deliberately does not invoke the public tunnel or TUN overlay workflows.
