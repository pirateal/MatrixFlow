# MatrixFlow NAT Traversal — Test Results

**Test date:** 2026-12-25 (UTC)  
**Branch:** `cache-aware-matrixflow-lab`

## Executive result

**PASS — two independent GitHub-hosted workers completed an authenticated HTTP request/response exchange through a temporary public reverse tunnel.**

Final workflow:
[MatrixFlow NAT Traversal Tunnel Probe — run #51791705267](https://github.com/pirateal/MatrixFlow/actions/runs/51791705267)

All four jobs succeeded:

| Job | Result |
|---|---:|
| Rendezvous | PASS |
| Gateway | PASS |
| Peer | PASS |
| Cleanup | PASS |

## Successful request/response evidence

The gateway worker started the bounded MatrixFlow HTTP service on loopback and created a Cloudflare Quick Tunnel. The peer worker found the temporary public hostname through the short-lived rendezvous channel.

The peer log recorded:

```text
GATEWAY_DISCOVERY=PASS
CURL_IPV4_HEALTH=PASS
TUNNEL_ROUNDTRIP=PASS
HTTP_STATUS=200
REQUEST_BYTES=126
RESPONSE_BYTES=221
REQUEST_AND_REPLY_BOTH_TRAVERSED_TUNNEL=PASS
IP_FAMILY=IPv4
```

The client generated a random nonce, sent it to the service, and required the same nonce in the response. This confirms the reply came back from the service that received the request.

The gateway log also recorded:

```text
LOOPBACK_SERVICE=PASS
CLOUDFLARE_QUICK_TUNNEL=READY
PUBLIC_TUNNEL_HEALTH=PASS
TEMPORARY_GATEWAY_PROCESSES_STOPPED=PASS
```

The cleanup job deleted both temporary rendezvous comments and closed the issue mailbox. The public tunnel process and loopback service were stopped. The random access token and temporary hostname are intentionally not stored in this report.

## Direct inbound IP comparison

Corrected direct-IP test:
[MatrixFlow Public IP Reachability Probe — run #51790782696](https://github.com/pirateal/MatrixFlow/actions/runs/51790782696)

Worker A:

- Started an HTTP listener on port `8765`.
- Successfully checked its own listener through loopback.
- Reported egress IP `20.65.227.161`.

Worker B attempted to connect directly to `20.65.227.161:8765`. The connection timed out after approximately 5 seconds:

```text
PEER_TO_PUBLIC_IP_HTTP=FAIL
CURL_EXIT=28
DETAIL=curl: (28) Connection timed out after 5002 milliseconds
```

That result is consistent with the runner's public egress IP not being a public inbound mapping to the ephemeral VM.

## Earlier diagnostic iterations

The successful result required correcting three issues in the test harness:

1. The initial direct-IP workflow used an unset shell variable in its rendezvous marker. That first attempt was not counted as a network result.
2. The first reverse-tunnel client used the default Python address selection. The peer reported `Network is unreachable`; the client was then changed to explicitly use IPv4 and the workflow added an IPv4 health check.
3. A later attempt stopped the listener and tunnel at the end of the startup step. The gateway was changed to keep both processes alive across workflow steps and stop them explicitly after the peer test.

The final run above passed with those corrections.

## Interpretation

This is reverse tunnelling, not a custom NAT implementation.

- The worker initiates an outbound connection to the tunnel edge.
- The edge exposes a temporary public HTTPS hostname.
- Requests arriving at that hostname are routed back over the worker's established outbound tunnel.
- The local service can remain bound to loopback.
- Responses return through the same tunnel.

No cloud NAT table, security group, or inbound firewall rule was changed.

## Scope and limitations

This result proves one peer worker can exchange a request and response with one gateway worker through a temporary relay.

It does **not** yet prove:

- Eight workers simultaneously connected through the same gateway.
- Direct peer-to-peer TCP or UDP hole punching.
- Kubernetes orchestration.
- Persistent cluster availability or a static public IP.
- High-throughput task transport or distributed matrix acceleration.

The separate eight-worker ring test
([run #51790169228](https://github.com/pirateal/MatrixFlow/actions/runs/51790169228))
already verified message exchange among eight independent runner jobs using a GitHub API mailbox. That is a distinct test and should not be conflated with the two-worker reverse-tunnel test.

## Next acceptance test

Build a persistent MatrixFlow gateway, then start eight bounded worker jobs. Each worker should:

1. Open an authenticated outbound TLS session to the gateway.
2. Register a unique worker ID and CPU capability.
3. Send periodic heartbeats.
4. Receive a broadcast health-check task.
5. Return an acknowledgement with its worker ID and task ID.

**Acceptance criterion:** the gateway observes eight simultaneous authenticated sessions and receives eight distinct acknowledgements through one public hostname/IP.

After that, dispatch a small INT8 matrix operation across the workers and compare the reconstructed result against a deterministic single-worker reference.


## Eight-worker reverse-tunnel compute cluster — verified

A later experiment combined the public reverse tunnel with the eight-worker scheduler.

Successful runs:

- [Run #51795551382](https://github.com/pirateal/MatrixFlow/actions/runs/51795551382)
- [Run #51796182311](https://github.com/pirateal/MatrixFlow/actions/runs/51796182311)

The latest run completed all 12 jobs successfully: self-test, rendezvous, gateway, seven remote worker jobs, and cleanup. The gateway process hosted Worker 0 locally, so the cluster comprised eight workers across eight independent runner environments and seven remote TLS sessions.

Latest report:

- Matrix: 1,024 × 1,024 INT8.
- Work: 1,048,576 multiply-accumulates.
- Eight workers: 128 output rows each.
- Raw binary payload: 1,056,768 bytes across all eight workers.
- Payload and result checksums: all valid.
- Distributed result exactly matched the serial reference.
- Result sum: 124.
- Each remote worker used one reusable TLS connection and four HTTP requests.

The paired local-kernel benchmark in run #51796182311 measured an aggregate native-C versus Python-reference speed ratio of 66.697× (per-worker range 54.173×–80.159×). This is a local kernel comparison, **not** a distributed cluster speedup.

See [PERFORMANCE_ANALYSIS.md](PERFORMANCE_ANALYSIS.md) for timing breakdowns, interpretation, and the next optimization plan.


## Authentication and transport update — 2026-12-26

The worker transport code now sends timing telemetry inside the result submission, reducing the worker protocol from four HTTP requests to three:

1. Worker registration.
2. Binary task poll.
3. Result plus timing telemetry.

Local eight-worker protocol tests passed in [run #51797727187](https://github.com/pirateal/MatrixFlow/actions/runs/51797727187). After the OIDC verifier was added, the revised 10-test suite also passed in [run #51798660185](https://github.com/pirateal/MatrixFlow/actions/runs/51798660185).

The live eight-worker workflow has now been changed to use job-scoped GitHub Actions OIDC tokens. The public rendezvous comment carries only the temporary endpoint. The new full-cluster run is [#51798769396](https://github.com/pirateal/MatrixFlow/actions/runs/51798769396); it was queued when this note was written, so live OIDC authentication and the revised three-request path still require end-to-end confirmation.

The earlier successful eight-worker compute result (#51796182311) remains valid for numerical correctness and reverse-tunnel transport, but it used the previous temporary shared bearer-token mechanism and four-request protocol.
