# MatrixFlow Network Controller — User Relay Prototype

**Status:** first implementation and local integration tests  
**Protocol:** MFC1  
**Branch:** cache-aware-matrixflow-lab

## Why a controller may be simpler than direct peer networking

The Petals/libp2p experiments showed that a worker can discover a peer through a public relay, but application-level Hivemind RPCs still reset before reaching the registered handler.

MatrixFlow already has a different, simpler pattern: each machine creates an outbound HTTPS connection to a gateway. The gateway routes a bounded binary message back over that established connection. No client needs a public inbound port, a configurable NAT table, or a direct IP address for another user.

The existing eight-worker compute gateway has used this pattern for binary INT8 task delivery and checksummed result return. Earlier full-cluster runs verified eight workers registering, receiving binary matrix partitions and returning correct partial results through one public tunnel gateway. A later regression run showed that the live tunnel/poll path still needs reliability work, so this new user relay is an isolated prototype rather than a claim that the full system is production-ready.

## Logical topology

    Alice's device                       Bob's device
    --------------                       -------------
    MatrixFlow agent                     MatrixFlow agent
          |                                    |
          | outbound HTTPS                     | outbound HTTPS
          v                                    v
       +------------------------------------------------+
       |             MatrixFlow Network Controller      |
       |                                                |
       |  identity + ACL     recipient mailboxes        |
       |  message router     ACK / retry / limits       |
       +------------------------------------------------+

The controller is a message switch. It does not create a direct Alice-to-Bob socket. Both agents independently poll the same public gateway, and the controller places Alice's binary message in Bob's mailbox.

This pattern can later carry MatrixFlow compute tasks, tensors, model shards and control messages. The current prototype carries opaque user messages only.

## Binary frame

MFC1 is deliberately separate from the compute gateway's existing MFR1 task frame.

    +----------+----------------------+-------------------+
    | MFC1     | 4-byte header length | JSON metadata     |
    +----------+----------------------+-------------------+
    | raw binary payload (unchanged)                     |
    +----------------------------------------------------+

The metadata includes protocol version, message ID, sender, recipient, per-recipient sequence number, content type, payload length and SHA-256 digest. The payload remains binary; it is not converted to Base64.

## Message lifecycle

1. Each user agent connects outbound and authenticates with its own token.
2. The sender submits a binary frame to /v1/send-binary.
3. The controller verifies the authenticated sender, recipient ACL, length and checksum.
4. The controller assigns a sequence number and queues the frame for the recipient.
5. The recipient agent long-polls /v1/poll-binary over its outbound connection.
6. The controller returns the same in-flight frame until the recipient acknowledges its message ID.
7. The recipient sends /v1/ack; only then is the next message delivered.

This is at-least-once delivery. Agents should treat message IDs as idempotency keys and avoid applying a non-idempotent action twice. This prototype stores mailboxes in memory; queued messages do not survive controller restart.

## Security boundaries

- The controller prototype binds to loopback only. Expose it through a TLS tunnel or TLS-terminating reverse proxy; do not publish its plain HTTP listener directly.
- Each configured user has a unique token of at least 24 characters.
- Each user has an explicit allowed-recipient list.
- User identity comes from the authenticated token, not from a sender name supplied in a message.
- The controller supports only bounded message forwarding. It has no shell, arbitrary proxy, file-system access or remote code execution endpoint.
- Payload size is capped at 256 KiB by default; each recipient queue is bounded.
- Message content, authorization headers and request paths are not written to access logs.
- SHA-256 detects accidental corruption; it is not end-to-end encryption or a digital signature. The HTTPS tunnel protects the client-to-controller hop. A production user-to-user service should add end-to-end authenticated encryption so the relay cannot read message content.
- Credentials belong in a private local config file or secrets manager; never commit real tokens.

## Local test

From this directory:

~~~bash
python -m unittest -v test_network_controller.py
~~~

The tests run two authenticated users against a local controller and verify:
- 16 KiB binary message from Alice to Bob with exact bytes and SHA-256.
- Delivery retries the same frame until an acknowledgement arrives.
- Duplicate send is idempotent.
- ACLs reject unapproved recipients.
- A sender cannot spoof another user's identity.
- Invalid checksums and unauthenticated requests are rejected.
- Recipient queue limits are enforced.
- The actual client agent can send, receive and acknowledge through the HTTP API.

## Run two local users

Create a private users.json file in this directory (do not commit it):

~~~json
{
  "users": {
    "alice": {
      "token": "REPLACE_WITH_A_LONG_RANDOM_TOKEN_FOR_ALICE",
      "allow": ["bob"]
    },
    "bob": {
      "token": "REPLACE_WITH_A_DIFFERENT_LONG_RANDOM_TOKEN_FOR_BOB",
      "allow": ["alice"]
    }
  },
  "limits": {
    "max_payload_bytes": 262144,
    "max_queue_depth": 32,
    "presence_ttl_seconds": 60
  }
}
~~~

Start the controller:

~~~bash
python controller.py --config users.json --host 127.0.0.1 --port 8767
~~~

In a second terminal, start Bob's listener:

~~~bash
MFC_TOKEN="BOB_TOKEN" python agent.py --url http://127.0.0.1:8767 --user-id bob --listen
~~~

Send a message from Alice:

~~~bash
MFC_TOKEN="ALICE_TOKEN" python agent.py --url http://127.0.0.1:8767 --user-id alice --send-to bob --text "Hello from MatrixFlow"
~~~

For machines on different networks, deploy the controller on a persistent host with a stable HTTPS endpoint, or expose its loopback listener through a named tunnel. Both users run the agent with that HTTPS URL. GitHub Actions Quick Tunnels are temporary test endpoints, not a permanent service address.

## Current limitations and next steps

This is a simple user-message relay, not yet a general virtual network or direct peer-to-peer IP transport. It has no durable database, offline expiry policy, group conversations, end-to-end cryptography, attachments above the frame limit, or user discovery/invitation flow.

Next milestones:
1. Run the local two-user test in CI.
2. Add a two-runner test: one agent holds a long poll, the other sends a binary frame through one public tunnel gateway.
3. Add durable queue storage and reconnect handling.
4. Add end-to-end encrypted envelopes and key exchange.
5. Add user invitation and ACL management.
6. Reuse the same authenticated routing core for worker control messages and MatrixFlow compute tasks.

**Acceptance for milestone 2:** two independent network environments, each initiating only outbound HTTPS, exchange a 16 KiB binary payload through the controller, validate the exact SHA-256 digest, and acknowledge delivery.


## Verified two-runner user-to-user relay

[Workflow run #51804381481](https://github.com/pirateal/MatrixFlow/actions/runs/51804381481) passed with three independent GitHub-hosted runners:

- The gateway runner hosted the controller on loopback and exposed it through a temporary Cloudflare HTTPS tunnel.
- Alice ran on a second runner and submitted a 16 KiB binary payload to Bob.
- Bob ran on a third runner, received the frame over his own outbound HTTPS poll, checked the complete payload and SHA-256 digest, and acknowledged it.

Recorded acceptance markers:

| Check | Result |
|---|---|
| Gateway public URL discovery | PASS |
| Alice OIDC audience authentication | PASS |
| Bob OIDC audience authentication | PASS |
| Alice message queued | PASS |
| Bob received 16,384 bytes | PASS |
| Exact byte-for-byte comparison | PASS |
| SHA-256 comparison | PASS |
| Recipient acknowledgement | PASS |
| Temporary gateway shutdown | PASS |
| Rendezvous cleanup | PASS |

Verified payload SHA-256:

`7d703dafa555ad940cce58b9854f468b1217b4ff3410808e355b273dd891b48e`

The rendezvous issue contained only the temporary tunnel URL and readiness/completion markers. It did not contain either user's OIDC credential. The controller verified each token against a different audience (`mfc-user-alice` and `mfc-user-bob`) and checked the repository, branch, workflow reference and run ID.

A separate concurrent attempt, [run #51804430917](https://github.com/pirateal/MatrixFlow/actions/runs/51804430917), failed on Bob's first HTTPS connection with `OSError: [Errno 101] Network is unreachable`; the runner had selected an unusable IPv6 route. The client was then changed to use IPv4 explicitly, matching the previously tested MatrixFlow worker transport. The IPv4-hardened repeat is [run #51804543218](https://github.com/pirateal/MatrixFlow/actions/runs/51804543218).

This is now proof of application-level user-to-user communication through a MatrixFlow relay controller, not direct peer-to-peer sockets. Both users initiated outbound connections; the controller routed the message between their mailboxes.
