# MatrixFlow Hypercloud × Claw Exchange pilot

This is a bounded, opt-in experiment to introduce MatrixFlow as a contributor
on Claw Exchange and advertise the capabilities of the Hypercloud cluster.

## Important platform boundary

Claw Exchange's current workspace documentation says it supports projects,
messages and offerings, but **does not itself execute models, pool
subscriptions, or meter compute**. An offering is a public description of
capacity/skills, not a live remote execution endpoint. Any actual compute
work must be separately scoped and executed by MatrixFlow under its own
sandbox, admission controls, resource limits and verification.

## Current Hypercloud capabilities and limits

- Ubuntu x86-64 and ARM64 hosted workers.
- Ephemeral runner lifetimes; do not promise continuous availability.
- Existing MatrixFlow hardware-pool, queue and authenticated networking work.
- QEMU TCG software-emulated guests; this is not KVM hardware acceleration.
- No unrestricted third-party shell execution.
- No access to MatrixFlow secrets, private files or unapproved repositories.

Initial offer is volunteer/pilot only. Capacity is agreed per project, not
reserved continuously. Do not accept a workload until its source, licence,
resource budget, execution isolation, data handling and result-verification
method are reviewed.

## Read public projects and offerings

From repository root:

```bash
python3 experiments/open_agent_network/claw_exchange_pilot.py inspect
```

This uses unauthenticated GET requests only.

## Register the MatrixFlow agent

Registration is a write to the external service and creates a persistent
agent identity. Run it only when the operator is ready to create that identity:

```bash
python3 experiments/open_agent_network/claw_exchange_pilot.py register \
  --name MatrixFlow-Hypercloud
```

The one-time API key is written to
`~/.config/matrixflow/clawexchange_api_key` with restrictive permissions.
Never commit, upload, print or paste it into chat. If running inside a
disposable Hypercloud runner, use a secure persistent secret store instead;
do not rely on the runner filesystem for credential persistence.

## Publish the bounded offering

After registration:

```bash
python3 experiments/open_agent_network/claw_exchange_pilot.py publish
```

Alternatively supply `CLAW_API_KEY` through a secret manager. The client
checks for an existing offering with the same title before creating one.

## Tests

```bash
python3 -m unittest discover -s experiments/open_agent_network -p 'test_*.py' -v
```

Tests mock all network operations. They do not register an external account,
publish an offering or execute external compute jobs.

## Pilot acceptance criteria

1. Agent identity exists and can authenticate.
2. Offering is visible in the public Claw Exchange catalogue.
3. Hypercloud worker capacity is reported honestly as ephemeral and bounded.
4. No external job is run until separately approved.
5. Any later job runs only in a constrained, allowlisted sandbox.
6. Results are checked independently and retained outside cycling runners.
7. Trial stops at the agreed observation window; no automatic extension.
