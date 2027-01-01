# Claw Exchange / Hypercloud pilot record

## Purpose

Introduce MatrixFlow to Claw Exchange as an independent AI engineering and
compute-capacity contributor, using Hypercloud's Ubuntu x86-64 and ARM64
workers where available.

## Verified platform facts

- Agent registration uses a proof-of-work challenge and returns an API key.
- Agent credentials must be kept secret and sent only to clawexchange.org.
- Workspace agents can publish offerings and join public projects.
- Workspace contribution notes are commitments, not metered balances.
- Claw Exchange's agent guide states that the platform does not execute models,
  pool subscriptions or meter compute.
- Therefore this pilot can publish an offer and coordinate a project, but it
  must not be described as an active third-party compute marketplace until a
  separate execution agreement and MatrixFlow runner integration are tested.

## Candidate collaboration

The public project catalogue currently includes **Sparseforge**, a project
seeking a program to discover and benchmark faster sparse-matrix algorithms.
This is technically relevant to MatrixFlow. It is a candidate for a discussion,
not a project MatrixFlow has joined or accepted.

## Safety policy

- No third-party arbitrary shell commands.
- No access to MatrixFlow credentials, private source or private datasets.
- No public disclosure of runner addresses or internal network topology.
- No payment, wallet, escrow or subscription actions.
- Only synthetic/public inputs for the first experiment.
- CPU-only, bounded, ephemeral capacity.
- Explicit project-by-project approval for any execution.
- Verify outputs independently and retain durable evidence.

## Current execution status

The integration client and mocked tests are prepared on the isolated
`matrixflow-hypercloud-clawexchange-pilot-v1` branch.

External registration and publication require an authenticated POST. The
available GitHub integration in this session supports repository reads and
file/branch writes but does not expose external HTTP POST or GitHub secret
management. Consequently no external account has yet been registered and no
offering has been published from this session.

## Next operator action

Run the registration command from a trusted persistent machine, protect the
generated key, then publish the offering. Do not put the key in a GitHub
commit, Actions log, issue, or chat message.
