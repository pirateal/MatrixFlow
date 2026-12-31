# MFNF cross-runner run evidence reconciliation

## Motivation

The 2026-12-31 geographic runner experiment (run 52992726402) had successful
worker jobs while its controller failed with a timeout waiting for all eight
workers to register into the 4-active/4-standby pool. A worker job success is
not sufficient evidence of a qualified pool.

## Reconciler

`mfnf_run_evidence.py` validates controller readiness and worker evidence as
one run. It requires the expected number of unique workers, successful worker
jobs, authentication, nonzero sent and received byte counts, valid SHA-256
digests, successful controller status, rendezvous publication, and pool-ready
state. Any missing or contradictory evidence fails closed.

Transport labels remain distinct. An all-direct-TCP report may be classified
direct only when every other qualification condition passes. An authenticated
relay is never reported as direct. The output always leaves distributed
acceleration false because this schema does not compare compute baselines.

## Scope and safety

This is an offline parser/test milestone. It does not fetch artifacts, contact
workers, resolve DNS, create tunnels, bind sockets, or alter desktop-session
components. It does not change the existing geographic workflow. Integration
with actual artifact formats is a subsequent step after schema mapping review.

## Verification

Run:

```sh
cd experiments/network_node
python -m unittest -v test_mfnf_run_evidence.py
```
