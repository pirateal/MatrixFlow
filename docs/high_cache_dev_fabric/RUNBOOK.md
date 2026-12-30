# High-Cache Development Fabric — operator runbook

## Launch

Push a change under `experiments/cache_fabric/`, `experiments/mf_drp/`, `experiments/mf_drp_graph/` or `docs/high_cache_dev_fabric/` to branch `matrixflow-high-cache-dev-fabric-v1`. The workflow also declares `workflow_dispatch` for manual launch from GitHub Actions.

## Read the result

Open the [High-Cache Development Fabric workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-high-cache-dev-fabric.yml). Each candidate artifact contains:
- `lscpu.txt` and `cpuinfo.txt`: host identity and visible CPU details;
- `cache-probe.csv`: unique cache topology, working-set throughput and dependent-load latency;
- `candidate.txt`: parsed L3 capacity and qualification flags;
- MF-DRP / graph self-test output and FP4 graph checksum.

The coordinator uploads `matrixflow-high-cache-acquisition-report`, including the candidate ranking and qualification summary.

## Interpretation

- `four_worker_target=PASS` means at least four sampled candidate allocations reported 256 MiB or more of unique L3.
- `four_preferred_node_target=PASS` means at least four sampled allocations reported 480 MiB or more.
- `fp4_graph_checksum_consensus=PASS` means every candidate that produced a report produced the same deterministic graph result.
- Candidate artifacts are completed-job evidence, not live worker endpoints. They do not prove simultaneous availability, peer connectivity, or persistent capacity.

## Next engineering step

Once hardware acquisition is repeatable, build Phase 2 as a separate workflow that keeps four selected jobs alive simultaneously and tests the existing authenticated internal transport. Do not expose the coordinator externally until authentication, reconnect, failover and audit behaviour have passed.


## Primary and backup pools

The standard target is four exact 6975P-C / 480 MiB L3 primary workers plus four separately acquired backup workers. Run the [backup acquisition workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-high-cache-backup-acquire.yml) independently and require its own coordinator PASS, four distinct runner IDs and positive common overlap. Do not merge evidence from two runs to claim one simultaneous eight-worker cohort.

GitHub-hosted workers are ephemeral and are released when their jobs finish. To run the networked fabric, a later eight-worker live workflow must reacquire and hold all eight workers together while MatrixFlow networking and cache-resident workloads execute. The separate 4+4 acquisition runs are qualification evidence, not persistent reservations.
