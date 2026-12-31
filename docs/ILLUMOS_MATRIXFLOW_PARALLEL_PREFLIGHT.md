# MatrixFlow illumos Parallel Stage Preflight

Status: runner jobs initiated; results are reference baselines only
Branch: embodied-live-url-auth

## Why these jobs are separate

The initial OpenIndiana job is responsible for proving that the guest boots. The additional workflow starts independent GitHub-hosted runner jobs so portable worker compatibility and Linux reference behaviour can be measured in parallel instead of waiting behind that boot attempt.

These jobs do **not** claim to test Solaris/illumos features. Linux equivalents are explicitly labelled as reference baselines:

| Runner lane | Work started | What it does not prove |
|---|---|---|
| Ubuntu x86-64 + ARM64 | Strict C11/POSIX probe build and execution | Native illumos ABI compatibility |
| Ubuntu x86-64 | OpenZFS file-backed pool, dataset, snapshot, clone and send/receive attempt | OpenIndiana/illumos ZFS behaviour; runner kernel may prevent module loading |
| Ubuntu x86-64 | BPFTrace bounded tracing probe | DTrace compatibility or probe semantics |
| Ubuntu x86-64 | Repeated worker lifecycle/health invocation | SMF manifests, dependencies or restarter behaviour |
| Ubuntu x86-64 | Linux namespace and cgroup visibility | Zones, Crossbow/VNIC, IPMP or illumos RBAC |

Each lane uploads an evidence artifact and reports unavailable runner capabilities as skipped/unavailable rather than converting them into false passes.

## Next guest-dependent stages

Once the OpenIndiana boot/console path is confirmed and a repeatable guest provisioning method is available, run the actual guest-side experiments: illumos `zpool`/`zfs`, DTrace, SMF manifests, Zones/resource controls, IPADM/`dladm`/IPMP, RBAC and MDB. The MatrixFlow guest worker must use the existing authenticated networking and routing fabric; do not create a second network.

No changes to `main`; no merges are performed by these workflows.
