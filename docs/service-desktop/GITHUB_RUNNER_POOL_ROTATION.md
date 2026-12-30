# MatrixFlow GitHub Runner Pool and Rotation

Status: first executable pool lifecycle prototype; hosted-runner cohort test added.

## Objective

Combine actual GitHub-hosted runner acquisition with hardware qualification,
cache-aware pool placement, health tracking, safe drain and replacement. The
GitHub Actions matrix is the acquisition mechanism: each matrix job receives a
separate hosted VM. The workflow below acquires four independent VMs (two
Ubuntu x86-64 and two Ubuntu ARM64), records their profiles and verifies the
cohort from a separate aggregation job.

## Implemented in this milestone

- `controller/runner_pool.py`: thread-safe pool lifecycle model.
- Admission checks architecture, CPU count, RAM and profile validity.
- Health tracking expires workers whose heartbeat exceeds the configured TTL.
- Placement prefers larger L3 cache, then measured benchmark score, then lower
  network RTT; an architecture constraint can be requested.
- Rotation requires a healthy replacement of the same architecture.
- A worker enters DRAINING before retirement; active jobs must finish first.
- Minimum healthy pool capacity is enforced before draining.
- Unit tests cover admission, duplicate identities, architecture-aware
  placement, cache-first selection, stale workers, replacement health,
  in-flight job draining and retirement.

## Real runner acquisition test

Workflow: `.github/workflows/matrixflow-runner-pool-rotation.yml`.

The four acquisition matrix jobs run on distinct GitHub-hosted VMs. Each
captures architecture, CPU count, memory, visible L3 cache and run identity.
A separate aggregation job downloads the four profiles and verifies unique
worker IDs plus x86-64 and ARM64 coverage.

This is a real acquisition/qualification test of ephemeral GitHub-hosted
runners, not a claim that the VMs remain allocated after the workflow ends.

## Rotation semantics

The pool refuses to retire a worker until a same-architecture replacement is
healthy and the retiring worker has no active jobs. A production scheduler
must first stop new assignments to a DRAINING worker, wait for or checkpoint
its tasks, transfer durable results, then retire it. The 30-minute cadence is
a target policy, not a fixed assumption in the pool primitive.

## Important limitations

- The pool implementation in this milestone is in-process and is not a
  cross-runner durable registry.
- Workflow artifacts prove cohort acquisition and transfer profiles between
  jobs; they are not a live heartbeat or transactional coordination database.
- The pool unit tests simulate replacement and drain deterministically. They
  do not yet kill a real worker during a live job and prove job replay.
- GitHub-hosted runners are finite-lived. This workflow acquires fresh runners
  for each run; it does not keep a continuously allocated warm pool between
  workflow runs.
- Production requires a durable, linearizable shared state backend, an
  acquisition/rotation controller that launches successor workflows before
  current jobs expire, and end-to-end interruption/recovery tests.

## Next acceptance gate

1. Implement durable shared worker registry and lease state.
2. Add controller-driven cohort launch and overlap/rotation policy.
3. Run a multi-runner test that interrupts one worker during a leased job.
4. Verify replacement admission, task recovery, result integrity and safe
   retirement of the old worker.
5. Only then label automatic continuous rotation as qualified.
