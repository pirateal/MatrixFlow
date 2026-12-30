

## Verification refresh — 2026-12-27

- The current documentation branch head is `b52c90e27dc7b9f130daab8e24d53069db8122ee`. The latest recorded computational-architecture execution remains [run #381](https://github.com/pirateal/MatrixFlow/actions/runs/51732926395), where `cpu-reference` and `windows-msvc-pass35` both passed on its source commit `e21737ea710a3082c93bc9961a78bd4d85dce843`. The newer documentation-only commit has not itself been validated by that run.
- The latest shared Research Factory batch remains [run #51](https://github.com/pirateal/MatrixFlow/actions/runs/51732926587), 100/100 matrix jobs successful with 372 benchmark records. The current factory branch has a newer successful run #67; see the factory handoff.
- Do not promote the Pass46/47 apply-only results as full model acceleration. The acceptance gate remains setup + apply + reconstruction + cache/temporary storage + memory traffic + held-out quality, with repeatability on a second runner.
- The multidimensional RTL prototype remains draft [PR #25](https://github.com/pirateal/MatrixFlow/pull/25). Keep symbolic control-path verification distinct from numerical FP4 datapath validation; do not integrate on workflow success alone.
- Open research issues remain: [controller protocol #7](https://github.com/pirateal/MatrixFlow/issues/7), [FP4 logic fabric #6](https://github.com/pirateal/MatrixFlow/issues/6), [DNA encoding #5](https://github.com/pirateal/MatrixFlow/issues/5), [distributed reconstruction #4](https://github.com/pirateal/MatrixFlow/issues/4), and [geometry/address transforms #3](https://github.com/pirateal/MatrixFlow/issues/3).

## Verification refresh — 2026-12-28

- Current documentation branch head is `671d08a6317447e0f2bdee8e992c773dd8ab3d37`. Latest implementation validation remains [computational architecture run #381](https://github.com/pirateal/MatrixFlow/actions/runs/51732926395): `cpu-reference` and `windows-msvc-pass35` passed on implementation commit `e21737ea710a3082c93bc9961a78bd4d85dce843`. The newer documentation-only commit has not itself had an implementation workflow run.
- Latest shared full Research Factory sweep remains [run #51](https://github.com/pirateal/MatrixFlow/actions/runs/51732926587), 100/100 jobs successful and 372 benchmark records. The dedicated factory branch has a newer [run #68](https://github.com/pirateal/MatrixFlow/actions/runs/52020895348), six of six jobs successful; these are distinct workloads and should not be conflated.
- Do not promote apply-only projection speedups as end-to-end model acceleration. Require setup + apply + reconstruction + cache/temporary storage + memory traffic + held-out quality, plus repeatability on a second runner.
- Multidimensional RTL prototype remains draft [PR #25](https://github.com/pirateal/MatrixFlow/pull/25). Keep symbolic control-path verification distinct from numerical FP4 datapath validation; require integrated benchmark against scalar/reference baselines before promotion.
- Open research issues: [controller protocol #7](https://github.com/pirateal/MatrixFlow/issues/7), [FP4 logic fabric #6](https://github.com/pirateal/MatrixFlow/issues/6), [DNA encoding #5](https://github.com/pirateal/MatrixFlow/issues/5), [distributed reconstruction #4](https://github.com/pirateal/MatrixFlow/issues/4), and [geometry/address transforms #3](https://github.com/pirateal/MatrixFlow/issues/3).

## Next acceptance actions
1. Add exact-head implementation validation for future computational code commits; do not treat documentation commits as code validation.
2. For each promising projection/lattice candidate, record deterministic baseline, output correctness, held-out quality, total runtime, peak/persistent storage and estimated/measured memory traffic.
3. Keep the discovery path separate from CPU v1 sign-off; promote only independently reproduced improvements.


## Verification refresh — 2026-12-29

- Current computational branch head: `e757dd703c5e0151814265f36afbd88f5260d70a`. No newer implementation run was found on `mf-computational-architecture` after run #381.
- Latest implementation validation remains [run #381](https://github.com/pirateal/MatrixFlow/actions/runs/51732926395), with `cpu-reference` and `windows-msvc-pass35` successful on source commit `e21737ea710a3082c93bc9961a78bd4d85dce843`. This is not validation of the current documentation branch head.
- Latest shared 100-job discovery batch remains [Research Factory run #51](https://github.com/pirateal/MatrixFlow/actions/runs/51732926587), successful 100/100. Dedicated factory branch run #68 is a separate six-worker smoke/aggregation batch.
- [PR #25](https://github.com/pirateal/MatrixFlow/pull/25) remains draft. No numerical datapath promotion until exact-output checks, deterministic scalar baseline, setup-inclusive timing, memory traffic, storage and repeatability are supplied.
- Immediate action: add an implementation-triggered exact-head workflow run when computational code changes; do not create a redundant run for documentation-only edits.


## Verification refresh — 2026-12-30

- Current branch head is `32bd341592e5`; its latest changes are documentation-only. The latest implementation validation remains [run #381](https://github.com/pirateal/MatrixFlow/actions/runs/51732926395), which passed `cpu-reference` and `windows-msvc-pass35` on implementation SHA `e21737ea`. It does not validate later implementation changes; none are present in the current branch commits since that code SHA.
- The workflow `.github/workflows/matrixflow-computational-architecture.yml` supports `workflow_dispatch` and push triggers for computational experiment source. The available GitHub connection in this run exposed read and file-write operations but no workflow-dispatch action, so no manual run was fabricated or claimed.
- Keep promotion criteria unchanged: deterministic scalar/reference output, numerical exactness or stated error bounds, setup-inclusive end-to-end runtime, reconstruction cost, memory traffic, peak and persistent storage, held-out quality and repeatability on a second runner.
- [PR #25](https://github.com/pirateal/MatrixFlow/pull/25) remains draft. Separate symbolic-control tests from numerical FP4 datapath tests; no system-level speedup claim until integrated baseline comparison exists.
- Immediate engineering task: make the next actual computational implementation change trigger the existing workflow and capture complete benchmark records. Avoid burning a runner solely to validate documentation.


## Verification refresh — 2026-12-31

- Current branch head is `6ef03e30` (documentation update). The latest implementation validation remains [run #381](https://github.com/pirateal/MatrixFlow/actions/runs/51732926395), which passed `cpu-reference` and `windows-msvc-pass35` on implementation SHA `e21737ea`. No newer implementation commit or run was found on this branch.
- [x] The discovery protocol remains active: compare deterministic scalar/reference outputs, report correctness/error bounds, include setup and reconstruction in runtime, measure memory traffic and peak/persistent storage, and require held-out quality plus second-runner repeatability.
- [ ] Do not call apply-only projection gains end-to-end acceleration. [PR #25](https://github.com/pirateal/MatrixFlow/pull/25) remains a draft prototype; symbolic control and numerical FP4 datapath acceptance must remain separate.
- [ ] GitHub workflow supports `workflow_dispatch`, but the connected GitHub actions exposed in this run did not provide a dispatch operation. The next implementation push should trigger validation; no manual run is claimed.
