

## Verification refresh — 2026-12-27

- The current documentation branch head is `b52c90e27dc7b9f130daab8e24d53069db8122ee`. The latest recorded computational-architecture execution remains [run #381](https://github.com/pirateal/MatrixFlow/actions/runs/51732926395), where `cpu-reference` and `windows-msvc-pass35` both passed on its source commit `e21737ea710a3082c93bc9961a78bd4d85dce843`. The newer documentation-only commit has not itself been validated by that run.
- The latest shared Research Factory batch remains [run #51](https://github.com/pirateal/MatrixFlow/actions/runs/51732926587), 100/100 matrix jobs successful with 372 benchmark records. The current factory branch has a newer successful run #67; see the factory handoff.
- Do not promote the Pass46/47 apply-only results as full model acceleration. The acceptance gate remains setup + apply + reconstruction + cache/temporary storage + memory traffic + held-out quality, with repeatability on a second runner.
- The multidimensional RTL prototype remains draft [PR #25](https://github.com/pirateal/MatrixFlow/pull/25). Keep symbolic control-path verification distinct from numerical FP4 datapath validation; do not integrate on workflow success alone.
- Open research issues remain: [controller protocol #7](https://github.com/pirateal/MatrixFlow/issues/7), [FP4 logic fabric #6](https://github.com/pirateal/MatrixFlow/issues/6), [DNA encoding #5](https://github.com/pirateal/MatrixFlow/issues/5), [distributed reconstruction #4](https://github.com/pirateal/MatrixFlow/issues/4), and [geometry/address transforms #3](https://github.com/pirateal/MatrixFlow/issues/3).
