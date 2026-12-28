

## Verification refresh — 2026-12-27

- [x] Exact current branch-head CPU verification passed: [Von Neumann CPU run #583](https://github.com/pirateal/MatrixFlow/actions/runs/51859883623), source commit `6c516645441343c00170917f9db013a66ca52799`. Both `cpu-reference` and `rtl-simulation` jobs passed; RTL simulation completed successfully. This supersedes the older run reference above for current-head verification.
- [ ] Remaining v1 gates are unchanged: exhaustive remaining opcode/reserved-bit and boundary operand coverage; reviewer acceptance of ISA/architecture and physical-memory assumptions; final candidate freeze and approval. A green CI run does not close these design-review gates.
- [ ] External ready/valid memory backend remains a separate draft PR #24 and must not be assumed integrated into PR #17.
- Current CPU implementation PR: [#17](https://github.com/pirateal/MatrixFlow/pull/17) (draft). Latest exact-head workflow: [run #583](https://github.com/pirateal/MatrixFlow/actions/runs/51859883623).

## Verification refresh — 2026-12-28

- [x] Exact current branch-head CPU verification passed: [Von Neumann CPU run #584](https://github.com/pirateal/MatrixFlow/actions/runs/52020883514), source commit `bf28dbc9035341e1485a5a1a1cfd651893e24dcb`. Both `cpu-reference` and `rtl-simulation` jobs passed.
- [x] Run #584 uploaded `full-cpu-mapping-report` and `controller-layout-mapping-report`; artifacts are available from the workflow page. This is successful RTL/reference and mapping validation, not physical FPGA or silicon sign-off.
- [ ] Remaining v1 gates: exhaustive remaining opcode/reserved-bit and boundary operand coverage; reviewer acceptance of ISA/architecture and physical-memory assumptions; final candidate freeze and approval.
- [ ] External ready/valid memory backend remains a separate draft PR #24. Its own documented merged-candidate tests are positive, but it is not integrated into PR #17's branch head and still lacks target-specific SRAM/BRAM adaptation and FPGA validation.
- Current CPU implementation PR: [#17](https://github.com/pirateal/MatrixFlow/pull/17) (draft). Latest exact-head workflow: [run #584](https://github.com/pirateal/MatrixFlow/actions/runs/52020883514).

## Integration note
The CPU is a functional synchronous 16-bit RTL candidate. Do not describe it as a completed physical processor or clockless MatrixFlow implementation. The remaining gate is engineering review and integration, not simply another green simulation.


## Verification refresh — 2026-12-29

- [x] Exact current CPU branch-head `e2ccc325c24c61a69e195c0b793a73a806fb1e57` passed [Von Neumann CPU run #585](https://github.com/pirateal/MatrixFlow/actions/runs/52183124475): `cpu-reference` and `rtl-simulation` both succeeded. RTL simulation completed 2026-12-27 22:50:51 UTC.
- [x] Run #585 uploaded `full-cpu-mapping-report` and `controller-layout-mapping-report` (not expired at inspection).
- [ ] CPU PR [#17](https://github.com/pirateal/MatrixFlow/pull/17) remains draft at this exact branch head. No reviewer approvals or inline review comments were present in the PR metadata inspected on 2026-12-29.
- [ ] Remaining acceptance gates: exhaustive opcode/reserved-bit and boundary operand coverage; independent ISA/hazard review; explicit physical-memory contract and target backend integration; final freeze and human approval. A successful RTL simulation and mapping report are not silicon/FPGA sign-off.
- [ ] External ready/valid memory backend [PR #24](https://github.com/pirateal/MatrixFlow/pull/24) remains separate and draft; do not claim it is integrated into PR #17.
