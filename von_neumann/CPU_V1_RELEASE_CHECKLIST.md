

## Verification refresh — 2026-12-27

- [x] Exact current branch-head CPU verification passed: [Von Neumann CPU run #583](https://github.com/pirateal/MatrixFlow/actions/runs/51859883623), source commit `6c516645441343c00170917f9db013a66ca52799`. Both `cpu-reference` and `rtl-simulation` jobs passed; RTL simulation completed successfully. This supersedes the older run reference above for current-head verification.
- [ ] Remaining v1 gates are unchanged: exhaustive remaining opcode/reserved-bit and boundary operand coverage; reviewer acceptance of ISA/architecture and physical-memory assumptions; final candidate freeze and approval. A green CI run does not close these design-review gates.
- [ ] External ready/valid memory backend remains a separate draft PR #24 and must not be assumed integrated into PR #17.
- Current CPU implementation PR: [#17](https://github.com/pirateal/MatrixFlow/pull/17) (draft). Latest exact-head workflow: [run #583](https://github.com/pirateal/MatrixFlow/actions/runs/51859883623).
