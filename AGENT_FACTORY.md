# MatrixFlow Agent Factory

## Purpose

Coordinate repeatable research and engineering tasks without confusing automated test workers with autonomous software-development agents.

## Current v2 execution model

1. **Shared validation gate:** run the common test suite once.
2. **Parallel experiment workers:** each worker runs one named experiment and emits one JSON report.
3. **Report validation:** reject malformed, mismatched, or non-passing worker reports.
4. **Aggregation:** require the complete expected worker set and publish one combined report.
5. **Review:** results are evidence for the next engineering task; they do not authorize automatic merges.

The v2 workflow removes the previous duplication where every experiment worker reran the full common test suite. It also gives each worker a bounded timeout, limits parallelism, caches Python dependencies, and checks the report set before aggregation.

## Agent task protocol

A future AI coding agent should receive one bounded task with:

- a specific objective and measurable acceptance criteria;
- the exact branch and files it may change;
- relevant tests and benchmark commands;
- a requirement to preserve existing tests and report failures honestly;
- an isolated task branch and a pull request for review;
- a concise handoff containing changed files, commit, test evidence, benchmark evidence, limitations, and next suggested task.

Agents must not push directly to protected/mainline branches, force-push, delete branches, merge their own work, weaken tests to obtain a pass, or claim performance improvements without a same-run baseline and reproducible measurements.

## Important capability boundary

The GitHub Actions workers in this repository are deterministic experiment runners. They execute the research code and validate results; they do **not** independently reason, write new code, or delegate tasks to other AI agents. A true AI coding-agent layer requires an explicitly configured provider/runtime and credentials (for example, a repository-approved GitHub Copilot coding-agent workflow or a separately hosted agent service). No provider credentials are assumed or embedded here.

Until that layer is configured, the factory can continuously test and report, while engineering tasks are prepared as reviewable issues/PRs rather than pretending that test jobs are autonomous developers.

## Next expansion stages

- Add an issue-backed task queue with explicit owner, scope, and acceptance tests.
- Add a provider-backed agent adapter only after secrets, permissions, budget limits, and sandbox boundaries are configured.
- Add independent reviewer jobs and cross-agent result comparison.
- Promote only reproducible, independently verified changes through pull requests.
