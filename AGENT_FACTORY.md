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


## Starting GitHub Copilot coding agent

The repository includes `.github/workflows/start-matrixflow-copilot-agent.yml`, a manual assignment bridge. It calls GitHub's documented issue-assignment REST API using the `copilot-swe-agent[bot]` identity and an `agent_assignment` payload. It does not put a token in the workflow source.

### One-time owner setup

1. Confirm GitHub Copilot coding agent is available on the account (GitHub documents it for paid Copilot plans) and is enabled for this repository.
2. Create a **user-to-server** credential for the repository owner. A fine-grained personal access token should have metadata read access and the repository permissions required by GitHub's Copilot assignment API: Actions, Contents, Issues, and Pull Requests read/write. A GitHub App user-to-server token is also supported. An installation token / ordinary Actions `GITHUB_TOKEN` is not supported for the Copilot agent tasks API.
3. In repository Settings → Secrets and variables → Actions, add a repository secret named `COPILOT_ASSIGNMENT_TOKEN`. Paste the token into GitHub's secret field only; never put it in an issue, commit, workflow input, or ChatGPT message.
4. After this workflow is merged into the repository's default branch, open Actions → **Start MatrixFlow Copilot Coding Agent** → Run workflow. Supply the issue number (for the initial integration task, `14`).

The workflow verifies the secret is present, validates the issue number, requests the assignment with a dedicated base branch of `main`, and confirms the returned assignee is `copilot-swe-agent[bot]`. It fails with a clear message if GitHub rejects the request. It does not create secrets, change repository settings, merge pull requests, or grant write access to the research workers.

### Why the bridge is needed

The connected GitHub app used for repository inspection and ordinary issue operations is not a user-to-server Copilot credential. A direct attempt to add the Copilot bot through that connection returned HTTP 403. GitHub's documented API requires a user-to-server token for starting Copilot agent work. The bridge keeps that credential in GitHub Actions secrets and avoids exposing it to the model or repository source.

Official setup reference: [Using Copilot cloud agent via the API](https://docs.github.com/en/copilot/how-tos/use-copilot-agents/cloud-agent/use-cloud-agent-via-the-api).
