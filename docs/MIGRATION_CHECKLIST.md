# Migration Checklist — MatrixFlow Runner Fabric

This branch is a standalone project tree inside `pirateal/MatrixFlow`, not yet a separate GitHub repository. The connected GitHub integration can create branches and commit files, but it does not expose repository creation.

## Create the destination repository

Create an empty repository under the `pirateal` account named **MatrixFlow-Runner-Fabric**. Choose the intended visibility and enable GitHub Actions. Do not initialize it with an extra README, license or .gitignore because this branch already has a complete project root.

## Move this project tree

The source project is the `runner-platform` branch of `pirateal/MatrixFlow`. Its root is already the extracted project, not the full MatrixFlow source tree. Push that branch's tree as the new repository's default branch (normally named `main`). Retain the MatrixFlow repository and its `main` branch independently.

The extraction is a source snapshot across several MatrixFlow development branches. It preserves the project files and workflows but does not reproduce every original feature-branch commit history.

## Activate Actions

GitHub requires a `workflow_dispatch` workflow file to exist on the destination repository's default branch before it can receive manual dispatch events. Once this tree is the destination default branch, the workflow catalogue should become available under Actions.

Before running:
1. Confirm Actions are enabled.
2. Review repository Actions permissions and keep each workflow's declared token permissions minimal.
3. Add `MF_RELAY_URL` and `MF_RELAY_TOKEN` only if deploying the Cloudflare Durable Object relay.
4. For the Ollama browser chat only, add `CLOUDFLARE_TUNNEL_TOKEN` and `CHAT_ACCESS_PASSWORD` as repository Actions secrets. Configure the tunnel hostname to route to port 8080 and add Cloudflare Access as an additional identity gate.
5. Do not add any VNC, tunnel or relay test passwords to source files.
6. Start with protocol tests and small payloads before multi-worker load tests.

## Normalize triggers

Some imported workflows retain `push.branches` filters referring to their original MatrixFlow feature branches. Change those filters to the destination branch name when push-triggered testing is desired. The ODC and VIC workflows' explicit old checkout refs have already been removed; they now use the triggering ref.

## First validation sequence

1. Run `matrixflow-tcp-protocol-tests.yml`.
2. Run `matrixflow-virtual-circuit.yml`.
3. Run `open-distributed-computer.yml`.
4. Run two-/eight-worker TCP fabric tests with the relay transport explicitly identified.
5. Run the GitHub-native two-worker artifact exchange.
6. Revisit the four-worker all-to-all artifact tests only after inspecting their previous jobless failures.
7. Run hardware discovery and classify all device results before attempting RDMA.
8. Run Petals and remote media tests independently from transport qualification.

## Do not overstate test results

Direct TCP, relayed TCP, HTTPS relay, GitHub Artifact exchange, local RDMA readiness and end-to-end RDMA WRITE are separate result classes. Successful communication does not itself prove distributed-compute speedup. Use the acceptance rules in [VALIDATION_STATUS.md](VALIDATION_STATUS.md) and [TRANSPORTS_AND_NETWORKING.md](TRANSPORTS_AND_NETWORKING.md).
