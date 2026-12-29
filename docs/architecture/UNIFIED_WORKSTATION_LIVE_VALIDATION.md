# Unified Workstation — Live Deployment Validation

**Status: PASS — live deployment used and accepted by the user**

## Acceptance result

The MatrixFlow Unified Workstation was launched on a live GitHub-hosted Ubuntu runner. The user opened the published web interface, used the workstation for a period of hands-on testing, and explicitly confirmed that it worked well.

This is a user-observed end-to-end acceptance result. It is stronger than a workflow-only smoke test: the dashboard and exposed workstation features were actually opened and exercised in a browser by the user.

## Deployment record

- Repository: `pirateal/MatrixFlow`
- Branch: `matrixflow-unified-workstation-v1`
- Live deployment workflow run: [#52574379447](https://github.com/pirateal/MatrixFlow/actions/runs/52574379447)
- Tested source revision: `956f18f8db1437a9f622608ada4b1b934b441681`
- Runtime: GitHub-hosted Ubuntu runner
- Public ingress: temporary authenticated HTTPS tunnels
- Session lifetime: bounded by the hosted runner keepalive and free tunnel provider lifetime

## Verified deployment stages

The live workflow reported success for:

1. Ubuntu desktop, Code-server and Ollama startup.
2. Download and availability of `qwen3:4b` and `qwen2.5-coder:3b`.
3. Workstation API startup and model discovery.
4. Authenticated Nginx reverse proxies for the dashboard, desktop and editor.
5. External HTTPS endpoint checks, including independent DNS-over-HTTPS resolver checks.
6. Encrypted access handoff artifact upload.
7. Runner keepalive after endpoint qualification.

The user subsequently accessed the live dashboard and tested the features, then confirmed: **“This worked good and I used it for a little bit testing all the features. This worked good.”**

## Important implementation fix discovered during deployment

The Code-server container's port 8443 serves HTTP inside the deployment network. Configuring Nginx to proxy to it using HTTPS caused an upstream TLS handshake failure (502 / wrong version number). The upstream proxy was corrected to HTTP:

```nginx
proxy_pass http://127.0.0.1:8443;
```

This resolved the Code-server proxy failure. Keep the distinction clear: the public ingress is HTTPS, while this internal Code-server upstream is HTTP.

## Security and access handling

- Public endpoints were gated by Nginx HTTP Basic Authentication.
- A randomly generated session password was used for the live session.
- The handoff artifact encrypted the credential for the user's private key; the private key was not committed to the repository.
- Do not store the live password, private key, or temporary tunnel URLs in project documentation.
- The live runner did not receive a permanent service identity or durable host storage.
- The workstation's local API remains loopback-oriented; do not expose it directly as an unauthenticated public endpoint.

## What this proves

- The unified workstation can start on a clean hosted Ubuntu runner.
- The dashboard, Linux desktop and browser IDE can be reached through separate authenticated HTTPS ingress endpoints.
- Ollama can be started and models made available in the runner environment.
- The user successfully accessed and exercised the deployed interface.

## What this does not prove

- A permanent always-on host or stable public hostname.
- Durable state after the GitHub-hosted runner is destroyed.
- Automatic service migration or warm-standby failover.
- That the public tunnel is the private MatrixFlow worker overlay.
- Production-grade multi-user identity, long-term credential management or internet-scale security review.

The hosted runner and free tunnel are temporary demonstration infrastructure. For persistent use, move the same tested services to an owner-controlled host, attach durable storage, and use a stable authenticated ingress. Keep public browser ingress separate from MatrixFlow's private internal routing and packet-switching network.

## Regression baseline

The earlier workstation regression and eight-worker validation passed in [workflow run #52573408851](https://github.com/pirateal/MatrixFlow/actions/runs/52573408851). The live deployment acceptance in run #52574379447 adds a separate end-to-end deployment milestone.

## Project decision

Treat the unified workstation's first live hosted deployment as **working and user-accepted**. Preserve this implementation and its deployment workflow as the known-good baseline. Future changes should be incremental and should rerun the regression suite and live deployment checks. Do not restart this work from scratch or describe the workstation as untested.
