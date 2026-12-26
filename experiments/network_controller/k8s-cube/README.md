# MatrixFlow two-CPU Kubernetes cube demo

This experiment attempts a real two-node K3s cluster on two independent GitHub-hosted Linux runners.

- Alice (10.240.0.1): K3s server/control plane.
- Bob (10.240.0.2): K3s agent/worker.
- MatrixFlow MVTCP authenticated relay: carries the runner-to-runner virtual IP traffic.
- Web workload: nginx Deployment pinned to Kubernetes node `bob`.
- Service: NodePort 30080, exposed through a temporary Cloudflare Quick Tunnel.

## Run

Push this workflow and the accompanying Kubernetes manifest to `cache-aware-matrixflow-lab`, or manually dispatch **MatrixFlow Two-CPU Kubernetes Cube Demo**.

The workflow is deliberately time-bounded. GitHub-hosted runners are ephemeral, and the public trycloudflare URL only remains available while the runner tunnel is alive. The workflow prints `MATRIXFLOW_K8S_PUBLIC_URL` and writes the URL to its run rendezvous issue comment.

## Pass criteria

1. Both nodes appear Ready in the same K3s API.
2. The cube Deployment schedules on Bob.
3. The NodePort is reachable from Alice.
4. Cloudflare HTTPS URL returns the cube page.

This is an experimental proof-of-connectivity, not a persistent production Kubernetes service. A permanent public URL requires a persistent host or managed Kubernetes cluster.


## Engineering run history

- Run [#51903625828](https://github.com/pirateal/MatrixFlow/actions/runs/51903625828) reached both independent runners and authenticated both MVTCP relay agents, but failed before K3s startup. The workflow expected an interface named `mvtun0`, while the worker had requested `mvt%d` (which creates `mvt0`). This interface-name mismatch was the direct cause of the subsequent `Cannot find device "mvtun0"` errors.
- Fixed the worker to request `mvtun%d`, matching the existing Linux TUN adapter default and the Kubernetes workflow's interface name. Commit: `a7767fa0a0ee1c274a75510c7dfcb2975adbae53`.
- Updated the workflow path filter so future edits to `mvtcp_tun_worker.py` automatically rerun this integration test. Commit: `6d666b19e7db282525e604fa76e59c3484e82d67`.
- The follow-up integration run is [#51904698367](https://github.com/pirateal/MatrixFlow/actions/runs/51904698367). The interface-name fix is not considered validated until this run confirms both TUN devices exist and the two-node cluster reaches Ready.
