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
