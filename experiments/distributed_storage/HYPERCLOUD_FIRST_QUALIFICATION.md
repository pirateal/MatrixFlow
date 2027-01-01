# Hypercloud first live qualification trigger

This file records the first staged Hypercloud qualification run.

The existing eight-worker MatrixFlow storage swarm is being used as the first live
inter-worker and replicated-storage test while the broader Hypercloud compute
benchmark is prepared. It exercises the authenticated reverse-link/MuxTunnel
controller, eight independently provisioned Ubuntu x86-64/ARM64 workers, storage
replication, replica-only retrieval, and worker-loss promotion.

Important persistence boundary:
- Worker-local BlobStore data and replicas survive an individual worker loss only
  while a replica remains alive.
- GitHub-hosted runner disks disappear when the workflow cohort ends.
- The S3-compatible object archive is implemented, but a real bucket must be
  configured and explicitly enabled to preserve blobs across complete cohort loss.
- GitHub Actions artifacts are retained workflow outputs, not a mounted persistent
  volume or the Hypercloud storage backend.

This is a staged storage/network qualification, not yet the compute throughput
benchmark. The compute phase must add bounded allowlisted worker capabilities
and compare identical workloads at 1, 2, 4 and 8 workers.
