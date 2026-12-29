# Persistent controller deployment

This deployment targets a persistent Ubuntu controller host. It keeps PostgreSQL in a Docker named volume and mounts controller-owned shared storage at `/srv/matrixflow/data`.

## Install

Clone the repository to `/opt/MatrixFlow`, then run:

```bash
cd /opt/MatrixFlow
sudo bash deployments/controller/install_controller.sh
sudo nano /etc/matrixflow/service-desktop.env
```

Replace every placeholder with unique values. Keep the file root-readable only. Confirm `MATRIXFLOW_DATA_DIR=/srv/matrixflow/data`.

Start the controller:

```bash
sudo systemctl enable --now matrixflow-service-desktop
sudo systemctl status matrixflow-service-desktop
```

The stack starts PostgreSQL, FastAPI and the browser gateway. The browser gateway binds only to `127.0.0.1:8080`; external access is configured separately using the named Cloudflare Tunnel and Access policy in [the Cloudflare guide](../cloudflare/README.md).

## Database backup

Install and enable the daily backup timer:

```bash
sudo systemctl enable --now matrixflow-backup.timer
systemctl list-timers matrixflow-backup.timer
```

Backups are PostgreSQL custom-format dumps under `/srv/matrixflow/backups`, with 14-day local retention. They are mode-restricted. Copy backups off-host using the operator's existing secure backup process; local backups alone do not protect against host/storage loss.

To create a manual backup:

```bash
sudo systemctl start matrixflow-backup.service
```

Restore must be tested on a separate PostgreSQL instance before a production recovery. The backup timer is not a replication or warm-standby implementation.

## Warm standby

The second controller remains a documented warm standby only. Do not run a second writable copy of this Compose stack against the same database or storage. Database replication, generation fencing, lease ownership, promotion and failback must be implemented and tested before automatic controller failover is enabled.
