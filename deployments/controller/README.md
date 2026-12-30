# Persistent controller deployment

This deployment turns an Ubuntu 24.04 host into the long-lived MatrixFlow Service Desktop controller. PostgreSQL data persists in a Docker named volume; shared files live under `/srv/matrixflow/data`; TLS Mux certificates and root-only service configuration remain on the controller. It does not enable controller failover: the database remains single-writer.

## Install the controller

Install Docker Engine with the Compose v2 plugin, then clone the repository to the required path:

```bash
sudo git clone https://github.com/pirateal/MatrixFlow.git /opt/MatrixFlow
cd /opt/MatrixFlow
sudo bash deployments/controller/install_controller.sh
sudo systemctl enable --now matrixflow-service-desktop
sudo systemctl status matrixflow-service-desktop
```

The installer generates fresh random database/operator/session/enrollment secrets only on first install. It creates a self-signed CA/server certificate with SAN `matrixflow-controller`, enables TLS Mux, and binds the host-published Mux port to `127.0.0.1:9445`. The browser desktop stays on `127.0.0.1:8080`; the controller API stays internal to the Compose network. The installer validates the final Compose configuration before installing the systemd unit.

Store the generated operator password and worker-enrollment token securely. They are in the root-only `/etc/matrixflow/service-desktop.env`; retrieve them locally with `sudo grep -E '^(MATRIXFLOW_ADMIN_PASSWORD|MATRIXFLOW_WORKER_ENROLLMENT_TOKEN)=' /etc/matrixflow/service-desktop.env`. Do not paste these values into GitHub, issue comments, or public artifacts.

Open the desktop from the controller itself at `http://127.0.0.1:8080`, or use an SSH local forward from an administrator workstation:

```bash
ssh -L 8080:127.0.0.1:8080 controller-user@YOUR-CONTROLLER
```

Then browse to `http://127.0.0.1:8080` on the administrator workstation. Do not forward port 8000 or expose it through Pinggy.

## Persistent Pinggy TCP relay

The persistent systemd tunnel is designed for a Pinggy Pro account with a reserved TCP port and persistent public endpoint. Create/reserve that TCP endpoint in the Pinggy dashboard first. Pinggy's free TCP tunnel is suitable for experiments, but it has a 60-minute timeout and allocates a new public address/port on reconnect; it is not sufficient for unattended workers that need a fixed endpoint. See [Pinggy TCP tunnels](https://pinggy.io/docs/tcp_tunnels/) and [long-running tunnels](https://pinggy.io/docs/guides/long_running_tunnels/).

Edit the root-only file created by the installer:

```bash
sudo nano /etc/matrixflow/pinggy.env
```

Set:
- `PINGGY_TOKEN`: the Pinggy Pro tunnel token.
- `PINGGY_SSH_HOST`: `pro.pinggy.io`.
- `PINGGY_REMOTE_PORT`: the reserved port used by the SSH reverse forward.
- `PINGGY_PUBLIC_HOST` and `PINGGY_PUBLIC_PORT`: the exact public TCP host and port shown for that reservation.

Prepare the SSH identity and pinned Pinggy host key:

```bash
sudo matrixflow-prepare-pinggy-tunnel
sudo cat /root/.ssh/matrixflow_pinggy_ed25519.pub
```

Register that public SSH key with Pinggy as described by its long-running tunnel setup. Then enable the tunnel:

```bash
sudo systemctl enable --now matrixflow-pinggy-tunnel
sudo systemctl status matrixflow-pinggy-tunnel
sudo journalctl -u matrixflow-pinggy-tunnel -f
```

The unit uses SSH keepalives and systemd restart-on-failure. The SSH host key is checked against Pinggy's published RSA SHA-256 fingerprint before use. The root-only SSH config contains the tunnel token; the token is not placed in the SSH command-line arguments. Only the reserved TCP Mux port is forwarded to `127.0.0.1:9445`; there is no public forwarding for PostgreSQL, FastAPI, desktop HTTP or Ollama.

The public endpoint file is written to `/etc/matrixflow/mux-endpoint.env`. Give each worker the public host/port from that file, plus the controller CA certificate.

## Enrol an Ubuntu worker

On the controller, copy the public certificate to each worker over an authenticated SSH/SCP channel:

```bash
scp /opt/MatrixFlow/experiments/service_desktop/secrets/mux/server.crt \
  worker-user@WORKER:/tmp/matrixflow-mux-ca.crt
```

On each Ubuntu x86-64 or ARM64 worker, clone the same MatrixFlow feature branch to `/opt/MatrixFlow`, then install the worker daemon:

```bash
sudo git clone --branch matrixflow-service-desktop-v1 https://github.com/pirateal/MatrixFlow.git /opt/MatrixFlow
cd /opt/MatrixFlow
sudo bash experiments/service_desktop/worker/install_worker.sh
sudo install -d -o root -g root -m 0755 /etc/matrixflow
sudo install -m 0644 /tmp/matrixflow-mux-ca.crt /etc/matrixflow/mux-ca.crt
sudo nano /etc/matrixflow/worker.env
```

Set a unique `MATRIXFLOW_WORKER_ID`, the controller's bootstrap enrollment token for first start, and the Pinggy public TCP host/port. Leave the TLS server name as `matrixflow-controller`. Set mode 0600 and start:

```bash
sudo chmod 0600 /etc/matrixflow/worker.env
sudo systemctl enable --now matrixflow-worker
sudo journalctl -u matrixflow-worker -f
```

After `WORKER_ENROLLED` and a successful heartbeat, remove `MATRIXFLOW_WORKER_ENROLLMENT_TOKEN` from `/etc/matrixflow/worker.env` and restart the worker. The generated individual worker credential is stored at `/var/lib/matrixflow-worker/worker.token` with mode 0600. Repeat with a distinct worker ID on each host.

## Qualification

The controller's Network Manager should show live Mux sessions for both workers. Use **Run full directed mesh test** to queue one source-pinned 1 MiB integrity job in each direction. Require both directions to reach `SUCCEEDED` and verify the SHA-256 evidence. Also run the host-side preflight and retain each credential-free JSON host profile to compare CPU/cache capacity before scheduling cache-sensitive work.

GitHub's independent-host workflow already proved the same transport between separate Ubuntu x86-64 and ARM64 hosted VMs. That ephemeral CI result does not automatically enroll your own machines or prove that this persistent installation has been deployed.

## Database backup

Enable the daily backup timer:

```bash
sudo systemctl enable --now matrixflow-backup.timer
systemctl list-timers matrixflow-backup.timer
```

Backups are PostgreSQL custom-format dumps under `/srv/matrixflow/backups`, with 14-day local retention and restrictive file permissions. Copy them off-host using your secure backup process. Test restore against a separate PostgreSQL instance before relying on it. This is not replication or warm-standby controller failover.

## Operations

```bash
sudo systemctl status matrixflow-service-desktop
sudo systemctl status matrixflow-pinggy-tunnel
docker compose --env-file /etc/matrixflow/service-desktop.env -f /opt/MatrixFlow/experiments/service_desktop/docker-compose.yml ps
sudo journalctl -u matrixflow-service-desktop -f
sudo journalctl -u matrixflow-pinggy-tunnel -f
```

The controller installer requires the repository at `/opt/MatrixFlow`. Upgrade by fetching the intended branch revision, then run `sudo systemctl restart matrixflow-service-desktop`; verify Compose health and worker heartbeats after each upgrade. Back up the database and data directory before upgrades.

The second controller is still a documented warm standby only. Do not run two writable copies against the same database or files. Database replication, generation fencing, lease ownership, promotion and failback remain future work.
