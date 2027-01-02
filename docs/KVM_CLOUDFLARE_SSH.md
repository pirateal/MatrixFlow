# MatrixFlow KVM SSH via Cloudflare Tunnel

This isolated workflow boots one Ubuntu 24.04 KVM guest on a GitHub-hosted Ubuntu runner, forwards host loopback TCP port 2222 to guest SSH port 22, and attaches a remotely managed Cloudflare Tunnel.

## Required GitHub Actions secrets

Add these under **Settings → Secrets and variables → Actions → Repository secrets**:

| Secret | Value |
|---|---|
| `MF_CLOUDFLARE_TUNNEL_TOKEN` | The token of a remotely-managed Cloudflare Tunnel. Treat it as a password. |
| `MF_CLOUDFLARE_SSH_HOSTNAME` | The full hostname configured for SSH, e.g. `matrixflow-ssh.example.com`. |
| `MF_KVM_SSH_PUBLIC_KEY` | The user's SSH public key (one-line `ssh-ed25519 ...` value). Keep the private key on the client machine. |

Never commit or paste the tunnel token or private SSH key into the repository or chat.

## Cloudflare dashboard route

Before starting the workflow, open **Cloudflare Zero Trust → Networks → Tunnels**, select the tunnel whose token was supplied above, and add a **Published application** route:

- Hostname: the exact value of `MF_CLOUDFLARE_SSH_HOSTNAME`
- Service type: SSH
- Service URL: `localhost:2222`

Add a Cloudflare Access self-hosted application/policy for that hostname and restrict it to the intended identity. Do not create a public, unauthenticated SSH policy.

The workflow runner is the tunnel connector, so the route must target its loopback port 2222. This is a temporary test endpoint: GitHub-hosted runners are ephemeral and the guest/tunnel stop when the job ends (or after the workflow's 40-minute test window).

## Start and connect

Pushing the workflow to branch `matrixflow-kvm-cloudflare-ssh-v1` starts the test. The run checks that the guest SSH port is listening and that cloudflared has at least one healthy edge connection.

On the client computer, install `cloudflared` and add this to SSH config (replace the hostname):

```sshconfig
Host matrixflow-kvm
    HostName matrixflow-ssh.example.com
    User ubuntu
    ProxyCommand cloudflared access ssh --hostname %h
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
```

Connect with:

```sh
ssh matrixflow-kvm
```

Cloudflare Access authentication is performed by the client-side `cloudflared` command. The SSH private key corresponding to `MF_KVM_SSH_PUBLIC_KEY` must be present at the configured `IdentityFile` path.

## Evidence and limitations

The workflow does not claim external SSH success merely because the tunnel connector is online. A complete qualification requires the user to connect through Cloudflare Access and complete SSH authentication while the workflow is still running. The GitHub-hosted runner is temporary; it is not a persistent KVM host.
