# MatrixFlow Cloud Desktop: PuTTY SSH and clipboard

This feature runs on the isolated branch `matrixflow-cloud-desktop-ssh-bridge-v1`.
It extends the existing Cloud Linux Desktop with Audio workflow; it does not
connect the desktop to the MatrixFlow worker pool.

## What the SSH bridge does

The GitHub-hosted Ubuntu runner runs OpenSSH bound to **127.0.0.1:22 only**.
A small WebSocket bridge forwards binary frames to that loopback socket through
the same HTTPS Cloudflare Quick Tunnel used by the browser desktop.

SSH itself remains end-to-end encrypted between PuTTY and OpenSSH. The WebSocket
bridge does not parse or decrypt the SSH protocol. SSH login requires the operator's Ed25519 public key, and a separate
operator-generated bearer token authenticates the WebSocket bridge. Password
login, root login, agent forwarding, X11 forwarding, tunnels and direct public
TCP port 22 are disabled.

The runner, Quick Tunnel URL and SSH host key are temporary and expire when
the GitHub Actions job ends. The bridge token remains in your GitHub Actions
secret until you rotate or remove it.

## One-time SSH key setup

On Windows, open **PuTTYgen**:

1. Select **EdDSA / Ed25519**, generate a key, and save the private key as
   `matrixflow-alex.ppk`. Protect the private key with a passphrase.
2. Copy the complete line from **Public key for pasting into OpenSSH
   authorized_keys file**. It begins with `ssh-ed25519`.
3. In GitHub, open the MatrixFlow repository settings, then **Secrets and
   variables → Actions → New repository secret**.
4. Create the secret named `MATRIXFLOW_SSH_PUBLIC_KEY` and paste only the
   public key line. Never upload or paste the private `.ppk` file.
5. In PowerShell, generate a separate random bridge token:

   ```powershell
   $bytes = New-Object byte[] 48
   $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
   $rng.GetBytes($bytes)
   $token = [Convert]::ToBase64String($bytes)
   $token
   ```

   Save the displayed value somewhere private. Create another GitHub Actions
   secret named `MATRIXFLOW_SSH_BRIDGE_TOKEN` containing that exact value.

The workflow intentionally leaves SSH disabled when this public-key secret is
missing. Both secrets are required before the SSH endpoint starts. The browser
desktop can still start and its Actions summary explains what needs configuring.

## Start the desktop and PuTTY bridge

1. Run **MatrixFlow Cloud Linux Desktop with Audio** from the
   `matrixflow-cloud-desktop-ssh-bridge-v1` branch using **Actions → Run
   workflow**.
2. Open the run's **Summary**. It contains the temporary desktop URL and, when
   SSH is enabled, the current SSH host-key fingerprint. The bridge token is
   deliberately not printed; use the private value saved when creating the
   `MATRIXFLOW_SSH_BRIDGE_TOKEN` secret.
3. Download both `ssh_bridge_client.py` and `run_matrixflow_ssh_bridge.cmd`
   from `experiments/cloud_desktop/` in this branch into the same folder.
4. Double-click `run_matrixflow_ssh_bridge.cmd`. It installs the small
   WebSocket client library and asks for the desktop URL. Paste the exact URL
   from the Actions summary.
5. Paste the value you saved for `MATRIXFLOW_SSH_BRIDGE_TOKEN` when prompted;
   input is hidden. Keep the launcher window open while PuTTY is connected.
6. In PuTTY, connect to:
   - Host Name: `127.0.0.1`
   - Port: `2222`
   - Connection type: SSH
   - Connection → Data → Auto-login username: `alex`
   - Connection → SSH → Auth → Credentials: select `matrixflow-alex.ppk`

PuTTY should see a normal SSH server. The first connection displays a host-key
fingerprint; compare it with the fingerprint printed in the Actions summary
before accepting it. Each new runner has a new host key.

The Python bridge client and PuTTY must run on the same Windows computer. The
bridge binds only to loopback and does not expose a local port to the LAN.

## Clipboard in the browser desktop

The browser uses noVNC's built-in clipboard panel. In the desktop page:

1. Open the noVNC sidebar using the small tab on the left edge of the remote
   display.
2. Open **Clipboard** in the sidebar.
3. Paste text into that panel and send it to the remote desktop. Then use
   Ctrl+V in the Linux application or terminal.
4. For terminal copying, select text and use Ctrl+Shift+C; use the noVNC
   clipboard panel to retrieve it in the browser.

The workflow installs `xclip`, `xsel` and XFCE Clipman to improve X11 clipboard
ownership and clipboard history. Browser clipboard APIs can still be restricted
by the browser; the noVNC panel is the fallback that does not depend on direct
host clipboard permission.

## Security and lifecycle

- Do not publish the bridge token or private SSH key.
- The public key and bridge token are stored as GitHub Actions secrets. The
  public key is installed only for the lifetime of that runner.
- Only the SSH key holder can authenticate as `alex`; `alex` has passwordless
  sudo on this disposable runner.
- SSH listens only on loopback. The only external SSH transport is the
  authenticated WebSocket path behind the ephemeral HTTPS Quick Tunnel.
- Never reuse this ephemeral host key as a permanent server identity.
- Work and installed packages disappear when the GitHub-hosted runner stops
  unless saved elsewhere.
