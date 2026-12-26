# MatrixFlow Desktop — Private SSH Access

## Design

The desktop runner is an ephemeral GitHub-hosted Ubuntu machine. SSH access is provided over a private Tailscale network, not by exposing TCP port 22 to the public internet.

The desktop workflow now checks for the `TAILSCALE_AUTHKEY` repository secret and, when present, uses `tailscale/github-action@v4` with Tailscale SSH enabled. The runner joins as an ephemeral tailnet device and is removed from the tailnet when its GitHub Actions job ends. Without the secret, the desktop still starts normally but the SSH steps are skipped. The `alex` account is the intended login user and has passwordless sudo only inside that ephemeral runner.

This is separate from the browser-based noVNC/Cloudflare desktop connection.

## One-time Tailscale setup

1. Sign in to [Tailscale](https://login.tailscale.com/).
2. In the Access Controls policy, create the tag `tag:matrixflow-ci` and allow your tailnet administrators to own it.
3. Add rules equivalent to the following to your existing policy. Merge these entries with existing policy; do not replace other access rules.

```json
{
  "tagOwners": {
    "tag:matrixflow-ci": ["autogroup:admin"]
  },
  "acls": [
    {
      "action": "accept",
      "src": ["autogroup:member"],
      "dst": ["tag:matrixflow-ci:22"]
    }
  ],
  "ssh": [
    {
      "action": "accept",
      "src": ["autogroup:member"],
      "dst": ["tag:matrixflow-ci"],
      "users": ["alex"]
    }
  ]
}
```

The example grants SSH to members of your tailnet. For a multi-user tailnet, narrow `src` to your own Tailscale user identity instead of `autogroup:member`.

4. Create an authentication key in [Tailscale Keys](https://login.tailscale.com/admin/settings/keys). Use the `tag:matrixflow-ci` tag and enable **Reusable** and **Ephemeral**. Enable pre-approval if your tailnet requires device approval.
5. In [MatrixFlow GitHub Actions secrets](https://github.com/pirateal/MatrixFlow/settings/secrets/actions), create a repository secret named `TAILSCALE_AUTHKEY` and paste the key value there.

**Never paste the auth key into chat, a workflow log, or a committed file.** Store it only as the encrypted GitHub Actions secret.



## Important: enabling SSH on the next desktop run

The workflow checks `TAILSCALE_AUTHKEY` once, near the beginning of startup. If that secret is missing, the desktop still starts, but the Tailscale join and SSH connection steps are skipped. Adding the secret while a desktop is already running does **not** enable SSH in that existing run.

After saving the secret:

1. Let the current desktop finish its **Save tape & shut down** process. Do not cancel a run while it is creating or uploading a TapeDrive backup.
2. Open **Actions → MatrixFlow Persistent Linux Desktop → Run workflow** and start a fresh run.
3. In the new run, confirm that **Join private Tailscale network and enable SSH** and **Publish private SSH connection details** both complete successfully. The workflow summary will show the hostname and private Tailscale IP.
4. On Windows, confirm the Tailscale client is signed in to the same tailnet, then connect using the hostname shown in the summary:

   ```powershell
   tailscale status
   tailscale ssh alex@matrixflow-desktop-RUN_ID
   ```

If the workflow reports that SSH is not enabled, check the secret name exactly (`TAILSCALE_AUTHKEY`), the key's `tag:matrixflow-ci` assignment, and the tailnet's device-approval and SSH access policy. Never print the key in logs or paste it into chat.

## Connecting from Windows

Install and sign in to the [Tailscale client](https://tailscale.com/download) using the same tailnet identity. When the workflow summary shows the runner hostname, open PowerShell or Windows Terminal and run:

```powershell
tailscale ssh alex@matrixflow-desktop-RUN_ID
```

Replace `RUN_ID` with the run identifier shown by the workflow. The desktop runner is available only while that GitHub Actions job is running. Its Tailscale device is ephemeral and disappears when the job ends.

## Access boundaries

- No public SSH port is opened.
- Tailscale identity and tailnet SSH policy control who can connect.
- The SSH user is `alex`; use `sudo` for administrator tasks.
- The runner is temporary. Files that must survive shutdown need to be saved in the MatrixFlow TapeDrive backup.
- ChatGPT's connected GitHub tools can edit repository files, trigger/inspect workflows and review logs, but do not provide a general-purpose SSH client. The user can run terminal commands over SSH and share the output for collaborative troubleshooting.
