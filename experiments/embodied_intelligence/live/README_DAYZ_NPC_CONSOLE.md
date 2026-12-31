# MatrixFlow DayZ NPC Console

A small Windows PyQt6 front end for the URL-auth embodied-intelligence observer.

## What it does

- Accepts a temporary WSS hostname plus the private session path.
- Selects a visible DayZ/game window.
- Starts `windows_observer_path.py` and shows relay/perception output.
- Provides optional, manually clicked local WASD taps. These are disabled by default.
- Does not inject into the game, read process memory, automate anti-cheat, or accept remote keyboard commands.

The GitHub workers provide YOLOv8n object detection and screen-space spatial descriptions. They do not yet understand DayZ-specific assets or autonomously plan movement. The WASD pad is a local input-path smoke test, not AI control.

## One-time secure setup

1. On Windows, generate a private token in Command Prompt:
   ```bat
   py -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
2. Copy the generated 43-character value. Keep it private; do not post it in issues, commits, chat, screenshots, or logs.
3. In the public MatrixFlow repository, open **Settings → Secrets and variables → Actions → New repository secret**.
4. Name the secret exactly `MF_EI_PATH` and paste the token as its value. Save it.
5. The same token stays on your PC for the local connection. If lost, generate a new one and update the repository secret.

## Launch the live session

1. Open the repository's **Actions** tab.
2. Select **MatrixFlow Embodied Intelligence Live Browser Trial (URL-auth)**.
3. In the branch selector, choose `embodied-live-url-auth` (do not merge PR #540).
4. Click **Run workflow**.
5. Wait until the coordinator reports the relay ready and the vision/spatial jobs are running.
6. Open the run's `mf-ei-bootstrap` artifact and read `endpoint.txt`. It contains only the public temporary hostname, for example `wss://example.trycloudflare.com`.
7. In the Windows console's endpoint field, enter the hostname followed by a slash and your private token: `wss://example.trycloudflare.com/YOUR_PRIVATE_TOKEN`.
8. Select the DayZ window and click **Connect + observe**.
9. Confirm the console reports `relay connected`, then `remote perception responding`.
10. Cancel the Actions run when finished. The temporary hostname and relay stop working when the run ends.

## Security notes

- The public artifact contains only the temporary hostname; it does not contain the private path token.
- The token is supplied to the coordinator and worker jobs through the GitHub Actions secret `MF_EI_PATH`. GitHub masks the secret in logs, but never deliberately print it.
- The full WSS endpoint is a bearer credential. Keep it private and do not share screenshots showing it.
- Anyone who can change this workflow on the trusted branch could potentially access the secret when a workflow is run. Review workflow changes and do not run untrusted branch code with repository secrets.

## Safety and limitations

- Start in an offline/private test session, not a public server.
- Manual controls are local, explicit button presses with a short 220 ms key-down duration. No remote worker can send movement commands in this version.
- The selected game window must remain visible and unobstructed.
- Stop the observer and cancel the workflow after the experiment.
