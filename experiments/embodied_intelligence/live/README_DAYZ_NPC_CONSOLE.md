# MatrixFlow DayZ NPC Console

A Windows PyQt6 front end for the URL-auth embodied-intelligence observer.

## What it does

- Accepts the temporary Cloudflare hostname and a private session token separately.
- Keeps the token in a password-masked local desktop field; it is not included in the public bootstrap artifact.
- Selects a visible DayZ/game window and starts the screenshot observer.
- Displays relay and remote perception output.
- Provides optional manually clicked local WASD taps, disabled by default.
- Does not inject into the game, read process memory, bypass anti-cheat, or accept remote keyboard commands.

The workers provide YOLOv8n object detection and screen-space spatial descriptions. They do not yet understand DayZ-specific assets or autonomously plan movement. The WASD pad is a local input-path smoke test, not AI control.

## Prerequisites

- Windows 10/11 and Python 3.11+
- A visible, unobstructed DayZ/game window
- A GitHub Actions repository secret named \`MF_EI_PATH\`

## One-time secret setup

Generate a URL-safe random token locally in Windows Command Prompt:

\`\`\`bat
py -c "import secrets; print(secrets.token_urlsafe(32))"
\`\`\`

Copy the output directly into GitHub:
**Repository → Settings → Secrets and variables → Actions → New repository secret**
- Name: \`MF_EI_PATH\`
- Secret: the generated token

Do not commit the token, put it in a workflow file, or share it in a screenshot. The workflow masks it in logs and uses it only as an Actions secret.

## Launch

1. Open the Actions tab in MatrixFlow.
2. Select **MatrixFlow Embodied Intelligence Live Browser Trial (URL-auth)**.
3. Select branch \`embodied-live-url-auth\` and click **Run workflow**.
4. Wait for the coordinator job to upload the \`mf-ei-bootstrap\` artifact.
5. Download \`mf-ei-bootstrap\` and open \`endpoint.txt\`. It contains only the temporary public hostname, not the private token.
6. In the Windows console, paste that hostname into **Temporary Cloudflare hostname**.
7. Enter the same token used for \`MF_EI_PATH\` into **Private session token**. The field is password-masked.
8. Select the DayZ window and click **Connect + observe**.
9. Confirm the status changes to relay connected and then remote perception responding.
10. Stop the observer and cancel the Actions workflow after the experiment.

The hostname and token are combined locally by the desktop app into the WSS URL. The full credential-bearing URL must never be uploaded as an artifact or pasted into a public log.

## Safety and limitations

- Start in an offline/private test session, not a public server.
- Manual controls are local, explicit button presses with a short key-down duration. No remote worker can send movement commands in this version.
- Keep the token private; anyone who obtains it while the runner is alive could connect to the relay.
- The selected game window must remain visible and unobstructed.
