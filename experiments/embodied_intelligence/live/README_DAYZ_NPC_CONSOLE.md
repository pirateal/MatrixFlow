# MatrixFlow DayZ NPC Console

A Windows PyQt6 front end for the existing MatrixFlow token-authenticated embodied-intelligence relay.

## What it does

- Accepts the temporary WSS hostname and private authentication token separately.
- Sends the token in the WebSocket role-registration message; the token is not part of the URL or public artifact.
- Selects a visible DayZ/game window and starts the screenshot observer.
- Displays relay and remote perception output.
- Provides optional manually clicked local WASD taps, disabled by default.
- Does not inject into the game, read process memory, bypass anti-cheat, or accept remote keyboard commands.

The workers provide YOLOv8n object detection and screen-space spatial descriptions. They do not yet understand DayZ-specific assets or autonomously plan movement. The WASD pad is a local input-path smoke test, not AI control.

## One-time secret setup

Generate a URL-safe random token locally in Windows Command Prompt:

\`\`\`bat
py -c "import secrets; print(secrets.token_urlsafe(32))"
\`\`\`

Copy the output directly into GitHub:
**Repository → Settings → Secrets and variables → Actions → New repository secret**
- Name: \`MF_EI_ACCESS_TOKEN\`
- Secret: the generated token

Do not commit the token, put it in a workflow file, or share it in a screenshot. The existing main-branch workflow uses the secret on the coordinator and both workers.

## Launch the existing server

1. Open the [MatrixFlow Embodied Intelligence Live Browser Trial workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-embodied-live.yml).
2. Select the \`main\` branch and click **Run workflow**. No PR merge is required.
3. Wait for the coordinator job to start and publish the temporary hostname.
4. Open the workflow run summary or download the \`mf-ei-bootstrap\` artifact and read \`endpoint.txt\`. Both contain only the temporary WSS hostname, not the token.
5. In the Windows console, paste the \`wss://....trycloudflare.com\` hostname into **Temporary Cloudflare hostname**.
6. Enter the same token used for \`MF_EI_ACCESS_TOKEN\` into **Private session token**. The field is password-masked.
7. Select the DayZ window and click **Connect + observe**.
8. Confirm the status changes to relay connected and then remote perception responding.
9. Stop the observer and cancel the Actions workflow after the experiment.

The Windows observer authenticates by sending the token in its WebSocket registration message. It does not append the token to the URL.

## Safety and limitations

- Start in an offline/private test session, not a public server.
- Manual controls are local, explicit button presses with a short key-down duration. No remote worker can send movement commands in this version.
- Keep the token private; anyone who obtains it while the runner is alive could authenticate to the relay.
- The selected game window must remain visible and unobstructed.
