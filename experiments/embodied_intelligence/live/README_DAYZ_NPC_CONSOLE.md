# MatrixFlow DayZ NPC Console

A Windows PyQt6 front end for the temporary MatrixFlow embodied-intelligence relay.

## What it does

- Uses a public temporary WebSocket endpoint plus a separate private local agent key.
- The coordinator authenticates the Windows agent with the repository Actions secret `MF_EI_AGENT_TOKEN`; vision and spatial workers authenticate with role-specific, run-scoped GitHub OIDC tokens.
- Selects a visible DayZ/game window and starts the screenshot observer.
- Displays relay, module readiness and remote perception output.
- The observer helper uses Windows built-in speech (SAPI) for conductor announcements; the PyQt6 GUI itself is unchanged.
- Provides optional manually clicked local WASD taps, disabled by default.
- Does not inject into the game, read process memory, bypass anti-cheat, or accept remote keyboard commands.

The workers load YOLOv8n before registering as ready, then provide object detection and screen-space spatial descriptions. Worker connections retry through temporary DNS/tunnel startup delays. The coordinator health gate does not declare the system ready until both workers have reported model/module readiness. They do not yet understand DayZ-specific assets or autonomously plan movement. The WASD pad is a local input-path smoke test, not AI control.

## Launch the test

1. Open the [MatrixFlow authenticated DayZ observer workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-embodied-live-url-auth.yml).
2. Select the `embodied-live-url-auth` branch and click **Run workflow**.
3. Wait for the coordinator job to publish the `mf-ei-bootstrap` artifact.
4. Download the artifact and open `endpoint.txt`. Copy the complete `wss://` address, including the long path.
5. Paste that one address into **WebSocket address** in the Windows console.
6. Select the DayZ window and click **Connect + observe**.
7. Wait for the coordinator readiness gate to confirm both workers are ready. The observer speaks module-ready announcements and then confirms that the perception modules are online.
8. Confirm the status changes to relay connected and then remote perception responding.
9. Stop the observer and cancel the Actions workflow after the experiment.

The workflow now requires a repository Actions secret named `MF_EI_AGENT_TOKEN` for the Windows agent. Vision and spatial workers use run-scoped GitHub OIDC identity tokens. The endpoint artifact contains only the temporary URL, not an authentication secret.

## Important

The endpoint URL is not an access credential. The private agent key is never included in the endpoint artifact. Keep the key out of screenshots, logs, issues and chat. The relay stops automatically after approximately 25 minutes, or when the workflow is cancelled.

## Private agent-key setup

Generate a random key on Windows and copy it to the clipboard:

```powershell
$bytes = New-Object byte[] 32
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($bytes)
$key = [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+','-').Replace('/','_')
Set-Clipboard $key
Write-Host "A random 256-bit key was generated and copied to the clipboard."
```

Add it as repository secret `MF_EI_AGENT_TOKEN` under **Settings → Secrets and variables → Actions**, then paste the same key into the v2 console's **Private agent key** field. Do not send the key to ChatGPT or put it in an artifact.

## Safety and limitations

- Start in an offline/private test session, not a public server.
- The v2 console has no keyboard or mouse controls. No remote worker can send movement commands.
- The selected game window must remain visible and unobstructed.


## Startup and conductor behavior

- Runner 0 starts the WebSocket relay and exposes a local health endpoint used only by the workflow.
- Runner 1 downloads/loads the YOLOv8n weights before it sends its ready signal.
- Runner 2 retries its WebSocket connection through transient DNS/tunnel failures, then sends its ready signal.
- Runner 0 waits for both ready signals before marking the run operational and holding the relay open for the Windows observer.
- The Windows observer receives the module readiness snapshot and live updates. Its companion script speaks status using Windows SAPI; no additional Python TTS package is required.
- The spoken conductor reports coordination of observation only. It does not take control of DayZ movement; all game input remains local and manually initiated.

## Windows client update

Do not clone the whole repository on Windows. The repository contains unrelated filenames with characters that Windows cannot represent.

Use the Windows-safe v2 client package instead:

1. Open **Actions → MatrixFlow Embodied Intelligence Live Browser Trial** on branch `embodied-live-url-auth`.
2. Run the workflow and download the `MatrixFlow-DayZ-Observer-v2` artifact from that run.
3. Extract the ZIP to your Desktop.
4. Run `run_dayz_npc_console_v2.bat`.

The v2 client is read-only and includes explicit relay/worker status, frame and latency metrics, detection tables, configurable capture quality/rate, and automatic reconnect. See `README_DAYZ_OBSERVER_V2.md` for the full setup and server roadmap.
