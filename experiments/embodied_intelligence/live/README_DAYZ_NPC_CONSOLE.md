# MatrixFlow DayZ NPC Console

A Windows PyQt6 front end for the temporary MatrixFlow embodied-intelligence relay.

## What it does

- Uses one complete WebSocket address; there is no password field or separate secret setup.
- The address contains a random, one-run access path generated automatically by the coordinator.
- Selects a visible DayZ/game window and starts the screenshot observer.
- Displays relay, module readiness and remote perception output.
- The observer helper uses Windows built-in speech (SAPI) for conductor announcements; the PyQt6 GUI itself is unchanged.
- Provides optional manually clicked local WASD taps, disabled by default.
- Does not inject into the game, read process memory, bypass anti-cheat, or accept remote keyboard commands.

The workers load YOLOv8n before registering as ready, then provide object detection and screen-space spatial descriptions. Worker connections retry through temporary DNS/tunnel startup delays. The coordinator health gate does not declare the system ready until both workers have reported model/module readiness. They do not yet understand DayZ-specific assets or autonomously plan movement. The WASD pad is a local input-path smoke test, not AI control.

## Launch the test

1. Open the [MatrixFlow single-URL live observer workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-embodied-live-url-auth.yml).
2. Select the `embodied-live-url-auth` branch and click **Run workflow**.
3. Wait for the coordinator job to publish the `mf-ei-bootstrap` artifact.
4. Download the artifact and open `endpoint.txt`. Copy the complete `wss://` address, including the long path.
5. Paste that one address into **WebSocket address** in the Windows console.
6. Select the DayZ window and click **Connect + observe**.
7. Wait for the coordinator readiness gate to confirm both workers are ready. The observer speaks module-ready announcements and then confirms that the perception modules are online.
8. Confirm the status changes to relay connected and then remote perception responding.
9. Stop the observer and cancel the Actions workflow after the experiment.

No repository secret or password is required. The workflow generates the random access path automatically for each run and shares it with its own workers.

## Important

The complete WebSocket address is a bearer access link: anyone who obtains it can connect while that temporary runner is alive. Do not post it publicly or include it in screenshots. The relay stops automatically after approximately 25 minutes, or when the workflow is cancelled.

## Safety and limitations

- Start in an offline/private test session, not a public server.
- Manual controls are local, explicit button presses with a short key-down duration. No remote worker can send movement commands in this version.
- The selected game window must remain visible and unobstructed.


## Startup and conductor behavior

- Runner 0 starts the WebSocket relay and exposes a local health endpoint used only by the workflow.
- Runner 1 downloads/loads the YOLOv8n weights before it sends its ready signal.
- Runner 2 retries its WebSocket connection through transient DNS/tunnel failures, then sends its ready signal.
- Runner 0 waits for both ready signals before marking the run operational and holding the relay open for the Windows observer.
- The Windows observer receives the module readiness snapshot and live updates. Its companion script speaks status using Windows SAPI; no additional Python TTS package is required.
- The spoken conductor reports coordination of observation only. It does not take control of DayZ movement; all game input remains local and manually initiated.

## Windows client update (Command Prompt)

Use the updated branch so the GUI and observer helper match the protocol-1 relay:

```bat
git clone --branch embodied-live-url-auth https://github.com/pirateal/MatrixFlow.git MatrixFlow-observer
cd /d MatrixFlow-observer\experiments\embodied_intelligence\live
run_dayz_npc_console.bat
```

For an existing checkout of this branch:

```bat
cd /d C:\path\to\MatrixFlow
git fetch origin
git checkout embodied-live-url-auth
git pull --ff-only origin embodied-live-url-auth
cd /d experiments\embodied_intelligence\live
run_dayz_npc_console.bat
```

The updated client prints explicit CONNECTING, HANDSHAKE, RELAY_CONNECTED, per-module readiness, frame delivery and frame result events. It retries failed sessions automatically. The relay returns a frame acknowledgement and a frame-correlated scene result; the GUI status changes only when it receives the corresponding event. Workers also reconnect after a dropped WebSocket session while keeping the loaded model in memory.
