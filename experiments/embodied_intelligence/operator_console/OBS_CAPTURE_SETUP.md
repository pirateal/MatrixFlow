# Daisy OBS Game Capture Adapter

This adapter obtains a screenshot from an OBS source using the OBS WebSocket v5
`GetSourceScreenshot` request. OBS performs the game capture; the MatrixFlow
operator console does not sample desktop pixels for this source. This is intended
to prevent unrelated foreground windows from appearing in Daisy's captured frame.

## Configure OBS on Windows

1. Open OBS Studio and create a scene named `Daisy Game Capture`.
2. Add a **Game Capture** source. Name it exactly `DayZ Game Capture`.
3. Set Mode to **Capture specific window** and select DayZ.
4. Confirm the OBS preview shows DayZ. Do not use Display Capture for this test.
5. In **Tools → WebSocket Server Settings**, enable the WebSocket server.
6. Keep the server bound to the local machine, use port `4455`, and enable
   authentication with a password. Do not expose this port to the internet.

The adapter accepts only a loopback WebSocket URL. It does not control OBS sources,
change game settings, inject input, or bypass anti-cheat.

## Smoke test

From the operator-console directory, install the existing requirements and run:

```bat
py -3 -m pip install -r requirements.txt
py -3 -m unittest -v test_obs_capture.py
```

The unit tests validate URL restrictions and OBS authentication derivation. A live
OBS screenshot test still requires OBS running with a configured Game Capture source.

## Client-side diagnostic preview

When OBS capture mode starts, the operator console first requests one local
`GetSourceScreenshot` image and displays it before attempting the remote
MatrixFlow relay connection. This means a missing or queued server cannot suppress
the first local OBS preview. The Diagnostics tab reports the returned dimensions and
an average luminance sample; a near-zero value is a strong indication that OBS
returned an effectively black frame. This diagnostic does not prove the game capture
is working when the scene is very dark, so compare it with the OBS canvas.

## Important capture limits

- OBS Game Capture is expected to continue capturing while another desktop window
  covers the game, because the game frame is captured by OBS rather than by reading
  the covered desktop rectangle. This must be verified on the user's machine.
- Minimizing a game may pause or stop its rendering; OBS cannot guarantee fresh
  frames while the game itself is not rendering.
- Some games or anti-cheat configurations may block capture hooks. Do not bypass
  those protections; use a supported capture method instead.
\n\n## Capture engine alternative\n\nFor the preferred two-display arrangement, see `CAPTURE_ENGINE_SETUP.md` and use **Dedicated display (second monitor)** in the MatrixFlow console. OBS remains optional.\n