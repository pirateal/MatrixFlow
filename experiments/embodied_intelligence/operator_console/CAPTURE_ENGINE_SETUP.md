# MatrixFlow Daisy Capture Engine v1

This capture engine is designed for a two-display Windows workstation. Keep DayZ on a dedicated secondary display in **borderless windowed** mode while using the primary display for MatrixFlow, AI development and coding.

## Important rendering limitation

A minimised game may stop producing new frames. Capturing a monitor does not bypass that game/driver behaviour. The supported first test is to keep DayZ running on display 2, not minimised, with other work on display 1. The display capture is independent of which application has keyboard focus and avoids OBS as a requirement.

## Local-only test first (no server required)

1. Connect both monitors and select **Extend these displays** in Windows Settings → System → Display.
2. Move DayZ to the second display and select borderless windowed mode.
3. Extract the updated console package.
4. Run `run_capture_preview.bat`.
5. Select Display 2 and click **Start preview**.
6. Cover the game with other windows on Display 1. The preview should continue showing Display 2.
7. Save a snapshot if useful. It is written under `Documents\MatrixFlowSessions\capture_tests`.

This preview utility is local-only. It does not connect to the network, start the remote AI server, control DayZ or save continuous video.

## Use display capture in the Daisy operator console

Select **Dedicated display (second monitor)** in Capture source, click **Refresh displays**, and choose the display containing DayZ. Start observation using the current private session endpoint. The console emits a local preview and capture-health diagnostic before attempting the remote MatrixFlow WebSocket connection.

The OBS adapter and ordinary visible-window capture remain available as alternatives.

## Frame health

- `BLACK_FRAME`: sampled pixels are nearly all black.
- `UNCHANGED_FRAMES`: several consecutive sampled frames are identical or nearly identical. This is a warning only; a static game scene can legitimately produce it.
- `OK`: image contains visible pixel variation or the first frame.

No capture API can manufacture new game frames if DayZ or its graphics driver has stopped rendering. If minimising DayZ freezes the display output, restore it to borderless mode on display 2 and keep it unobscured on that display.

## Diagnostics

List displays from Windows CMD:

```bat
py -3 capture_preview.py --list
```

Run unit tests:

```bat
py -3 -m pip install -r requirements.txt
py -3 -m unittest -v test_display_capture.py test_obs_capture.py
py -3 -m unittest discover -s tests -p "test_*.py" -v
```

## Safety and scope

The capture engine reads desktop pixels only. It does not inject keyboard/mouse input, read process memory, modify game files, interfere with anti-cheat or send commands to the game. It uses the existing MatrixFlow authenticated WebSocket path when remote observation is enabled; the local preview tool itself has no network client.


## Explicit GPU/output capture (DXGI)

For a workstation with more than one graphics card, the console now has an optional **DXGI capture (select GPU + output)** mode. It uses DXcam's DirectX Desktop Duplication backend and asks DXcam to enumerate graphics devices and their outputs. The user selects the exact GPU/output pair; this is more precise than assuming "Display 2" maps to a particular adapter.

1. Open the capture package and run `run_dxgi_preview.bat`.
2. Click **Discover GPUs**.
3. Identify the RTX 3060 and RX 570 entries by their reported device names.
4. Select the output that corresponds to the monitor physically connected to the graphics card you intend to use for DayZ.
5. Start the local preview. This does not require OBS, MatrixFlow networking or a remote server.
6. Optionally record frames locally. The archive uses the same SHA-256 manifest and can be replayed or annotated later.

The Daisy operator console uses the same inventory and GPU/output selector. To enable that mode in the full client, install the optional dependency inside its own virtual environment:

```bat
python -m pip install -r requirements-dxgi.txt
```

DXcam is pinned to stable 0.3.0 for this experiment. The current DXcam documentation shows device/output selection and a BGRA capture path; actual two-card compatibility and performance still need testing on the target Windows hardware. DXGI captures a monitor output, not a minimised game's internal render surface. When DayZ stops presenting new frames, the observer skips stale frames and reports that no new frame arrived.
