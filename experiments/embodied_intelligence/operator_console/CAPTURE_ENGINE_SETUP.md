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
