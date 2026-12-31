# Daisy Operator Client v1

A new Windows desktop application for Daisy's embodied-observation workflow. It reuses the existing MatrixFlow Agent Fabric v1 observer worker and adds an independent local capture lab.

## What is new
- **Daisy Capture tab:** preview the selected physical monitor locally, before any server is started or any WSS endpoint is entered.
- **Multi-GPU selection:** discover DXGI devices and outputs, then select the exact GPU/output pair.
- **MSS fallback:** capture a physical Windows display if DXGI is unavailable.
- **Frame health:** report near-black frames and repeated unchanged frames.
- **Optional local recording:** opt-in JPEG archive under `Documents\MatrixFlowSessions`, with a 2 GiB cap and SHA-256 manifest.
- **Existing remote workflow:** Live View, AI Workers, Agent Decisions, Feedback and Diagnostics tabs are retained. The existing authenticated MatrixFlow Agent Fabric v1 protocol is reused.
- **No separate networking stack:** this client does not create a new relay, coordinator or public endpoint.

## Install
1. Extract the `MatrixFlow-Daisy-Operator-Client-v1` artifact into its own folder, for example `C:\MatrixFlow-DayZ\daisy-operator-client-v1`.
2. Double-click `run_daisy_operator_client.bat`.
3. On first launch it creates a private `.venv`, installs the standard dependencies and optional DXGI capture dependency.
4. Open **Daisy Capture**.
5. Select the GPU/output connected to the DayZ monitor, then click **START LOCAL PREVIEW**.
6. Confirm the preview shows actual DayZ gameplay. Keep the game visible on that display for the first test.
7. Only after local capture works, use the existing Session connection panel and Live View tab to connect to the authenticated MatrixFlow Agent Fabric endpoint.

## Recommended two-monitor arrangement
- Display 1: Windows desktop, MatrixFlow development, AI/NPC integration and coding.
- Display 2: DayZ in borderless-windowed mode.
- Capture: select the GPU/output that owns Display 2.
- Keep DayZ visible on Display 2 but unfocused while testing. Then test taskbar minimisation separately.

A monitor capture sees pixels from the display. It cannot recover a minimised game's private render surface if the game stops rendering. A fresh desktop image is not proof that DayZ is still being rendered. Check the preview content, not just the frame counter.

## Remote server connection
The remote workflow remains the existing MatrixFlow Agent Fabric v1. The endpoint is a temporary bearer credential: paste it only into the masked endpoint field. Do not put it in source code, screenshots, logs, GitHub comments or chat. No endpoint is bundled in this client.

The client remains read-only. It does not inject keyboard/mouse input, read game memory, modify game files, bypass anti-cheat or publish robot actuator commands.

## Diagnostics
If startup fails, inspect:

```bat
notepad "%TEMP%\Daisy-Operator-Client-startup.log"
```

If DXGI discovery fails, switch the capture backend to **Windows display capture · MSS** to verify the monitor path independently. The optional DXGI dependency is installed by the new launcher; it can also be installed manually with:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-dxgi.txt
```

## Current qualification boundary
CI can validate imports, syntax, helper tests and packaging. The following require the user's Windows hardware:
- Which physical GPU/output is attached to the DayZ monitor.
- Whether DayZ keeps rendering while unfocused.
- Whether DayZ keeps rendering while taskbar-minimised.
- End-to-end remote observation against a currently running Agent Fabric session.