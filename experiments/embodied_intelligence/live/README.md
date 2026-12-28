# MatrixFlow Embodied Intelligence — Live Browser Experiment

This is a short, read-only visual-perception trial connecting a Windows browser game to three independent GitHub-hosted Ubuntu runners.

## Topology

- Runner 0: WebSocket relay + temporary Cloudflare Quick Tunnel.
- Runner 1: YOLOv8n object detection on CPU.
- Runner 2: spatial scene interpretation (screen coordinates and relative regions).
- Windows PC: sends downscaled screenshots and prints the returned scene description.

The first milestone is perception only. It does not inject keyboard/mouse events, execute browser JavaScript, or control the game. After object detection and coordinate calibration are verified, a separate, explicitly enabled control adapter can be added.

## One-time security setup

Create a strong random token locally in PowerShell:

```powershell
py -c "import secrets; print(secrets.token_urlsafe(32))"
```

Copy the generated value. In GitHub, open **Settings → Secrets and variables → Actions → New repository secret** and create:

- Name: `MF_EI_ACCESS_TOKEN`
- Secret: the random value you generated.

Keep the value private. The workflow uses this same secret on the coordinator and both workers; it is not placed in a public artifact or workflow summary.

## Launch

1. Open the [MatrixFlow Embodied Intelligence Live Browser Trial workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-embodied-live.yml).
2. Select the `main` branch, then select **Run workflow**.
3. Wait for the coordinator job summary. Copy its temporary `wss://...` endpoint.
4. On Windows, open PowerShell in a working folder and run:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install websockets mss pillow pygetwindow
   ```

5. Download `windows_observer.py` from the branch path `experiments/embodied_intelligence/live/windows_observer.py` into that folder, then run:

   ```powershell
   python .\windows_observer.py --url "wss://YOUR-TUNNEL.trycloudflare.com" --token "YOUR-MF_EI_ACCESS_TOKEN"
   ```

6. The observer lists visible windows. Enter the number for the browser/game window. It captures that window's client area (not the whole monitor). Keep it visible and unobstructed; use Ctrl+C to stop the observer. You can inspect titles first with `python .\windows_observer.py --list-windows`.
7. Cancel the Actions run when finished. The relay and temporary tunnel stop with the workflow.

## What this proves

The workflow tests live communication from Windows to Runner 0, then Runner 0 to a vision worker and a spatial worker, and back to Windows. YOLOv8n is a general COCO detector; it will not recognize arbitrary game-specific assets or understand game mechanics. Screen-space positions are not world-space coordinates. The next step after this baseline is game-specific camera/character calibration and a safe movement adapter.

## Security and limits

- The tunnel is temporary and exists only while the workflow runs.
- The shared authentication token is supplied through the private GitHub Actions repository secret and must also be entered locally.
- The observer transmits screenshots from the selected browser/game window only. The selected window must remain visible and unobstructed; Windows desktop-region capture cannot reliably see content covered by another window or minimized.
- No remote shell, file transfer, arbitrary browser scripting, or keyboard/mouse control is provided.
- GitHub-hosted runners are ephemeral CPU machines; this is a short experiment, not a persistent inference service.
