# MatrixFlow Embodied Intelligence — Live Browser Experiment

This is a small, staged, read-only visual-perception trial connecting a Windows browser game to three independent GitHub-hosted Ubuntu runners.

## Topology

- Runner 0: WebSocket relay + temporary Cloudflare Quick Tunnel.
- Runner 1: YOLOv8n object detection on CPU.
- Runner 2: spatial scene interpretation (screen coordinates and relative regions).
- Windows PC: sends downscaled screenshots; receives and prints the scene result.

The first milestone is perception only. It does not inject keyboard/mouse events, execute browser JavaScript, or control the game. After object detection and coordinate calibration are verified, a separate, explicitly enabled control adapter can be added.

## Launch

1. Dispatch the workflow `.github/workflows/matrixflow-embodied-live.yml` from branch `mf-embodied-intelligence-live`.
2. Wait for the coordinator job summary. It provides a temporary WSS endpoint and one-run token. Treat both as credentials; do not publish them.
3. On Windows, install Python 3.11+ and run:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install websockets mss pillow
   python experiments\embodied_intelligence\live\windows_observer.py --url "wss://YOUR-TUNNEL.trycloudflare.com" --token "TOKEN-FROM-SUMMARY"
   ```

4. Keep the browser game visible on the primary monitor. Use Ctrl+C to stop the observer.
5. Cancel the Actions run when finished.

## What this proves

The workflow tests live communication from Windows to Runner 0, then Runner 0 to a vision worker and a spatial worker, and back to Windows. YOLOv8n is a general COCO detector; it will not recognize arbitrary game-specific assets or understand game mechanics. Screen-space positions are not world-space coordinates. The next step after this baseline is game-specific camera/character calibration and a safe movement adapter.

## Security and limits

- The tunnel is temporary and exists only while the workflow runs.
- The one-run token is generated per workflow execution and is not committed to the repository.
- The observer transmits screenshots of the selected monitor. Close private windows and show only the game before starting.
- No remote shell, file transfer, arbitrary browser scripting, or keyboard/mouse control is provided.
- GitHub-hosted runners are ephemeral CPU machines; this is a short experiment, not a persistent inference service.
