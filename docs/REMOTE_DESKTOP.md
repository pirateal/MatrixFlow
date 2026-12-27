# MatrixFlow Browser Linux Desktop

## Confirmed working configuration

The preferred lightweight browser desktop is the GitHub Actions workflow:

`.github/workflows/matrixflow-xfce-desktop.yml`

It runs on an Ubuntu 24.04 GitHub-hosted runner and provides an XFCE desktop through a browser using:

- **Xvfb** for the virtual X display (1440×900, 24-bit).
- **XFCE** as the Linux desktop environment.
- **x11vnc** for the local VNC server, bound to localhost.
- **noVNC + websockify** for browser-based VNC access.
- **Cloudflare Quick Tunnel** to expose the noVNC web endpoint temporarily.

This is the confirmed preferred approach because it is simpler and presents a cleaner desktop than the earlier NoMachine attempt.

## Launch and connect

1. Open the [MatrixFlow XFCE Browser Desktop workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-xfce-desktop.yml).
2. Select **Run workflow** and start it from the `main` branch.
3. Open the new workflow run and wait for the **Start desktop** step to complete.
4. Open the run's **Summary**. The workflow writes the current temporary browser URL there.
5. Open the URL ending in `/vnc.html` in a browser.
6. Enter the VNC password: **`MatrixF1`**.

The workflow also prints the URL in the startup step's log/notice. Do not reuse a URL from an earlier run.

## Runtime and security

- The Cloudflare Quick Tunnel address is temporary and changes between launches.
- The desktop is available only while its GitHub Actions job is running. The current workflow keeps it alive for about 35 minutes and has a 40-minute job timeout.
- The VNC service listens on localhost; browser access is proxied through noVNC and the temporary tunnel.
- The current workflow uses the simple test password `MatrixF1`. It is not a durable secret. Do not use this desktop for sensitive accounts, private files, or confidential work. Before using it beyond temporary testing, replace the password with a GitHub Actions secret and add appropriate access controls.
- Stop/cancel the Actions run when finished to release the runner.

## Maintenance notes

Keep the startup checks in place: verify XFCE starts, verify `http://127.0.0.1:6080/vnc.html` responds, and verify Cloudflare produces a fresh `trycloudflare.com` URL before reporting that the desktop is ready. Never invent or reuse a tunnel URL.

