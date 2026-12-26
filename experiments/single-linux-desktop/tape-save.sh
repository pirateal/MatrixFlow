#!/usr/bin/env bash
set -Eeuo pipefail
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/home/alex" "$STAGE/metadata"
for item in workspace .bashrc .profile .config/xfce4 .config/xfce4-terminal .config/Thunar .config/opencode .local/share/applications .opencode/AGENTS.md; do
  if [ -e "/home/alex/$item" ]; then
    mkdir -p "$STAGE/home/alex/$(dirname "$item")"
    cp -a "/home/alex/$item" "$STAGE/home/alex/$item"
  fi
done
rm -f "$STAGE/home/alex/.config/opencode/auth.json"
# Also preserve the actual XFCE desktop account's settings. The visible desktop
# runs as the GitHub Actions user (normally runner), not as alex.
DESKTOP_USER="${SUDO_USER:-runner}"
DESKTOP_HOME="$(getent passwd "$DESKTOP_USER" | cut -d: -f6)"
mkdir -p "$STAGE/home/$DESKTOP_USER"
for item in .bashrc .profile .config/xfce4 .config/xfce4-terminal .config/Thunar .config/opencode .local/share/applications; do
  if [ -e "$DESKTOP_HOME/$item" ]; then
    mkdir -p "$STAGE/home/$DESKTOP_USER/$(dirname "$item")"
    cp -a "$DESKTOP_HOME/$item" "$STAGE/home/$DESKTOP_USER/$item"
  fi
done
rm -f "$STAGE/home/$DESKTOP_USER/.config/opencode/auth.json"
rm -rf "$STAGE/home/$DESKTOP_USER/.ssh" "$STAGE/home/$DESKTOP_USER/.cache"
rm -rf "$STAGE/home/alex/.ssh" "$STAGE/home/alex/.cache" "$STAGE/home/alex/.local/share/opencode/storage"
if [ -f /opt/matrixflow/base-manual-packages.txt ]; then
  comm -13 <(sort -u /opt/matrixflow/base-manual-packages.txt) <(apt-mark showmanual | sort -u) >"$STAGE/apt-extra-packages.txt"
else
  : >"$STAGE/apt-extra-packages.txt"
fi
if [ -x /home/alex/.venvs/matrixflow/bin/python ]; then
  /home/alex/.venvs/matrixflow/bin/python -m pip freeze >"$STAGE/python-requirements.txt"
fi
cat >"$STAGE/metadata/manifest.txt" <<EOF
MatrixFlow TapeDrive snapshot
Created UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)
Runner: ${RUNNER_NAME:-unknown}
Repository: ${GITHUB_REPOSITORY:-unknown}
Run: ${GITHUB_RUN_ID:-unknown}
Credentials: deliberately excluded
EOF
mkdir -p "$GITHUB_WORKSPACE/tape-output"
tar -czf "$GITHUB_WORKSPACE/tape-output/matrixflow-workstation-tape.tar.gz" -C "$STAGE" home metadata
cp "$STAGE/apt-extra-packages.txt" "$GITHUB_WORKSPACE/tape-output/"
[ ! -f "$STAGE/python-requirements.txt" ] || cp "$STAGE/python-requirements.txt" "$GITHUB_WORKSPACE/tape-output/"
(cd "$GITHUB_WORKSPACE/tape-output" && sha256sum matrixflow-workstation-tape.tar.gz >matrixflow-workstation-tape.tar.gz.sha256)
ls -lh "$GITHUB_WORKSPACE/tape-output/"
