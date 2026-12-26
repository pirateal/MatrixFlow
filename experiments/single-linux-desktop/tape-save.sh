#!/usr/bin/env bash
set -Eeuo pipefail
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/home/alex" "$STAGE/metadata"

# Preserve user-visible working folders as well as the shared project workspace.
# The desktop session runs as alex, so its Desktop folder must be archived.
for item in workspace Desktop Documents Downloads Pictures Videos Public Templates .bashrc .profile .config/xfce4 .config/xfce4-terminal .config/Thunar .config/opencode .local/share/applications .local/bin .venvs/matrixflow; do
  if [ -e "/home/alex/$item" ]; then
    mkdir -p "$STAGE/home/alex/$(dirname "$item")"
    cp -a "/home/alex/$item" "$STAGE/home/alex/$item"
  fi
done

# Keep the backup portable and safe: remove credentials, caches and transient state.
rm -f "$STAGE/home/alex/.config/opencode/auth.json"
rm -rf "$STAGE/home/alex/.ssh" "$STAGE/home/alex/.cache" "$STAGE/home/alex/.local/share/opencode/storage"
find "$STAGE/home/alex" -type d \( -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache \) -prune -exec rm -rf {} + 2>/dev/null || true

# Capture manually installed apt packages added after the base workstation setup.
if [ -f /opt/matrixflow/base-manual-packages.txt ]; then
  comm -13 <(sort -u /opt/matrixflow/base-manual-packages.txt) <(apt-mark showmanual | sort -u) >"$STAGE/apt-extra-packages.txt"
else
  apt-mark showmanual | sort -u >"$STAGE/apt-extra-packages.txt"
fi

# Record Python packages from the standard persistent venv and alex's user site.
if [ -x /home/alex/.venvs/matrixflow/bin/python ]; then
  /home/alex/.venvs/matrixflow/bin/python -m pip freeze >"$STAGE/python-requirements.txt"
fi
sudo -u alex -H python3 -m pip freeze --user >"$STAGE/python-user-requirements.txt" 2>/dev/null || true

cat >"$STAGE/metadata/manifest.txt" <<EOF
MatrixFlow TapeDrive snapshot
Created UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)
Runner: ${RUNNER_NAME:-unknown}
Repository: ${GITHUB_REPOSITORY:-unknown}
Run: ${GITHUB_RUN_ID:-unknown}
Included: alex workspace and Desktop/Documents/Downloads/Pictures/Videos; XFCE and application preferences; apt and Python package manifests
Credentials: deliberately excluded
EOF

mkdir -p "$GITHUB_WORKSPACE/tape-output"
tar -czf "$GITHUB_WORKSPACE/tape-output/matrixflow-workstation-tape.tar.gz" -C "$STAGE" home metadata
for manifest in apt-extra-packages.txt python-requirements.txt python-user-requirements.txt; do
  [ ! -f "$STAGE/$manifest" ] || cp "$STAGE/$manifest" "$GITHUB_WORKSPACE/tape-output/"
done
(cd "$GITHUB_WORKSPACE/tape-output" && sha256sum matrixflow-workstation-tape.tar.gz >matrixflow-workstation-tape.tar.gz.sha256)
ls -lh "$GITHUB_WORKSPACE/tape-output/"
