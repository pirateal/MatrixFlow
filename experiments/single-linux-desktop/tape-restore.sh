#!/usr/bin/env bash
set -Eeuo pipefail
: "${GITHUB_TOKEN:?GITHUB_TOKEN is required}"
: "${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}"
: "${GITHUB_RUN_ID:?GITHUB_RUN_ID is required}"
WORKFLOW_FILE="${WORKFLOW_FILE:-matrixflow-persistent-linux-desktop.yml}"
API="https://api.github.com/repos/${GITHUB_REPOSITORY}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
curl -fsSL -H "Accept: application/vnd.github+json" -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "X-GitHub-Api-Version: 2022-11-28" "${API}/actions/workflows/${WORKFLOW_FILE}/runs?status=success&per_page=30" -o "$WORK/runs.json"
mapfile -t runs < <(jq -r --arg current "$GITHUB_RUN_ID" '.workflow_runs[] | select((.id|tostring) != $current) | .id' "$WORK/runs.json")
artifact_id=""
for run_id in "${runs[@]}"; do
  curl -fsSL -H "Accept: application/vnd.github+json" -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "X-GitHub-Api-Version: 2022-11-28" "${API}/actions/runs/${run_id}/artifacts?per_page=100" -o "$WORK/artifacts.json"
  artifact_id="$(jq -r '.artifacts[] | select(.name=="matrixflow-workstation-tape" and .expired==false) | .id' "$WORK/artifacts.json" | head -n1)"
  if [ -n "$artifact_id" ]; then echo "Found tape in run $run_id"; break; fi
done
if [ -z "$artifact_id" ]; then echo "No previous tape; starting clean."; exit 0; fi
curl -fL -H "Accept: application/vnd.github+json" -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "X-GitHub-Api-Version: 2022-11-28" "${API}/actions/artifacts/${artifact_id}/zip" -o "$WORK/tape.zip"
mkdir "$WORK/unpacked"
unzip -q "$WORK/tape.zip" -d "$WORK/unpacked"
TAPE="$WORK/unpacked/matrixflow-workstation-tape.tar.gz"
SUM="$TAPE.sha256"
if [ ! -s "$TAPE" ] || [ ! -s "$SUM" ]; then echo "::error::Tape/checksum missing; refusing to silently start without restoration."; exit 1; fi
(cd "$WORK/unpacked" && sha256sum -c "$(basename "$SUM")")
tar -tzf "$TAPE" >/dev/null
mkdir -p /home/alex
tar -xzf "$TAPE" -C /
chown -R alex:alex /home/alex
# The GUI is always alex. Ensure restored files and desktop shortcuts are writable.
for item in Desktop Documents Downloads Pictures Videos Public Templates workspace .bashrc .profile .config/xfce4 .config/xfce4-terminal .config/Thunar .config/opencode .local/share/applications .local/bin .venvs; do
  [ ! -e "/home/alex/$item" ] || chown -R alex:alex "/home/alex/$item"
done
if [ -d /home/alex/workspace ]; then
  chown -R alex:matrixflow /home/alex/workspace
  chmod -R g+rwX /home/alex/workspace
  chmod 2775 /home/alex/workspace
fi

# Recreate the persistent Python environment from the saved lock-style freeze.
if [ -s "$WORK/unpacked/python-requirements.txt" ]; then
  mkdir -p /home/alex/.venvs
  chown alex:alex /home/alex/.venvs
  sudo -u alex -H python3 -m venv /home/alex/.venvs/matrixflow
  sudo -u alex -H /home/alex/.venvs/matrixflow/bin/pip install --disable-pip-version-check -r "$WORK/unpacked/python-requirements.txt"
fi
if [ -s "$WORK/unpacked/python-user-requirements.txt" ]; then
  sudo -u alex -H python3 -m pip install --user --disable-pip-version-check -r "$WORK/unpacked/python-user-requirements.txt" || echo "::warning::Some saved user Python packages could not be restored."
fi

# Reinstall extra apt packages added by the user after the base image was provisioned.
EXTRA="$WORK/unpacked/apt-extra-packages.txt"
if [ -s "$EXTRA" ]; then
  mapfile -t pkgs < <(grep -E '^[a-z0-9][a-z0-9+.-]*$' "$EXTRA" | sort -u)
  if [ "${#pkgs[@]}" -gt 0 ]; then
    apt-get update
    apt-get install -y --no-install-recommends "${pkgs[@]}" || echo "::warning::Some saved apt packages unavailable; see restore log."
  fi
fi
echo "Tape restore completed: desktop folders, workspace and saved package manifests processed."
