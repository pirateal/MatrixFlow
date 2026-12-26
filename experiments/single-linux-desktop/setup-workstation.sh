#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends xdg-utils xfce4 xfce4-goodies xfce4-terminal thunar mousepad dbus-x11 xvfb x11-utils x11vnc novnc websockify nginx xterm git curl wget jq unzip zip zstd build-essential cmake pkg-config python3 python3-venv python3-pip python3-dev htop procps pciutils lshw mesa-utils vainfo iproute2 iputils-ping net-tools ca-certificates file rsync tree tmux
if ! command -v google-chrome >/dev/null 2>&1; then
  curl -fsSL https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb -o /tmp/chrome.deb
  apt-get install -y /tmp/chrome.deb
  rm -f /tmp/chrome.deb
fi
if ! id alex >/dev/null 2>&1; then useradd --create-home --shell /bin/bash alex; fi
usermod -aG sudo alex
if ! getent group matrixflow >/dev/null; then groupadd matrixflow; fi
usermod -aG matrixflow alex
# The persistent GUI always runs as the dedicated workstation account.
desktop_user=alex
# Install one system-wide OpenCode binary so both the desktop account and alex
# resolve the exact same executable without relying on per-user shell PATH setup.
curl -fsSL https://opencode.ai/v2/install -o /tmp/matrixflow-opencode-install.sh
# The upstream installer currently places the executable in the invoking
# user's home directory even when OPENCODE_INSTALL_DIR is set. Install it
# explicitly into /usr/local/bin so runner and alex share a stable PATH.
bash /tmp/matrixflow-opencode-install.sh
rm -f /tmp/matrixflow-opencode-install.sh
if [ -x /root/.opencode/bin/opencode ]; then
  install -m 0755 /root/.opencode/bin/opencode /usr/local/bin/opencode
elif command -v opencode >/dev/null 2>&1; then
  install -m 0755 "$(command -v opencode)" /usr/local/bin/opencode
else
  echo "OpenCode installer completed but executable was not found" >&2
  find /root/.opencode /usr/local/bin -maxdepth 3 -type f -name opencode -print 2>/dev/null || true
  exit 1
fi
hash -r
test -x /usr/local/bin/opencode
/usr/local/bin/opencode --version
usermod -aG matrixflow "$desktop_user"
mkdir -p /home/alex/.venvs
chown -R alex:alex /home/alex/.venvs
if [ ! -x /home/alex/.venvs/matrixflow/bin/python ]; then sudo -u alex -H python3 -m venv /home/alex/.venvs/matrixflow; fi
mkdir -p /home/alex/workspace
chown -R alex:matrixflow /home/alex/workspace
chmod 2775 /home/alex/workspace
ln -sfn /home/alex/workspace "$(getent passwd "$desktop_user" | cut -d: -f6)/workspace"
DESKTOP_HOME="$(getent passwd "$desktop_user" | cut -d: -f6)"
mkdir -p "$DESKTOP_HOME/Desktop"
cat >/usr/share/applications/matrixflow-chrome.desktop <<'DESKTOP'
[Desktop Entry]
Version=1.0
Type=Application
Name=Google Chrome (MatrixFlow)
Comment=Open the MatrixFlow workstation browser
Exec=/usr/bin/google-chrome-stable --no-first-run --disable-dev-shm-usage %U
Icon=google-chrome
Terminal=false
Categories=Network;WebBrowser;
DESKTOP
cp /usr/share/applications/matrixflow-chrome.desktop "$DESKTOP_HOME/Desktop/Google-Chrome.desktop"
chmod +x "$DESKTOP_HOME/Desktop/Google-Chrome.desktop"
chown -R "$desktop_user":"$desktop_user" "$DESKTOP_HOME/Desktop"
for u in "$desktop_user" alex; do
  h="$(getent passwd "$u" | cut -d: -f6)"
  touch "$h/.bashrc"
  grep -qF 'cd "$HOME/workspace"' "$h/.bashrc" || printf '\ncd "$HOME/workspace"\n' >>"$h/.bashrc"
  grep -qF 'umask 0002' "$h/.bashrc" || printf '\numask 0002\n' >>"$h/.bashrc"
  chown "$u":"$u" "$h/.bashrc"
done
mkdir -p /opt/matrixflow
apt-mark showmanual | sort -u >/opt/matrixflow/base-manual-packages.txt
chmod 0644 /opt/matrixflow/base-manual-packages.txt
echo "MatrixFlow setup complete; browser=$(google-chrome --version)"
echo "OpenCode system-wide=$(opencode --version)"
