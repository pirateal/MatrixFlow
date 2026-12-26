#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends xfce4 xfce4-goodies xfce4-terminal thunar mousepad dbus-x11 xvfb x11-utils x11vnc novnc websockify nginx xterm git curl wget jq unzip zip zstd build-essential cmake pkg-config python3 python3-venv python3-pip python3-dev htop procps pciutils lshw mesa-utils vainfo iproute2 iputils-ping net-tools ca-certificates file rsync tree tmux
if ! command -v google-chrome >/dev/null 2>&1; then
  curl -fsSL https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb -o /tmp/chrome.deb
  apt-get install -y /tmp/chrome.deb
  rm -f /tmp/chrome.deb
fi
if ! id alex >/dev/null 2>&1; then useradd --create-home --shell /bin/bash alex; fi
usermod -aG sudo alex
if ! getent group matrixflow >/dev/null; then groupadd matrixflow; fi
usermod -aG matrixflow alex
desktop_user="${SUDO_USER:-runner}"
id "$desktop_user" >/dev/null 2>&1 || desktop_user=runner
install_opencode_for() {
  local u="$1" h
  h="$(getent passwd "$u" | cut -d: -f6)"
  sudo -u "$u" -H env HOME="$h" bash -lc 'curl -fsSL https://opencode.ai/v2/install | bash'
  if [ -x "$h/.opencode/bin/opencode" ]; then ln -sfn "$h/.opencode/bin/opencode" "/usr/local/bin/opencode-$u"; fi
}
usermod -aG matrixflow "$desktop_user"
mkdir -p /home/alex/workspace
chown -R alex:matrixflow /home/alex/workspace
chmod 2775 /home/alex/workspace
ln -sfn /home/alex/workspace "$(getent passwd "$desktop_user" | cut -d: -f6)/workspace"
install_opencode_for "$desktop_user"
install_opencode_for alex
cat >/etc/profile.d/matrixflow-opencode.sh <<'PROFILE'
case ":$PATH:" in *":$HOME/.opencode/bin:"*) ;; *) export PATH="$HOME/.opencode/bin:$PATH" ;; esac
PROFILE
for u in "$desktop_user" alex; do
  h="$(getent passwd "$u" | cut -d: -f6)"
  touch "$h/.bashrc"
  grep -qF '.opencode/bin' "$h/.bashrc" || printf '\nexport PATH="$HOME/.opencode/bin:$PATH"\n' >>"$h/.bashrc"
  grep -qF 'cd "$HOME/workspace"' "$h/.bashrc" || printf '\ncd "$HOME/workspace"\n' >>"$h/.bashrc"
  grep -qF 'umask 0002' "$h/.bashrc" || printf '\numask 0002\n' >>"$h/.bashrc"
  chown "$u":"$u" "$h/.bashrc"
done
mkdir -p /opt/matrixflow
apt-mark showmanual | sort -u >/opt/matrixflow/base-manual-packages.txt
chmod 0644 /opt/matrixflow/base-manual-packages.txt
echo "MatrixFlow setup complete; browser=$(google-chrome --version)"
echo "OpenCode runner=$(/usr/local/bin/opencode-$desktop_user --version 2>/dev/null || true)"
echo "OpenCode alex=$(/usr/local/bin/opencode-alex --version 2>/dev/null || true)"
