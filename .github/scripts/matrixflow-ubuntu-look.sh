#!/usr/bin/env bash
set -euo pipefail

# Ubuntu Yaru appearance for MatrixFlow's lightweight XFCE RDP desktop.
# Run as the desktop user inside the dbus-run-session environment.

if [ "$(id -un)" = "root" ]; then
  echo "Run this script as the desktop user, not root." >&2
  exit 1
fi
if [ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]; then
  echo "No D-Bus session bus is available." >&2
  exit 1
fi
command -v xfconf-query >/dev/null
command -v plank >/dev/null

# Yaru theme, icons, cursor, and Ubuntu typography.
xfconf-query -c xsettings -p /Net/ThemeName --create -t string -s Yaru
xfconf-query -c xsettings -p /Net/IconThemeName --create -t string -s Yaru
xfconf-query -c xsettings -p /Gtk/FontName --create -t string -s "Ubuntu 10"
xfconf-query -c xsettings -p /Gtk/CursorThemeName --create -t string -s Yaru || true
xfconf-query -c xfwm4 -p /general/theme --create -t string -s Yaru || true

# Disable compositing to reduce the remote host's rendering and capture cost.
xfconf-query -c xfwm4 -p /general/use_compositing --create -t bool -s false

# Choose an Ubuntu/Noble image where available, otherwise the first installed background.
WALLPAPER="$(find /usr/share/backgrounds -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) 2>/dev/null | sort | grep -Ei 'noble|ubuntu' | head -n1 || true)"
if [ -z "$WALLPAPER" ]; then
  WALLPAPER="$(find /usr/share/backgrounds -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) 2>/dev/null | sort | head -n1 || true)"
fi
if [ -n "$WALLPAPER" ]; then
  while IFS= read -r property; do
    xfconf-query -c xfce4-desktop -p "$property" -s "$WALLPAPER" || true
  done < <(xfconf-query -c xfce4-desktop -l | grep '/last-image$' || true)
fi

# On the second invocation from XFCE autostart, move the existing panel to
# the top edge and make it a slim, full-width Ubuntu-style status bar.
if pgrep -u "$(id -u)" -x xfce4-panel >/dev/null; then
  while IFS= read -r position_property; do
    panel_root="${position_property%/position}"
    xfconf-query -c xfce4-panel -p "$position_property" -s 'p=6;x=0;y=0' || true
    xfconf-query -c xfce4-panel -p "$panel_root/length" -s 100 || true
    xfconf-query -c xfce4-panel -p "$panel_root/size" -s 34 || true
    xfconf-query -c xfce4-panel -p "$panel_root/position-locked" -s true || true
    xfconf-query -c xfce4-panel -p "$panel_root/autohide-behavior" -s 0 || true
  done < <(xfconf-query -c xfce4-panel -l | grep -E '/panels/panel-[0-9]+/positioncat > "$HOME/.config/autostart/plank.desktop" <<'PLANK'
[Desktop Entry]
Type=Application
Name=Plank Dock
Comment=Ubuntu-style application dock
Exec=plank
OnlyShowIn=XFCE;
X-GNOME-Autostart-enabled=true
PLANK

# Run once more after XFCE has started its panel so it can be positioned.
cat > "$HOME/.config/autostart/matrixflow-ubuntu-panel.desktop" <<'PANEL'
[Desktop Entry]
Type=Application
Name=MatrixFlow Ubuntu Panel
Comment=Apply Ubuntu-style panel positioning
Exec=/usr/local/bin/matrixflow-ubuntu-look
OnlyShowIn=XFCE;
X-GNOME-Autostart-enabled=true
PANEL

write_dock_launcher() {
  local item="$1"
  local pattern="$2"
  local app_file
  app_file="$(find /usr/share/applications -maxdepth 1 -type f -iname "$pattern" -print -quit)"
  if [ -n "$app_file" ]; then
    printf '[PlankDockItemPreferences]\nLauncher=file://%s\n' "$app_file" > "$HOME/.config/plank/dock1/launchers/$item.dockitem"
  fi
}
write_dock_launcher chrome '*google-chrome*.desktop'
write_dock_launcher files 'thunar*.desktop'
write_dock_launcher terminal '*xfce4-terminal*.desktop'
write_dock_launcher audio '*pavucontrol*.desktop'

echo "MatrixFlow Ubuntu Yaru appearance configured."
 || true)
fi

# Ubuntu-inspired dock. XFCE remains the lightweight desktop/window manager.
mkdir -p "$HOME/.config/autostart" "$HOME/.config/plank/dock1/launchers"
cat > "$HOME/.config/autostart/plank.desktop" <<'PLANK'
[Desktop Entry]
Type=Application
Name=Plank Dock
Comment=Ubuntu-style application dock
Exec=plank
OnlyShowIn=XFCE;
X-GNOME-Autostart-enabled=true
PLANK

write_dock_launcher() {
  local item="$1"
  local pattern="$2"
  local app_file
  app_file="$(find /usr/share/applications -maxdepth 1 -type f -iname "$pattern" -print -quit)"
  if [ -n "$app_file" ]; then
    printf '[PlankDockItemPreferences]\nLauncher=file://%s\n' "$app_file" > "$HOME/.config/plank/dock1/launchers/$item.dockitem"
  fi
}
write_dock_launcher chrome '*google-chrome*.desktop'
write_dock_launcher files 'thunar*.desktop'
write_dock_launcher terminal '*xfce4-terminal*.desktop'
write_dock_launcher audio '*pavucontrol*.desktop'

echo "MatrixFlow Ubuntu Yaru appearance configured."
