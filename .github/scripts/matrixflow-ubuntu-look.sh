#!/usr/bin/env bash
set -euo pipefail

# MatrixFlow Ubuntu-style XFCE appearance.
# Run as the desktop user from inside dbus-run-session.

if [ "$(id -un)" = "root" ]; then
  echo "Run this script as the desktop user, not root." >&2
  exit 1
fi
if [ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]; then
  echo "No D-Bus session bus; appearance configuration cannot continue." >&2
  exit 1
fi
command -v xfconf-query >/dev/null
command -v plank >/dev/null

# Ubuntu Yaru GTK, icon, cursor and typography.
xfconf-query -c xsettings -p /Net/ThemeName --create -t string -s Yaru
xfconf-query -c xsettings -p /Net/IconThemeName --create -t string -s Yaru
xfconf-query -c xsettings -p /Gtk/FontName --create -t string -s "Ubuntu 10"
xfconf-query -c xsettings -p /Gtk/CursorThemeName --create -t string -s Yaru || true
xfconf-query -c xfwm4 -p /general/theme --create -t string -s Yaru || true
xfconf-query -c xfwm4 -p /general/title_alignment --create -t string -s center || true

# Keep compositing off: this runner has no local GPU and is encoding RDP frames.
xfconf-query -c xfwm4 -p /general/use_compositing --create -t bool -s false

# Choose an installed Ubuntu 24.04 background image.
WALLPAPER="$(find /usr/share/backgrounds -type f \\( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \\) 2>/dev/null | sort | grep -Ei 'noble|ubuntu' | head -n1 || true)"
if [ -z "$WALLPAPER" ]; then
  WALLPAPER="$(find /usr/share/backgrounds -type f \\( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \\) 2>/dev/null | sort | head -n1 || true)"
fi
if [ -n "$WALLPAPER" ]; then
  for monitor in monitor0 monitorVirtual-1; do
    xfconf-query -c xfce4-desktop -p "/backdrop/screen0/$monitor/workspace0/last-image" --create -t string -s "$WALLPAPER" || true
    xfconf-query -c xfce4-desktop -p "/backdrop/screen0/$monitor/workspace0/image-style" --create -t int -s 5 || true
  done
fi

# Ubuntu-style top panel, using the XFCE panel that starts with the session.
# This script also runs from XFCE autostart, when the panel is already available.
if pgrep -u "$(id -u)" -x xfce4-panel >/dev/null; then
  while IFS= read -r panel_position; do
    panel_root="${panel_position%/position}"
    xfconf-query -c xfce4-panel -p "$panel_root/position" -s 'p=6;x=0;y=0' || true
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

# Run the look script a second time after the XFCE panel has appeared.
cat > "$HOME/.config/autostart/matrixflow-ubuntu-look.desktop" <<'LOOK'
[Desktop Entry]
Type=Application
Name=MatrixFlow Ubuntu Desktop Look
Comment=Apply Ubuntu-style panel and desktop preferences
Exec=/usr/local/bin/matrixflow-ubuntu-look
OnlyShowIn=XFCE;
X-GNOME-Autostart-enabled=true
LOOK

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

# Configure Plank's own relocatable GSettings schema when available.
PLANK_SCHEMA='net.launchpad.plank.dock.settings:/net/launchpad/plank/docks/dock1/'
if gsettings list-schemas | grep -qx 'net.launchpad.plank.dock.settings'; then
  gsettings set "$PLANK_SCHEMA" position "'left'" || true
  gsettings set "$PLANK_SCHEMA" alignment "'center'" || true
  gsettings set "$PLANK_SCHEMA" icon-size 44 || true
  gsettings set "$PLANK_SCHEMA" zoom-enabled true || true
  gsettings set "$PLANK_SCHEMA" zoom-percent 130 || true
  gsettings set "$PLANK_SCHEMA" hide-mode "'intelligent'" || true
  if [ -d /usr/share/plank/themes/Yaru-light ]; then
    gsettings set "$PLANK_SCHEMA" theme "'Yaru-light'" || true
  fi
fi

echo "MatrixFlow Yaru appearance applied."
 || true)
fi

# Ubuntu-style left dock with Chrome, Files, Terminal and Audio Settings.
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

# Configure Plank's own relocatable GSettings schema when available.
PLANK_SCHEMA='net.launchpad.plank.dock.settings:/net/launchpad/plank/docks/dock1/'
if gsettings list-schemas | grep -qx 'net.launchpad.plank.dock.settings'; then
  gsettings set "$PLANK_SCHEMA" position "'left'" || true
  gsettings set "$PLANK_SCHEMA" alignment "'center'" || true
  gsettings set "$PLANK_SCHEMA" icon-size 44 || true
  gsettings set "$PLANK_SCHEMA" zoom-enabled true || true
  gsettings set "$PLANK_SCHEMA" zoom-percent 130 || true
  gsettings set "$PLANK_SCHEMA" hide-mode "'intelligent'" || true
  if [ -d /usr/share/plank/themes/Yaru-light ]; then
    gsettings set "$PLANK_SCHEMA" theme "'Yaru-light'" || true
  fi
fi

echo "MatrixFlow Yaru appearance applied."
