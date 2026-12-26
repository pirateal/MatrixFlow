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

# Apply the Ubuntu theme, icons and typography without enabling expensive
# desktop compositing. This keeps the RDP session responsive on CPU runners.
xfconf-query -c xsettings -p /Net/ThemeName --create -t string -s Yaru
xfconf-query -c xsettings -p /Net/IconThemeName --create -t string -s Yaru
xfconf-query -c xsettings -p /Gtk/FontName --create -t string -s "Ubuntu 10"
xfconf-query -c xsettings -p /Gtk/CursorThemeName --create -t string -s Yaru || true
xfconf-query -c xfwm4 -p /general/theme --create -t string -s Yaru || true
xfconf-query -c xfwm4 -p /general/use_compositing --create -t bool -s false

# Prefer the Ubuntu 24.04 wallpaper where it is installed.
WALLPAPER="$(find /usr/share/backgrounds -type f \( -iname '*ubuntu*' -o -iname '*noble*' \) \( -iname '*.jpg' -o -iname '*.png' \) -print -quit 2>/dev/null || true)"
if [ -z "$WALLPAPER" ]; then
  WALLPAPER="$(find /usr/share/backgrounds -type f \( -iname '*.jpg' -o -iname '*.png' \) -print -quit 2>/dev/null || true)"
fi
if [ -n "$WALLPAPER" ]; then
  xfconf-query -c xfce4-desktop -p /backdrop/screen0/monitor0/workspace0/last-image --create -t string -s "$WALLPAPER" || true
  xfconf-query -c xfce4-desktop -p /backdrop/screen0/monitorVirtual-1/workspace0/last-image --create -t string -s "$WALLPAPER" || true
fi

# Keep XFCE's own panel as the stable top bar. Start Plank a few seconds
# later so XFCE has completed its D-Bus and window-manager startup first.
mkdir -p "$HOME/.config/autostart" "$HOME/.config/plank/dock1/launchers"
cat > "$HOME/.config/autostart/plank.desktop" <<'PLANK'
[Desktop Entry]
Version=1.0
Type=Application
Name=Plank Dock
Comment=Ubuntu-style application dock
Exec=sh -c "sleep 4; plank"
OnlyShowIn=XFCE;
X-GNOME-Autostart-enabled=true
Terminal=false
PLANK

write_dock_launcher() {
  local item="$1"
  local pattern="$2"
  local app_file
  app_file="$(find /usr/share/applications -maxdepth 1 -type f -iname "$pattern" -print -quit)"
  if [ -n "$app_file" ]; then
    {
      printf '%s\n' '[PlankDockItemPreferences]'
      printf 'Launcher=file://%s\n' "$app_file"
    } > "$HOME/.config/plank/dock1/launchers/$item.dockitem"
  fi
}
write_dock_launcher chrome '*google-chrome*.desktop'
write_dock_launcher files 'thunar*.desktop'
write_dock_launcher terminal '*xfce4-terminal*.desktop'
write_dock_launcher audio '*pavucontrol*.desktop'

echo "MatrixFlow Ubuntu Yaru appearance configured."
