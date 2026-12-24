#!/bin/bash
# Stage 3, as user `desk`. A private virtual desktop - nothing appears on yours.
set -euo pipefail
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
export DISPLAY=:1 XAUTHORITY="$HOME/.Xauthority"
mkdir -p "$HOME/.vnc" "$HOME/.config/systemd/user"
[ -s "$HOME/.vnc/passwd" ] || { (umask 077
  head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 8 > "$HOME/.vnc/secret"
  vncpasswd -f < "$HOME/.vnc/secret" > "$HOME/.vnc/passwd"); }
touch "$HOME/.Xauthority"
xauth list :1 2>/dev/null | grep -q . || xauth add :1 . "$(openssl rand -hex 16)"
cat > "$HOME/.config/systemd/user/noca-x.service" <<'U'
[Unit]
Description=NOCA private X display
[Service]
ExecStart=/usr/bin/Xtigervnc :1 -geometry 1280x800 -depth 24 -localhost -SecurityTypes VncAuth -PasswordFile %h/.vnc/passwd -auth %h/.Xauthority
Restart=on-failure
[Install]
WantedBy=default.target
U
cat > "$HOME/.config/systemd/user/noca-desktop.service" <<'U'
[Unit]
Description=NOCA private Xfce desktop
Requires=noca-x.service
After=noca-x.service
[Service]
Environment=DISPLAY=:1 XAUTHORITY=%h/.Xauthority XDG_SESSION_TYPE=x11 GTK_MODULES=gail:atk-bridge NO_AT_BRIDGE=0
UnsetEnvironment=WAYLAND_DISPLAY
ExecStartPre=/bin/sleep 1
ExecStart=/usr/bin/xfce4-session
Restart=on-failure
[Install]
WantedBy=default.target
U
systemctl --user daemon-reload
systemctl --user enable --now noca-x.service noca-desktop.service
systemctl --user import-environment DISPLAY XAUTHORITY
for _ in $(seq 20); do xdpyinfo >/dev/null 2>&1 && break; sleep 1; done
xdpyinfo | grep -m1 dimensions

echo "DESKTOP STAGE DONE"
