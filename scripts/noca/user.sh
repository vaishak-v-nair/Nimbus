#!/bin/bash
# Stage 4, as user `noca`: the NOCA CLI and somewhere safe for its credentials.
set -euo pipefail
TAG=v0.0.2-dev-v1   # 0.0.1 cannot link a sandbox on Linux (NVIDIA/NOCA#102)
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
export DOCKER_HOST="unix:///var/run/docker.sock"
step() { echo; echo "== $*"; }

step "NOCA $TAG"
if ! noca version 2>/dev/null | grep -q "${TAG#v}"; then
  noca router stop >/dev/null 2>&1 || true   # a running copy cannot be replaced
  t=$(mktemp); curl -fsSL --connect-timeout 15 --max-time 240 --speed-limit 2000 --speed-time 20 --retry 4 --retry-all-errors -o "$t" "https://github.com/NVIDIA/NOCA/releases/download/$TAG/install.sh"
  echo "8aeeda74adc71209dc2b619c47e57c800145f18455fbc473744b0a83a3a16f1c  $t" | sha256sum -c -
  printf 'connect-timeout = 15\nspeed-limit = 2000\nspeed-time = 20\nretry = 4\nretry-all-errors\n' > "$HOME/.curlrc"   # its installer sets no time limits
  NOCA_INSTALL_VERSION=$TAG timeout 280 sh "$t"; rm -f "$t"
fi
noca version

step "credential store"
# NOCA wants an unlocked keyring. Its other choice, systemd-creds --user, needs systemd 256;
# Ubuntu 24.04 has 255. The keyring's key sits in this account's own files, which the
# agent's account cannot read.
mkdir -p "$HOME/.config/systemd/user"; install -d -m 700 "$HOME/.secrets"
[ -s "$HOME/.secrets/keyring" ] || (umask 077
  head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 32 > "$HOME/.secrets/keyring")
cat > "$HOME/.config/systemd/user/noca-keyring.service" <<'U'
[Unit]
Description=Unlocked keyring for NOCA
[Service]
Type=dbus
BusName=org.freedesktop.secrets
ExecStart=/bin/sh -c 'exec gnome-keyring-daemon --foreground --replace --components=secrets --unlock < %h/.secrets/keyring'
Restart=on-failure
[Install]
WantedBy=default.target
U
# Only this one may answer. Ubuntu also starts a keyring on demand, a LOCKED one, and on a
# cold start whichever came first won: jobs then failed with "credential_locked".
mkdir -p "$HOME/.local/share/dbus-1/services"
cat > "$HOME/.local/share/dbus-1/services/org.freedesktop.secrets.service" <<'U'
[D-BUS Service]
Name=org.freedesktop.secrets
Exec=/bin/false
SystemdService=noca-keyring.service
U
systemctl --user mask --now gnome-keyring-daemon.socket gnome-keyring-daemon.service
systemctl --user daemon-reload
systemctl --user enable noca-keyring.service; systemctl --user restart noca-keyring.service
noca credentials configure --backend secret-service >/dev/null
noca credentials doctor
echo "USER STAGE DONE"
