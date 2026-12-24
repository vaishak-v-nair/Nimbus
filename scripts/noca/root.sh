#!/bin/bash
# Stage 1, as root inside the `noca` WSL distro. Safe to run again.
# Seals the distro off from Windows, then installs what NOCA needs.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# WITHOUT THIS THERE IS NO ISOLATION: a WSL distro normally mounts every Windows drive
# and can start Windows programs. An agent with a terminal must have neither.
cat > /etc/wsl.conf <<'CONF'
[boot]
systemd=true
[automount]
enabled=false
mountFsTab=false
[interop]
enabled=false
appendWindowsPath=false
[user]
default=noca
CONF

id noca >/dev/null 2>&1 || useradd -m -s /bin/bash noca
echo 'noca ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/noca   # root in here is not root on Windows
chmod 440 /etc/sudoers.d/noca

nice apt-get update -q
nice apt-get install -y -q --no-install-recommends \
  ca-certificates curl lsof tar openssl dbus-x11 dbus-user-session docker.io \
  xfce4-session xfwm4 xfdesktop4 xfce4-panel xfce4-settings thunar mousepad xterm \
  tigervnc-standalone-server tigervnc-common tigervnc-tools at-spi2-core python3-gi gir1.2-atspi-2.0 \
  x11-utils xauth fonts-dejavu-core libsecret-tools
usermod -aG docker noca
systemctl enable docker >/dev/null 2>&1 || true
mkdir -p /var/lib/systemd/linger && touch /var/lib/systemd/linger/noca

if ! /usr/local/bin/cosign version >/dev/null 2>&1; then
  t=$(mktemp); curl -fsSL --connect-timeout 15 --max-time 240 --speed-limit 2000 --speed-time 20 --retry 4 --retry-all-errors -o "$t" \
    https://github.com/sigstore/cosign/releases/download/v3.1.3/cosign-linux-amd64
  echo "4629c757b7618056f8ddd7e2625ae9fdd94c0372a65049520bc7d9df9efc7f71  $t" | sha256sum -c -
  install -m 0755 "$t" /usr/local/bin/cosign; rm -f "$t"
fi
echo "ROOT STAGE DONE"
