#!/bin/bash
# Stage 2, as root. The desktop the agent controls, under an account that can do nothing else.
#
# WHY A SECOND ACCOUNT. Unmounting the Windows drives is not isolation: anyone with root
# in a WSL distro can mount C: again in one command (tried, 2026-12-23 - it worked), and
# membership of the docker group is root by another name. The agent gets a terminal, so
# the account it drives - `desk` - has neither, and cannot reach Windows or the LAN.
#   noca  runs the CLI, Docker and the sandbox. The agent never acts as this user.
#   desk  owns the desktop, browser and terminal the agent uses.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
nice apt-get install -y -q --no-install-recommends openssh-server nftables tigervnc-tools gnome-keyring >/dev/null
id desk >/dev/null 2>&1 || useradd -m -s /bin/bash desk
touch /var/lib/systemd/linger/desk
install -d -m 700 -o noca -g noca /home/noca/.secrets
[ -s /home/noca/.secrets/desk ] || {
  head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 32 > /home/noca/.secrets/desk
  chown noca:noca /home/noca/.secrets/desk; chmod 600 /home/noca/.secrets/desk; }
echo "desk:$(cat /home/noca/.secrets/desk)" | chpasswd

# /run/WSL holds the channel WSL starts Windows programs through, open to every account by
# default. Root only from here on.
# /mnt/wslg is WSL's bridge to the Windows screen, clipboard and MICROPHONE, also open to
# every account by default (tried: it connected). Detached here, for this distro only.
# WSL's own address changes at every restart; NOCA records one. So give it one that stays.
cat > /etc/systemd/system/noca-net.service <<'U'
[Unit]
Description=Fixed private address and firewall for the NOCA desktop
After=wslg.service
Before=ssh.service docker.service user@.service
[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'ip link show noca0 >/dev/null 2>&1 || ip link add noca0 type dummy; ip addr replace 10.77.0.1/24 dev noca0; ip link set noca0 up; nft -f /etc/noca.nft; chmod 700 /run/WSL; umount -l /tmp/.X11-unix; umount -l /mnt/wslg; install -d -m 1777 /tmp/.X11-unix'
[Install]
WantedBy=multi-user.target
U
DNS=$(awk '/^nameserver/{print $2; exit}' /etc/resolv.conf)
cat > /etc/noca.nft <<N
table inet noca
delete table inet noca
table inet noca {
  chain out {
    type filter hook output priority 0; policy accept;
    meta skuid != $(id -u desk) accept
    ct state established,related accept
    # NOCA's gateway and model router: the router asks for no password.
    oifname "lo" tcp dport { 8080, 8090, 8091 } reject
    oifname "lo" accept
    ip daddr $DNS meta l4proto { tcp, udp } th dport 53 accept
    ip daddr { 10.0.0.0/8, 100.64.0.0/10, 169.254.0.0/16, 172.16.0.0/12, 192.168.0.0/16 } reject
    ip6 daddr { fc00::/7, fe80::/10 } reject
  }
}
N
mkdir -p /etc/ssh/sshd_config.d
printf 'ListenAddress 10.77.0.1\nAllowUsers desk\nPermitRootLogin no\nPasswordAuthentication yes\n' > /etc/ssh/sshd_config.d/00-noca.conf
# WSL now and then hands desk's session a folder owned by someone else at boot. Nothing
# retried, and NOCA's services give up after 5 tries in one second, so the desktop stayed
# dead until the next restart. Both now keep trying.
U=user@$(id -u desk).service
mkdir -p "/etc/systemd/system/$U.d" /etc/systemd/system/noca-services-.service.d
printf '[Unit]\nStartLimitIntervalSec=0\n[Service]\nRestart=on-failure\nRestartSec=2\n' \
  > "/etc/systemd/system/$U.d/retry.conf"
printf '[Unit]\nAfter=%s\nStartLimitIntervalSec=0\n[Service]\nRestartSec=3\n' "$U" \
  > /etc/systemd/system/noca-services-.service.d/retry.conf
systemctl daemon-reload
systemctl disable --now ssh.socket >/dev/null 2>&1 || true
systemctl enable --now noca-net.service; systemctl restart noca-net.service
systemctl enable ssh.service >/dev/null 2>&1; systemctl restart ssh.service
systemctl start "user@$(id -u desk).service"
echo "TARGET STAGE DONE"
