#!/bin/bash
# Stage 5, as root. Introduces NOCA to the desktop. Safe to run again.
#
# NOCA's installer insists on admin rights on its target. `desk` has them for this step
# only - no agent is running yet - and loses them however this ends. The services it
# installs run as plain `desk`.
set -uo pipefail
TAG=v0.0.2-dev-v1
RULE=/etc/sudoers.d/desk-setup
revoke() { rm -f "$RULE"; sudo -l -U desk | grep -q NOPASSWD && echo "WARNING: desk still has admin rights"; true; }
trap revoke EXIT
as_noca() { runuser -u noca -- env HOME=/home/noca PATH=/home/noca/.local/bin:/usr/local/bin:/usr/bin:/bin \
  XDG_RUNTIME_DIR=/run/user/$(id -u noca) DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u noca)/bus \
  DOCKER_HOST=unix:///var/run/docker.sock "$@"; }

if as_noca noca vm list 2>/dev/null | grep -w desk | grep -qF "${TAG#v} "; then echo "already registered"; else
  as_noca noca sandbox unlink nimbus >/dev/null 2>&1; as_noca noca vm remove desk >/dev/null 2>&1
  echo 'desk ALL=(ALL) NOPASSWD:ALL' > "$RULE"; chmod 440 "$RULE"
  # An attempt that failed half way leaves controllers NOCA then refuses to adopt.
  for u in /etc/systemd/system/noca-services-*.service; do
    [ -e "$u" ] || continue
    systemctl disable --now "$(basename "$u")" 2>/dev/null; rm -f "$u"
  done
  systemctl daemon-reload; rm -rf /opt/noca/services
  # Pin the SSH key read from this machine's own disk: nothing to take on trust.
  as_noca noca vm trust --host 10.77.0.1 --port 22 --host-key-file /etc/ssh/ssh_host_ed25519_key.pub
  as_noca TAG=$TAG sh -c 'noca vm add --kind byovm --name desk --host 10.77.0.1 --user desk --service-tag $TAG --password-stdin < ~/.secrets/desk' 2>&1 | grep -v "MiB /"
  echo "vm add exit ${PIPESTATUS[0]}"
fi
revoke
systemctl enable "$(basename "$(ls /etc/systemd/system/noca-services-*.service | head -1)")" 2>/dev/null
as_noca noca gateway start | tail -1
as_noca noca sandbox info nimbus >/dev/null 2>&1 || as_noca noca sandbox create --name nimbus --base-tag $TAG | tail -2
as_noca noca sandbox link nimbus desk
as_noca noca vm services status desk
sudo -l -U desk | tail -1
echo "REGISTER STAGE DONE"
