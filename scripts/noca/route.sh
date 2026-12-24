#!/bin/bash
# Stage 6, as user `noca`: what NOCA thinks with. It points at nimbus-models, on this
# machine, which holds the list of free models and the real keys (in memory, per job).
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
export XDG_RUNTIME_DIR="/run/user/$(id -u)" DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus"
noca router provider list 2>/dev/null | grep -qw nimbus || noca router provider create \
  --name nimbus --type local --base-url http://127.0.0.1:8091 --api-key-env NIMBUS_MODELS_TOKEN
for alias in noca/planning noca/general; do
  noca router route list 2>/dev/null | grep -w "$alias" | grep -qw nimbus && continue
  noca router route remove "$alias" >/dev/null 2>&1 || true
  noca router route add --alias "$alias" --provider nimbus --model nimbus/free --timeout 120
done
noca router route list
echo "ROUTE STAGE DONE"
