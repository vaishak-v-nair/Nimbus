#!/bin/bash
# Stage 6, as user `noca`: the free model NOCA thinks with. Stores the NAME of the key's
# variable, never the key; Nimbus hands that over in memory when a job starts.
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
export XDG_RUNTIME_DIR="/run/user/$(id -u)" DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus"
# It must see screenshots. NVIDIA's own free nemotron-3.5-super-vl answers text but gave
# 503 on every request with a picture in it (2026-12-23), so every job died at its first look.
MODEL="particle-ai/particle-1:free"
case $MODEL in *:free) ;; *) echo "refusing a model that isn't free"; exit 1 ;; esac
noca router provider list 2>/dev/null | grep -qw openrouter || noca router provider create \
  --name openrouter --type local --base-url https://openrouter.ai/api --api-key-env OPENROUTER_API_KEY
for alias in noca/planning noca/general; do
  noca router route list 2>/dev/null | grep -w "$alias" | grep -qF "$MODEL" && continue
  noca router route remove "$alias" >/dev/null 2>&1 || noca router route remove --alias "$alias" >/dev/null 2>&1 || true
  noca router route add \
    --alias "$alias" --provider openrouter --model "$MODEL" --timeout 120
done
noca router route list
echo "ROUTE STAGE DONE"
