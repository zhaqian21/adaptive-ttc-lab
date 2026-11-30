#!/usr/bin/env bash
set -euo pipefail
job=$(cd -- "$(dirname -- "$0")" && pwd)
base=$(dirname -- "$job")
python=/root/ttc-vgpu48-runtime/e1-prm/bin/python
export PATH="/root/ttc-vgpu48-runtime/e1-engine/bin:/usr/local/cuda/bin:/root/miniconda3/bin:$PATH"
cd "$job"
exec 8>host.lock
flock -n 8
trap 'printf "%s\n" "$?" >host.exit' EXIT
"$python" -B -u continue_full_e2.py --base "$base" --output "$job"
"$python" -B -u publish_continuation.py "$job" | tee published.json
printf '%s\n' 'Four model pairs verified and published' >stage
