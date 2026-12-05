#!/usr/bin/env bash
set -euo pipefail

job=$(cd "$1" && pwd)
base="/root/autodl-tmp/adaptive-ttc-lab"
engine=/root/ttc-vgpu48-runtime/e1-engine/bin/python
scoring=/root/ttc-vgpu48-runtime/e1-prm/bin/python
export PATH="/root/ttc-vgpu48-runtime/e1-engine/bin:/usr/local/cuda/bin:/root/miniconda3/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

cd "$job"
mkdir -p logs
exec 9>host.lock
flock -n 9
printf '%s\n' "$$" > host.pid
trap 'result=$?; printf "%s\n" "$result" > host.exit; printf "%s exit %s\n" "$(date -Is)" "$result" >> events.log' EXIT
rm -f host.exit

run_stage() {
    local stage=$1
    shift
    printf '%s\n' "$stage" > stage
    printf '%s start %s\n' "$(date -Is)" "$stage" >> events.log
    local attempt
    for attempt in 1 2 3; do
        if "$@" >> "logs/$stage.log" 2>&1; then
            printf '%s done %s\n' "$(date -Is)" "$stage" >> events.log
            return
        fi
        printf '%s retry %s attempt %s\n' "$(date -Is)" "$stage" "$attempt" >> events.log
        if [ "$attempt" -lt 3 ]; then sleep 15; fi
    done
    return 1
}

run_stage "generate-qwen14b" env PYTHONPATH="$job/framework" "$engine" -B "$job/code/collect.py" collect --job "$job" --name qwen14b
for scorer in dprm versa; do
    run_stage "score-$scorer" env PYTHONPATH="$job/framework:$base/general-ttc/e2-transfer/dprm-deps:$base/general-ttc/python-deps" \
        "$scoring" -B "$job/code/collect.py" score --job "$job" --name "$scorer"
done
printf '%s\n' complete > stage
