#!/usr/bin/env bash
set -euo pipefail

job=$(cd "$1" && pwd)
base=$(dirname "$job")
engine=/root/ttc-vgpu48-runtime/e1-engine/bin/python
scoring=/root/ttc-vgpu48-runtime/e1-prm/bin/python
export PATH="/root/ttc-vgpu48-runtime/e1-engine/bin:/usr/local/cuda/bin:/root/miniconda3/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH="$job/shared:$job/framework:$base/reasc-20261130/calibration-deps"
scoring_path="$PYTHONPATH:$base/general-ttc/e2-transfer/dprm-deps:$base/general-ttc/python-deps"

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
        printf '%s failed %s attempt %s\n' "$(date -Is)" "$stage" "$attempt" >> events.log
        if [ "$attempt" -lt 3 ]; then sleep 15; fi
    done
    return 1
}

for target in "$job/smoke" "$job"; do
    prefix=""
    if [ "$target" != "$job" ]; then prefix=smoke-; fi
    for model in qwen llama; do
        run_stage "${prefix}generate-$model" "$engine" -B "$job/code/run.py" generate --job "$target" --name "$model"
    done
    for scorer in dprm versa; do
        run_stage "${prefix}score-$scorer" env PYTHONPATH="$scoring_path" \
            "$scoring" -B "$job/code/run.py" score --job "$target" --name "$scorer"
    done
    if [ "$target" != "$job" ]; then
        run_stage check-smoke "$engine" -B "$job/code/run.py" check --job "$target"
    fi
done
run_stage replay "$engine" -B "$job/code/run.py" replay --job "$job"
run_stage publish "$engine" -B "$job/code/run.py" publish --job "$job"
printf '%s\n' complete > stage
