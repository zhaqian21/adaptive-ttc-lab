#!/usr/bin/env bash
set -Eeuo pipefail
job=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(dirname -- "$job")
prior="$project/mmlu-pro-full-e2-replay-20261201"
continuation="$project/mmlu-pro-full-e2-no-stop-20261201"
python=/root/ttc-vgpu48-runtime/e1-engine/bin/python
export PATH="/root/miniconda3/bin:$PATH"
export PYTHONPATH="$project/reasc-20261130/calibration-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 GODEBUG=http2client=0
cd "$job"
if [[ "$#" == 1 && "$1" == '--check' ]]; then
    "$python" -B -u full_reasc_run.py --base "$project" --job "$job" check
    exit
fi
exec 9>host.lock
flock -n 9
trap 'printf "%s\n" "$?" >host.exit' EXIT
rm -f host.exit
stage() {
    if [[ ! -f stage || "$(cat stage)" != "$1" ]]; then
        printf '%s\n' "$1" >stage
        printf '%s %s\n' "$(date +%FT%T%z)" "$1"
    fi
}
stage 'Waiting for the seven-method full MMLU-Pro replay'
until "$python" -B -c 'import json,sys; assert json.load(open(sys.argv[1]))["headRefOid"]' \
    "$prior/published.json" 2>/dev/null; do
    if [[ -s "$prior/host.exit" && "$(cat "$prior/host.exit")" != 0 ]]; then
        if [[ -s "$prior/results/SHA256SUMS" ]]; then
            stage 'Seven-method replay complete; retrying publication'
            if (
                flock -n 8 || exit 1
                "$python" -B -u "$prior/publish_full_e2_ablation.py" "$prior" "$continuation" >prior-published.json &&
                    mv -- prior-published.json "$prior/published.json"
            ) 8>"$prior/host.lock"; then
                continue
            fi
        else
            stage 'Seven-method replay exited before verification; waiting for its resume'
        fi
    fi
    sleep 30
done
if [[ ! -s "$job/results/SHA256SUMS" ]]; then
    stage 'Recovering the original prompts and ten candidate texts per question'
    "$python" -B -u full_reasc_run.py --base "$project" --job "$job" prepare
    wait_gpu() {
        while true; do
            if active=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) && [[ -z "$active" ]]; then
                break
            fi
            sleep 30
        done
    }
    for model in qwen llama; do
        stage "Waiting for idle GPU before benchmarking $model"
        wait_gpu
        for attempt in 1 2 3; do
            stage "Benchmarking $model confidence batch sizes (attempt $attempt)"
            if "$python" -B -u full_reasc_run.py --base "$project" --job "$job" tune --model "$model" \
                2>&1 | tee -a "$model-benchmark.log"; then
                break
            fi
            if [[ "$attempt" == 3 ]]; then
                stage "$model batch benchmark failed; results retained"
                exit 1
            fi
            sleep 20
        done
    done
    for model in qwen llama; do
        stage "Waiting for idle GPU before scoring $model"
        wait_gpu
        for attempt in 1 2 3; do
            stage "Scoring $model confidence (attempt $attempt)"
            if "$python" -B -u full_reasc_run.py --base "$project" --job "$job" score --model "$model" \
                2>&1 | tee -a "$model.log"; then
                break
            fi
            if [[ "$attempt" == 3 ]]; then
                stage "$model confidence scoring failed; checkpoints retained"
                exit 1
            fi
            sleep 20
        done
    done
    stage 'Calibrating and replaying ReASC on all four model combinations'
    "$python" -B -u full_reasc_run.py --base "$project" --job "$job" replay
fi
stage 'Publishing audited ReASC results to GitHub'
for attempt in 1 2 3; do
    if "$python" -B -u publish_full_reasc.py --base "$project" --job "$job" >published.tmp; then
        mv -- published.tmp published.json
        cat published.json
        stage 'All four ReASC combinations verified and published'
        exit
    fi
    sleep "$((attempt * 30))"
done
stage 'ReASC complete; GitHub publication needs attention'
exit 1
