#!/usr/bin/env bash
set -euo pipefail
base=/root/autodl-tmp/adaptive-ttc-lab
job=$base/gpqa-truncation-extension-20261129
previous=$base/gpqa-truncation-repair-20261129
baseline=$base/gpqa-fresh-e2-20261129/pools
py=/root/ttc-vgpu48-runtime/e1-prm/bin/python
engine=/root/ttc-vgpu48-runtime/e1-engine/bin
export PATH="$engine:/usr/local/cuda/bin:/root/miniconda3/bin:$PATH"
exec 9>"$job/pipeline.lock"
flock -n 9
pid=""
cleanup() {
    code=$?
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then kill -TERM "$pid" || true; fi
    printf '%s\n' "$code" >"$job/pipeline.exit"
}
trap cleanup EXIT
echo "Waiting for 8,192-token repair scoring."
while [ ! -s "$previous/pipeline.exit" ]; do sleep 5; done
test "$(cat "$previous/pipeline.exit")" = 0
for model in qwen llama; do
    if [ "$model" = qwen ]; then
        weight="$base/vgpu48/models/Qwen2.5-7B-Instruct"
        alias=published-qwen25
    else
        weight="$base/general-ttc/models-next/Llama-3.1-8B-Instruct/359efdbb8af05b788a4ad4185215c6b8caa9052c"
        alias=published-llama31
    fi
    if [ ! -s "$job/checkpoints/$model-profile.json" ]; then
        "$engine/vllm" serve "$weight" --host 127.0.0.1 --port 19520 --served-model-name "$alias" \
          --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 32768 --max-num-seqs 16 \
          --max-num-batched-tokens 16384 --gpu-memory-utilization 0.95 --enable-prefix-caching \
          --generation-config vllm </dev/null >"$job/logs/$model.log" 2>&1 9>&- &
        pid=$!
        for ((i=0; i<160; i++)); do
            if curl -sf --max-time 3 http://127.0.0.1:19520/v1/models >/dev/null; then break; fi
            kill -0 "$pid"
            sleep 2
        done
        curl -sf --max-time 4 http://127.0.0.1:19520/version >"$job/logs/$model-version.json"
        "$py" -B -u "$job/code/gpqa-replay/extend_repair.py" generate --model "$model" \
          --baseline "$baseline" --previous "$previous/merged" --checkpoints "$job/checkpoints" \
          --engine-log "$job/logs/$model.log" --max-num-seqs 16
        kill -TERM "$pid"
        wait "$pid" || true
        pid=""
    fi
done
"$py" -B "$job/code/gpqa-replay/extend_repair.py" merge --baseline "$baseline" --previous "$previous/merged" \
  --checkpoints "$job/checkpoints" --output "$job/merged"
export PYTHONPATH="$base/general-ttc/e2-transfer/dprm-deps:$base/general-ttc/python-deps"
for prm in versa dprm; do
    modeldir="$base/general-ttc/models"
    if [ "$prm" = dprm ]; then modeldir="$base/general-ttc/models-next"; fi
    "$py" -B -u "$job/code/gpqa-replay/score.py" --pool-dir "$job/merged" --output-dir "$job/scores" \
      --scorer "$prm" --models "$modeldir" --candidate-selection "$job/merged/selection.json" --max-context 32768
done
