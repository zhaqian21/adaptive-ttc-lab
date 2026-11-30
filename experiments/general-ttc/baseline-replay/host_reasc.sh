#!/usr/bin/env bash
set -Eeuo pipefail

job=$(realpath "$1")
repo=$(realpath "$2")
prior=$(realpath "$3")
project=$(dirname "$prior")
pr_number=$4
py=/root/ttc-vgpu48-runtime/e1-engine/bin/python
runner=experiments/general-ttc/baseline-replay
result=experiments/general-ttc/results/e2-reasc-replay
branch=codex/e2-reasc-replay
remote_repo=zhaqian21/adaptive-ttc-lab
qwen="$project/vgpu48/models/Qwen2.5-7B-Instruct"
llama="$project/general-ttc/models-next/Llama-3.1-8B-Instruct/359efdbb8af05b788a4ad4185215c6b8caa9052c"

export GODEBUG=http2client=0
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1
export PYTHONPATH="$job/calibration-deps${PYTHONPATH:+:$PYTHONPATH}"
exec 9>"$job/host.lock"
flock -n 9
trap 'code=$?; printf "%s\n" "$code" >"$job/host.exit"' EXIT
cd "$repo"

git_remote() {
    git -c http.version=HTTP/1.1 -c credential.helper= -c 'credential.helper=!gh auth git-credential' "$@"
}

test "$(cat "$job/calibration.exit")" = 0
test -s "$job/inputs/inputs.json"
echo "Waiting for the full E2 results and their PR, then for the GPU."
while true; do
    pipeline=$(cat "$prior/pipeline.exit" 2>/dev/null || :)
    archive=$(cat "$prior/archive.exit" 2>/dev/null || :)
    if [[ -n $pipeline && $pipeline != 0 || -n $archive && $archive != 0 ]]; then
        echo "Prior experiment or publication failed: pipeline=$pipeline archive=$archive" >&2
        exit 1
    fi
    if [[ $pipeline == 0 && $archive == 0 ]]; then
        break
    fi
    sleep 30
done
test -s "$prior/published.txt"
if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
    echo "Waiting for the GPU processes to exit."
    until [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 30; done
fi

for model in qwen llama; do
    model_path=$qwen
    if [[ $model == llama ]]; then model_path=$llama; fi
    "$py" -B "$runner/reasc_score.py" --model "$model" --model-path "$model_path" \
        --inputs "$job/inputs" --output-dir "$job/smoke" --limit 8
    "$py" -B "$runner/reasc_score.py" --model "$model" --model-path "$model_path" \
        --inputs "$job/inputs" --output-dir "$job/confidence" 2>&1 | tee "$job/$model.log"
done

"$py" -B "$runner/reasc_replay.py" --inputs "$job/inputs" --confidence "$job/confidence" --output-dir "$result"
"$py" -B "$runner/reasc_replay.py" --inputs "$job/inputs" --confidence "$job/confidence" --output-dir "$job/verification"
cmp "$result/SHA256SUMS" "$job/verification/SHA256SUMS"
(cd "$result" && sha256sum -c SHA256SUMS)

git add -- "$result"
git diff --cached --check
if ! git diff --cached --quiet; then
    git -c user.name=QianZha -c user.email=154516098+zhaqian21@users.noreply.github.com \
        commit -m 'Archive full ReASC same-pool replay results'
fi
git_remote push origin "HEAD:refs/heads/$branch"
head=$(git rev-parse HEAD)
test "$(gh pr view "$pr_number" --repo "$remote_repo" --json headRefOid --jq .headRefOid)" = "$head"
gh api "repos/$remote_repo/contents/$result/SHA256SUMS?ref=$head" --jq .content | base64 -d >"$job/github-checksums"
cmp "$result/SHA256SUMS" "$job/github-checksums"
if [[ $(gh pr view "$pr_number" --repo "$remote_repo" --json isDraft --jq .isDraft) == true ]]; then
    gh pr ready "$pr_number" --repo "$remote_repo"
fi
gh pr view "$pr_number" --repo "$remote_repo" --json url,headRefOid,isDraft >"$job/published.json"
echo "ReASC archive verified on GitHub."

# The existing shutdown checks still validate the full E2 PR before poweroff.
if [[ -f "$job/continue-prior-shutdown" ]]; then
    "$py" -B "$prior/shutdown_after_pr.py"
fi
