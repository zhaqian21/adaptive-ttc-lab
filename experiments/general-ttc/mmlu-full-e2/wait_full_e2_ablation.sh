#!/usr/bin/env bash
set -euo pipefail
job=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(dirname -- "$job")
parent="$project/mmlu-pro-full-e2-no-stop-20261201"
baseline="$project/mmlu-pro-full-e2-20261130"
e1="$project/mmlu-pro-full-e1-20261129"
python=/root/ttc-vgpu48-runtime/e1-prm/bin/python
export PATH="/root/miniconda3/bin:$PATH"
cd "$job"
flags=(
  --baseline "$baseline/results" --baseline-code "$baseline"
  --continuation "$parent/results" --history "$job/inputs/history"
  --parquet "$e1/inputs/mmlu-pro-test.parquet"
  --frozen "$project/general-ttc/mmlu-pro-1400.json"
  --output "$job/results"
)
if [[ "$#" == 1 && "$1" == '--check' ]]; then
  "$python" -B -u replay_full_e2_ablation.py --check "${flags[@]}"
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
stage 'Waiting for all four fixed-K=10 continuation groups'
until commit=$("$python" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["headRefOid"])' "$parent/published.json" 2>/dev/null); do
  if [[ -s "$parent/host.exit" && "$(cat "$parent/host.exit")" != 0 ]]; then
    if [[ -s "$parent/results/SHA256SUMS" ]]; then
      stage 'Continuation results exist; verifying and retrying its PR publication'
      if (
        flock -n 8 || exit 1
        "$python" -B -u "$parent/publish_continuation.py" "$parent" >parent-publication.json &&
          mv -- parent-publication.json "$parent/published.json"
      ) 8>"$parent/host.lock"; then
        continue
      fi
    else
      stage 'Continuation exited before final checksums; waiting for its resume'
    fi
  fi
  sleep 30
done
test "$commit" != ''
stage 'Verifying four full candidate pools and replaying seven methods'
"$python" -B -u replay_full_e2_ablation.py --continuation-commit "$commit" "${flags[@]}"
stage 'Publishing audited replay results to GitHub'
for attempt in 1 2 3; do
  if "$python" -B -u publish_full_e2_ablation.py "$job" "$parent" >published.tmp; then
    mv -- published.tmp published.json
    cat published.json
    stage 'Four pairs and seven conditions verified and published'
    exit
  fi
  sleep "$((attempt * 30))"
done
stage 'Replay complete; GitHub publication needs attention'
exit 1
