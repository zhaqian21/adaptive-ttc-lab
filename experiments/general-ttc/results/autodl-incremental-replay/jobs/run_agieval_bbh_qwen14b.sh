#!/usr/bin/env bash
set -euo pipefail
echo "[$(date -Is)] === STARTING AGIEVAL QWEN14B ==="
bash /root/autodl-tmp/adaptive-ttc-lab/agieval-qwen14b-20261206/code/host.sh /root/autodl-tmp/adaptive-ttc-lab/agieval-qwen14b-20261206
echo "[$(date -Is)] === FINISHED AGIEVAL QWEN14B ==="
echo "[$(date -Is)] === STARTING BBH QWEN14B ==="
bash /root/autodl-tmp/adaptive-ttc-lab/bbh-qwen14b-20261206/code/host.sh /root/autodl-tmp/adaptive-ttc-lab/bbh-qwen14b-20261206
echo "[$(date -Is)] === FINISHED BBH QWEN14B ==="
echo "[$(date -Is)] === ALL DONE ==="
