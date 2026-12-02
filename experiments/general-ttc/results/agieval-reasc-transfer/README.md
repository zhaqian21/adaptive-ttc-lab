# AGIEval v1.1 frozen-rule results

1,865 source-deduplicated English non-mathematics questions. 
Two independently generated ten-candidate pools, each scored by both PRMs. The weighted 5→10 gate is frozen from PR #68.
The fixed-K mixture matches the weighted 5→10 token budget using costs and a deterministic question order.
Token usage includes generation input, generation output and PRM input. These are replay statistics.

| Model pair | Fixed K=10 | Five-way agreement | ReASC 5→10 | Token-matched fixed K |
|---|---:|---:|---:|---:|
| qwen-dprm | 65.84% / 22,054,825 / 18,650 | 65.63% / 13,177,569 / 8,810 | 65.58% / 12,919,963 / 8,560 | 65.20% / 12,919,830 / 10,922 |
| qwen-versa | 61.98% / 22,005,637 / 18,650 | 61.88% / 13,157,243 / 8,810 | 61.88% / 12,900,267 / 8,560 | 61.72% / 12,899,946 / 10,929 |
| llama-dprm | 64.77% / 26,783,504 / 18,650 | 64.56% / 20,043,348 / 12,720 | 63.75% / 18,711,117 / 11,450 | 64.99% / 18,711,109 / 13,037 |
| llama-versa | 58.34% / 26,726,763 / 18,650 | 58.34% / 20,009,419 / 12,720 | 58.02% / 18,683,278 / 11,450 | 58.45% / 18,682,564 / 13,046 |

Cells show accuracy, token count, and PRM calls.

[Full task table](comparison.csv) · [Source revisions](sources.json) · [Dataset manifest](dataset.json)

Compact pools and per-question predictions are included here. Raw trajectories and raw token logprobs are separately indexed by the server archive manifest.
