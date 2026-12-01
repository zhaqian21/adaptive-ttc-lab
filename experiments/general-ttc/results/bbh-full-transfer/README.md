# BBH full candidate replay

6,511 frozen questions across 27 files and 23 task families.
Five-way exact answer agreement is the primary policy. It skips scoring when all five valid answers agree, and otherwise ranks ten trajectories by their lowest step score.
The three ablations disable early stopping, substitute mean step score, or substitute majority vote.
Equal-token fixed-K uses a deterministic mixture of two adjacent K values, selected by costs before reading correctness.
The ReASC variants reuse the MMLU-Pro normalization and thresholds. The reported costs come from candidate replay.

| Model pair | Fixed 10 + minimum | Five-way + minimum | Five-way + mean | Five-way + vote | Equal-token fixed K |
|---|---:|---:|---:|---:|---:|
| qwen-dprm | 67.92% / 34,088,621 / 65,110 | 67.69% / 23,860,416 / 34,620 | 67.70% / 23,860,416 / 34,620 | 64.26% / 14,454,040 / 0 | 67.53% / 23,860,394 / 45,493 |
| qwen-versa | 67.46% / 33,827,003 / 65,110 | 67.36% / 23,733,584 / 34,620 | 67.21% / 23,733,584 / 34,620 | 64.26% / 14,454,040 / 0 | 66.98% / 23,733,567 / 45,586 |
| llama-dprm | 71.34% / 55,173,739 / 65,110 | 71.42% / 46,472,408 / 47,420 | 71.83% / 46,472,408 / 47,420 | 69.76% / 26,011,095 / 0 | 71.17% / 46,472,370 / 54,857 |
| llama-versa | 69.34% / 54,741,354 / 65,110 | 69.50% / 46,124,774 / 47,420 | 69.62% / 46,124,774 / 47,420 | 69.76% / 26,011,095 / 0 | 69.05% / 46,124,608 / 54,875 |

Cells show micro accuracy, total tokens, and PRM calls. The CSV also includes the 23-task macro average, all task groups and both answer formats.
Three source targets lack an exact displayed option. Their original targets and question IDs remain in the full denominator.

[Full results](comparison.csv) · [Frozen question manifest](dataset.json) · [Run settings](sources.json)
