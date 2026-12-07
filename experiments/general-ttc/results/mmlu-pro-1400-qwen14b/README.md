# Qwen2.5-14B-Instruct Scaling Evaluation on MMLU-Pro 1,400

1,400 frozen MMLU-Pro questions (14 categories x 100). `Qwen/Qwen2.5-14B-Instruct` (BF16, `max_model_len=4096`, `max_tokens=1024`, `K=10`) scored by frozen `dPRM` (7B) and `VersaPRM` (8B).

| Model pair | E1 | Fixed-10 vote | Fixed-10 min | Equal-token fixed K | **Five-way + min** | Five-way + mean | Five-way + wvote-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen14b-dprm | 61.57% / 0.76M / 0 | 65.71% / 7.60M / 0 | 69.71% / 14.88M / 14,000 | 69.00% / 9.23M / 8,672 | **69.79% / 9.22M / 5,760** | 69.36% / 9.22M / 5,760 | 68.93% / 9.22M / 5,760 |
| qwen14b-versa | 61.57% / 0.76M / 0 | 65.71% / 7.60M / 0 | 68.36% / 14.54M / 14,000 | 68.00% / 9.03M / 8,680 | **68.64% / 9.03M / 5,760** | **69.21% / 9.03M / 5,760** | 68.00% / 9.03M / 5,760 |

Cells show accuracy (micro = macro), total tokens (generation input + output + PRM input), and PRM calls.

## Key Findings

- **Weak-to-strong PRM verification holds at 14B**: Both frozen 7B/8B PRMs significantly outperform 14B 10-sample majority voting (`+4.08 pp`, McNemar $p < 10^{-4}$ for dPRM; `+2.93 pp`, $p = 0.0002$ for VersaPRM).
- **Zero-loss early stopping at 14B**: Five-way agreement triggers on **58.86%** of questions (`824/1,400`) with **80.22%** accuracy, cutting **38.0%** total tokens and **58.9%** PRM calls while slightly exceeding Fixed-10 `min` (`+0.08 pp` dPRM, `+0.28 pp` VersaPRM) and outperforming equal-token fixed-K (`+0.79 pp` dPRM, `+0.64 pp` VersaPRM).
- **Files**: [comparison.csv](comparison.csv) · [summary.json](summary.json) · [dataset.json](dataset.json) · [sources.json](sources.json) · [SHA256SUMS](SHA256SUMS)
