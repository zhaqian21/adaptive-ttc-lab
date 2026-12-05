# MMLU-Pro Full (12,032 Questions) — Qwen2.5-14B-Instruct + dPRM

Full 12,032-question MMLU-Pro evaluation scaling our generator to **`Qwen/Qwen2.5-14B-Instruct`** (`K=10` candidates/question, 120,320 total candidates) scored with frozen **`dongboklee/dPRM-qwen`** (`Qwen3-8B` LoRA PRM).

## Provenance & Artifacts
- **Questions 1–1,400**: Merged verbatim from PR #72 (`codex/mmlu-pro-1400-qwen14b`, generated & scored on RTX 4090 48G).
- **Questions 1,401–12,032 (10,632 remaining)**: Generated on Google Colab A100 40G (`vLLM`, `K=10`, identical prompt/decoding config) and scored with `dPRM` on Colab A100/L4 (`collect.py` + `prm_batch.py`).
- **Full Replay Pool**: Archived on Google Drive at `MyDrive/adaptive-ttc-lab/mmlu-pro-full-qwen14b/final_12032_results/qwen14b-full-12032-dprm-replay-pool.jsonl.gz` (120,320 candidate records).
- **Stage 3 (`VersaPRM`)**: Deferred to a follow-up run; all 106,320 generated candidates remain persisted on Google Drive for seamless scoring later.

## Headline Results (`N = 12,032`)
- **Pass@10**: `81.97%`
- **Stop-5 Agreement Rate**: `56.67%` (`83.18%` accuracy on stopped questions)
- **Compute Savings of `AGPV (m=5, γ=3)` vs `Fixed-10`**: **`-36.07%` total tokens**, **`-56.67%` PRM calls**

| Policy | Accuracy (%) | Correct / 12,032 | Total Tokens (M) | PRM Calls |
| :--- | ---: | ---: | ---: | ---: |
| `e1` (Single Sample) | 62.80 | 7,556 | 6.68 | 0 |
| `fixed10-vote` (Maj@10) | 67.45 | 8,116 | 66.95 | 0 |
| `stop5-vote` | 67.45 | 8,116 | 50.62 | 0 |
| `equal-token-fixed-k` (`K≈6.40`) | 72.80 | 8,759 | 83.80 | 76,972 |
| `stop5-wvote-min` (`γ=1`) | 72.67 | 8,744 | 83.80 | 52,140 |
| `stop5-mean` | 72.72 | 8,750 | 83.80 | 52,140 |
| `stop5-min` (`γ=∞`) | 73.20 | 8,807 | 83.80 | 52,140 |
| **`stop5-agpv-g3` (`AGPV`, `m=5, γ=3`)** | **73.32** | **8,822** | **83.80** | **52,140** |
| `fixed10-mean` | 73.13 | 8,799 | 131.09 | 120,320 |
| `fixed10-min` | 73.75 | 8,873 | 131.09 | 120,320 |
| `fixed10-agpv-g3` (`γ=3`) | 73.88 | 8,889 | 131.09 | 120,320 |

## Exact McNemar Significance Tests (`N = 12,032`)
| Comparison | Δ Acc (pp) | Wins / Losses | Exact two-sided p-value |
| :--- | ---: | ---: | ---: |
| **`stop5-agpv-g3` vs `equal-token-fixed-k`** | **+0.52** | **223 / 160** | **`0.00150`** |
| **`stop5-agpv-g3` vs `fixed10-vote`** | **+5.87** | **932 / 226** | **`3.55e-102`** |
| `stop5-agpv-g3` vs `stop5-min` | +0.12 | 79 / 64 | `0.2416` |
| `stop5-agpv-g3` vs `fixed10-min` | -0.42 | 100 / 151 | `0.00155` |
| `stop5-min` vs `equal-token-fixed-k` | +0.40 | 176 / 128 | `0.00693` |
| `stop5-min` vs `fixed10-vote` | +5.74 | 975 / 284 | `6.21e-89` |

## Key Takeaway
Scaling to `Qwen2.5-14B-Instruct` on the full 12,032-question MMLU-Pro benchmark confirms our main ACL claim without retuning any hyperparameter:
1. **`AGPV (m=5, γ=3)`** significantly outperforms the token-matched **`Equal-token Fixed-K`** baseline by **`+0.52 pp`** (`p = 0.0015`) while using **`32.3%` fewer PRM calls** than Equal-token Fixed-K and **`56.7%` fewer PRM calls** / **`36.1%` fewer tokens** than Fixed-10.
2. Power-min aggregation (`γ=3`) consistently beats `min-step` (`γ=∞`), `wvote-min` (`γ=1`), and `mean-step` under both adaptive (`stop5`) and full (`fixed10`) verification regimes.
