# MMLU-Pro Full (12,032 Questions) — Qwen2.5-14B-Instruct + Dual PRM (`dPRM` & `VersaPRM`)

Full **12,032-question** MMLU-Pro evaluation scaling our generator to **`Qwen/Qwen2.5-14B-Instruct`** (`K=10` candidates/question, 120,320 total candidates) scored with BOTH frozen PRMs:
- **`dongboklee/dPRM-qwen`** (`Qwen3-8B` LoRA PRM)
- **`UW-Madison-Lee-Lab/VersaPRM`** (`Llama-PRM800K` LoRA PRM)

## Provenance & Artifacts
- **Questions 1–1,400**: Merged verbatim from PR #72 (`codex/mmlu-pro-1400-qwen14b`, RTX 4090 48G).
- **Questions 1,401–12,032 (10,632 remaining)**: Generated on Google Colab A100 40G (`vLLM`, `K=10`, identical prompt/decoding config); `dPRM` scored on Colab A100/L4 (`collect.py` + `prm_batch.py`), `VersaPRM` scored on Colab A100 40G (`collect.py` exact sequential mode).
- **Full Dual-PRM Replay Pool**: Archived on Google Drive at `MyDrive/adaptive-ttc-lab/mmlu-pro-full-qwen14b/final_12032_results/qwen14b-full-12032-replay-pool.jsonl.gz` and `summary_12032.json`.

## Headline Results (`N = 12,032`)
- **Pass@10**: `81.97%`
- **Stop-5 Agreement Rate**: `56.67%` (`83.18%` accuracy on stopped questions)
- **Compute Savings of `AGPV (m=5, γ=3)` vs `Fixed-10`**: **`-36.0%` total tokens**, **`-56.67%` PRM calls**

| Policy | `+ dPRM` Acc (%) | `+ VersaPRM` Acc (%) | Tokens (`dPRM` / `Versa`, M) | PRM Calls |
| :--- | ---: | ---: | ---: | ---: |
| `e1` (Single Sample) | 62.80 | 62.80 | 6.68 / 6.68 | 0 |
| `fixed10-vote` (Maj@10) | 67.45 | 67.45 | 66.95 / 66.95 | 0 |
| `stop5-vote` | 67.45 | 67.45 | 50.62 / 50.62 | 0 |
| `equal-token-fixed-k` (`K≈6.40`) | 72.80 | 71.43 | 83.80 / 81.91 | 76,972 / 77,047 |
| `stop5-wvote-min` (`γ=1`) | 72.67 | 71.02 | 83.80 / 81.91 | 52,140 |
| `stop5-mean` | 72.72 | 71.78 | 83.80 / 81.91 | 52,140 |
| `stop5-min` (`γ=∞`) | 73.20 | 71.71 | 83.80 / 81.91 | 52,140 |
| **`stop5-agpv-g3` (`AGPV`, `m=5, γ=3`)** | **73.32** | **71.93** | **83.80 / 81.91** | **52,140** |
| `fixed10-min` (Full 10) | 73.75 | 72.01 | 131.09 / 127.93 | 120,320 |

## Exact McNemar Significance Tests (`N = 12,032`)

### `Qwen2.5-14B + dPRM`
| Comparison | Δ Acc (pp) | Wins / Losses | Exact two-sided p-value |
| :--- | ---: | ---: | ---: |
| **`stop5-agpv-g3` vs `equal-token-fixed-k`** | **+0.52** | **223 / 160** | **`0.00150`** |
| **`stop5-agpv-g3` vs `fixed10-vote`** | **+5.87** | **932 / 226** | **`3.55e-102`** |
| `stop5-agpv-g3` vs `stop5-min` | +0.12 | 79 / 64 | `0.2416` |
| `stop5-agpv-g3` vs `fixed10-min` | -0.43 | 100 / 151 | `0.00155` |
| `stop5-min` vs `equal-token-fixed-k` | +0.40 | 176 / 128 | `0.00693` |

### `Qwen2.5-14B + VersaPRM`
| Comparison | Δ Acc (pp) | Wins / Losses | Exact two-sided p-value |
| :--- | ---: | ---: | ---: |
| **`stop5-agpv-g3` vs `equal-token-fixed-k`** | **+0.50** | **271 / 210** | **`0.00617`** |
| **`stop5-agpv-g3` vs `fixed10-min`** | **-0.08** | **164 / 173** | **`0.6631` (n.s.)** |
| `stop5-min` vs `equal-token-fixed-k` | +0.28 | 206 / 172 | `0.0895` |

## Key Takeaways
1. **Zero-retuning scaling to 14B**: With hyperparameters frozen (`m=5, γ=3`) from 7B/8B offline analysis, **`AGPV`** significantly outperforms token-matched **`Equal-token Fixed-K`** on BOTH PRMs (**`+0.52 pp`, `p=0.0015`** on `dPRM`; **`+0.50 pp`, `p=0.0062`** on `VersaPRM`) while saving **`36.0%` tokens** and **`56.7%` PRM calls** vs `Fixed-10`.
2. **Power-min (`γ=3`) is critical under noisier PRMs**: On `14B + VersaPRM`, plain `stop5-min` yields a non-significant `+0.28 pp` (`p=0.0895`) vs `Equal-token Fixed-K`, whereas `AGPV (γ=3)` boosts the gain to **`+0.50 pp` (`p=0.0062`)** and matches full `Fixed-10` within `-0.08 pp` (`p=0.6631`).
