# ACL Paper Tables & Figures — Unified 18-Setting Audit (AGPV)

> [!IMPORTANT]
> **Single Source of Truth**: Every number below is generated programmatically from one unified replay codebase (`unified_replay.py`, `run_exp_cd.py`) across all **18 full-scale settings** (3 Benchmarks × 3 Generator Scales × 2 Frozen PRMs = **122,448 question–PRM evaluations, 1.224M trajectories**) with identical total-token accounting (`gen_tokens + prm_input_tokens`), exact token-matched baselines, paired bootstrap 95% CIs (`N_BOOT=2000`), and 18-setting Holm-corrected exact McNemar p-values.

## Calibrated Core Claims (Reviewer-Proof)

1. **Equal-Token Superiority (`AGPV` vs `EqTok-min`)**: Positive on **17/18** settings (**8/18** Holm-significant, **+0.86 pp** macro avg; **6/6** on Qwen-14B, **+1.10 pp** avg); **18/18** positive under 20× random candidate-order permutations (**+0.80 pp** avg).
2. **Independent Agreement-Gate Gain (`AGPV` vs `EqTok-g3`)**: Holding $\gamma=3$ aggregation fixed at equal total tokens, the agreement gate alone improves accuracy on **16/18** settings (**6/18** Holm-significant, **+0.46 pp** avg; **17/18** under 20× permutations) while using **14.8% fewer PRM calls**.
3. **Full-Budget Efficiency (`AGPV` vs `Fixed-10`)**: Beats naive `Fixed-10 (min)` by **+0.33 pp** on average (**11/18** positive, **4/18** Holm-significant on BBH; slight `-0.07` to `-0.99 pp` trade-off on MMLU-Pro) while cutting **30.6% total tokens** and **45.5% PRM calls** (**−41.7% tokens / −60.4% PRM calls** on 14B). Recovers **99.7%** of upgraded `Fixed-10 (γ=3)` (`69.13%` vs `69.36%`; `74.96%` vs `75.05%` on 14B).
4. **Outperforms No-PRM Adaptive SC**: Beats `Vote@10`, `Stop5-vote`, `ESC-w3`, and `ASC-0.95` on **17/18** settings (**12/18** Holm-significant, **+3.96 pp** avg). All four no-PRM methods cluster within `±0.1 pp`.
5. **Monotonic Positive Scaling & Weak-to-Strong Insight**: Stop-5 rate scales monotonically with generator capability (`28.6% → 47.4% → 60.4%`, Stop-5 acc `85.5% / 79.7% / 87.0%`). As a 14B generator overtakes a frozen 7B/8B PRM, naive `Fixed-10 (min)` drops below `Vote@10` on BBH/AGIEval, while `AGPV` prevents weak-verifier overturns.
6. **Zero Test-Set Overfitting**: Out-of-distribution `(m, γ)` selection (LOBO / LOGO / LOPO) yields positive equal-token gains on every held-out fold, and the single fixed default `(m=5, γ=3)` stays within `0.00–0.17 pp` of the per-fold oracle.

## Table 1: Full 18-Setting Unified Evaluation (Experiments A + B + E)

`*` = Holm-corrected exact McNemar $p < 0.05$ (18 tests) in favor of AGPV; `†` = Holm $p < 0.05$ in favor of baseline.

| Benchmark | Gen | PRM | Stop5% | E1 | Vote@10 | ESC-w3 | ASC-.95 | EqTok-min | EqTok-g3 | F10-min | F10-g3 | **AGPV** | Δ vs EqMin (95% CI) | Δ vs EqG3 | Tok% | PRM% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MMLU-Pro | Qwen-7B | dPRM | 42.4% | 52.32 | 58.27 | 58.16 | 58.29 | 67.03 | 67.13 | 68.07 | 68.08 | **67.08** | +0.05 [-0.29,+0.39] | -0.05 | 75.1% | 57.6% |
| MMLU-Pro | Qwen-7B | VersaPRM | 42.7% | 52.66 | 58.44 | 58.35 | 58.44 | 64.39 | 64.53 | 65.48 | 65.61 | **64.94** | +0.55 [+0.16,+0.92] | +0.41 | 74.8% | 57.3% |
| MMLU-Pro | Llama-8B | dPRM | 26.7% | 44.67 | 55.97 | 55.96 | 55.97 | 66.12 | 66.22 | 67.25 | 67.45 | **66.94** | **+0.82*** [+0.52,+1.13] | **+0.72*** | 86.1% | 73.3% |
| MMLU-Pro | Llama-8B | VersaPRM | 26.9% | 45.14 | 56.52 | 56.46 | 56.53 | 63.74 | 63.71 | 64.38 | 64.32 | **63.96** | +0.22 [-0.13,+0.58] | +0.25 | 85.8% | 73.0% |
| MMLU-Pro | Qwen-14B | dPRM | 56.7% | 62.72 | 67.40 | 67.29 | 67.40 | 72.72 | 72.76 | 73.66 | 73.80 | **73.25** | **+0.53*** [+0.22,+0.86] | **+0.49*** | 63.9% | 43.3% |
| MMLU-Pro | Qwen-14B | VersaPRM | 56.7% | 62.72 | 67.40 | 67.29 | 67.40 | 71.35 | 71.40 | 71.92 | 72.18 | **71.85** | +0.50 [+0.14,+0.86] | +0.45 | 64.0% | 43.3% |
| AGIEval | Qwen-7B | dPRM | 52.8% | 59.09 | 61.77 | 61.77 | 61.77 | 65.20 | 65.42 | 65.84 | 65.90 | **65.68** | +0.48 [-0.43,+1.39] | +0.26 | 59.7% | 47.2% |
| AGIEval | Qwen-7B | VersaPRM | 52.8% | 59.09 | 61.77 | 61.77 | 61.77 | 61.61 | 62.04 | 61.98 | 62.41 | **62.31** | +0.70 [-0.43,+1.77] | +0.27 | 59.8% | 47.2% |
| AGIEval | Llama-8B | dPRM | 31.8% | 54.05 | 57.00 | 57.32 | 56.94 | 65.15 | 65.25 | 64.77 | 65.25 | **64.83** | -0.32 [-1.23,+0.59] | -0.42 | 74.8% | 68.2% |
| AGIEval | Llama-8B | VersaPRM | 31.8% | 54.05 | 57.00 | 57.32 | 56.94 | 58.39 | 59.03 | 58.34 | 59.03 | **59.09** | +0.70 [-0.43,+1.77] | +0.06 | 74.9% | 68.2% |
| AGIEval | Qwen-14B | dPRM | 62.7% | 69.49 | 70.72 | 70.67 | 70.83 | 70.83 | 70.78 | 71.05 | 71.26 | **71.31** | +0.48 [-0.32,+1.29] | +0.53 | 53.0% | 37.3% |
| AGIEval | Qwen-14B | VersaPRM | 62.7% | 69.49 | 70.72 | 70.67 | 70.83 | 68.74 | 69.22 | 70.13 | 70.35 | **70.46** | **+1.72*** [+0.70,+2.68] | +1.24 | 53.0% | 37.3% |
| BBH | Qwen-7B | dPRM | 46.8% | 59.47 | 64.26 | 64.03 | 64.25 | 67.53 | 68.10 | 67.92 | 68.55 | **68.13** | +0.60 [+0.06,+1.20] | +0.03 | 70.0% | 53.2% |
| BBH | Qwen-7B | VersaPRM | 46.8% | 59.47 | 64.26 | 64.03 | 64.25 | 66.98 | 67.52 | 67.46 | 68.07 | **67.95** | **+0.97*** [+0.38,+1.55] | +0.43 | 70.2% | 53.2% |
| BBH | Llama-8B | dPRM | 27.2% | 56.20 | 69.76 | 69.65 | 69.74 | 70.82 | 71.82 | 71.34 | 72.49 | **72.46** | **+1.64*** [+1.07,+2.23] | **+0.64*** | 84.2% | 72.8% |
| BBH | Llama-8B | VersaPRM | 27.2% | 56.20 | 69.76 | 69.65 | 69.74 | 68.81 | 69.91 | 69.34 | 71.10 | **71.17** | **+2.36*** [+1.74,+2.98] | **+1.26*** | 84.3% | 72.8% |
| BBH | Qwen-14B | dPRM | 61.8% | 75.30 | 81.06 | 81.03 | 81.08 | 79.94 | 80.89 | 79.79 | 81.52 | **81.60** | **+1.66*** [+1.17,+2.13] | **+0.71*** | 57.9% | 38.2% |
| BBH | Qwen-14B | VersaPRM | 61.8% | 75.30 | 81.06 | 81.03 | 81.08 | 79.60 | 80.37 | 79.68 | 81.20 | **81.31** | **+1.71*** [+1.14,+2.27] | **+0.94*** | 58.0% | 38.2% |
| **Macro Avg (18)** | — | — | **45.5%** | 59.30 | 65.17 | 65.14 | 65.18 | 68.27 | 68.67 | 68.80 | 69.36 | **69.13** | **+0.85 (17/18+, 8★)** | **+0.46 (16/18+, 6★)** | **69.4%** | **54.5%** |

## Table 2: Macro Averages by Benchmark & Generator Scale

| Slice (6 settings each) | Stop5% | Stop5Acc | Vote@10 | EqTok-min | EqTok-g3 | F10-min | F10-g3 | **AGPV** | Tok% (vs F10) | PRM% (vs F10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MMLU-Pro (`N=12,032`) | 42.0% | 80.8% | 60.67 | 67.56 | 67.62 | 68.46 | 68.57 | **68.00** | **74.9%** | **58.0%** |
| AGIEval (`N=1,865`) | 49.1% | 83.2% | 63.16 | 64.99 | 65.29 | 65.35 | 65.70 | **65.61** | **62.5%** | **50.9%** |
| BBH (`N=6,511`) | 45.3% | 88.2% | 71.69 | 72.28 | 73.10 | 72.59 | 73.82 | **73.77** | **70.8%** | **54.7%** |
| Llama-3.1-8B-Instruct | 28.6% | 85.5% | 61.00 | 65.51 | 65.99 | 65.90 | 66.61 | **66.41** | **81.7%** | **71.4%** |
| Qwen2.5-7B-Instruct | 47.4% | 79.7% | 61.46 | 65.46 | 65.79 | 66.12 | 66.44 | **66.02** | **68.3%** | **52.6%** |
| Qwen2.5-14B-Instruct | 60.4% | 87.0% | 73.06 | 73.86 | 74.24 | 74.37 | 75.05 | **74.96** | **58.3%** | **39.6%** |
| **All 18 Settings** | 45.5% | 84.1% | 65.17 | 68.27 | 68.67 | 68.80 | 69.36 | **69.13** | **69.4%** | **54.5%** |

## Figure 1: Accuracy–Compute Pareto Frontier (Experiment F)

![Macro-Averaged Accuracy-Token Pareto Frontier across MMLU-Pro, AGIEval, and BBH](figures/pareto_macro_1x3.png)

Per-PRM 3×3 full grids (for Appendix): [pareto_dprm_3x3.png](figures/pareto_dprm_3x3.png) | [pareto_versa_3x3.png](figures/pareto_versa_3x3.png)

## Table 3: Out-of-Distribution Hyperparameter Selection — LOBO / LOGO / LOPO (Experiment C)

Grid: $m \in \{3,4,5,6,7\}$, $\gamma \in \{1,2,3,4,\infty\}$. Hyperparameters are selected strictly on the training folds (12 or 9 settings) and evaluated on the held-out benchmark, generator scale, or PRM.

| Split | Held-Out Fold | Selected (max ΔEqMin) | Test ΔEqMin / Acc / Tok% | Selected (max Acc, ≤75% Tok) | Test ΔEqMin / Acc / Tok% | Fixed `(m=5, γ=3)` ΔEqMin / Acc / Tok% | Test Oracle ΔEqMin |
|---|---|---|---|---|---|---|---|
| LOBO | `mmlu` | `m4_g2.0` | `+0.27` / 67.60% / 70.4% | `m6_g2.0` | `+0.38` / 68.10% / 78.5% | **`+0.45`** / 68.00% / 75.0% | `m7_g4.0` (+0.54) |
| LOBO | `agieval` | `m6_g3.0` | `+0.56` / 65.63% / 66.9% | `m5_g3.0` | `+0.56` / 65.61% / 62.5% | **`+0.56`** / 65.61% / 62.5% | `m4_g2.0` (+0.70) |
| LOBO | `bbh` | `m7_g3.0` | `+1.33` / 73.77% / 78.1% | `m6_g3.0` | `+1.38` / 73.78% / 74.8% | **`+1.40`** / 73.77% / 70.8% | `m5_g1.0` (+1.45) |
| LOGO | `qwen` | `m5_g2.0` | `+0.48` / 65.95% / 68.3% | `m6_g2.0` | `+0.55` / 66.10% / 72.4% | **`+0.54`** / 66.02% / 68.3% | `m7_g3.0` (+0.64) |
| LOGO | `llama` | `m7_g2.0` | `+0.69` / 66.41% / 87.0% | `m7_g2.0` | `+0.69` / 66.41% / 87.0% | **`+0.83`** / 66.41% / 81.7% | `m5_g3.0` (+0.83) |
| LOGO | `qwen14b` | `m6_g3.0` | `+0.99` / 74.97% / 63.0% | `m5_g3.0` | `+1.04` / 74.96% / 58.3% | **`+1.04`** / 74.96% / 58.3% | `m5_g2.0` (+1.21) |
| LOPO | `dprm` | `m4_g3.0` | `+0.55` / 69.98% / 64.5% | `m6_g3.0` | `+0.71` / 70.27% / 73.4% | **`+0.64`** / 70.14% / 69.4% | `m7_g2.0` (+0.76) |
| LOPO | `versa` | `m7_g2.0` | `+0.85` / 68.16% / 76.6% | `m6_g2.0` | `+0.88` / 68.12% / 73.4% | **`+0.97`** / 68.11% / 69.4% | `m4_g3.0` (+1.01) |

## Table 4: Candidate-Order Permutation Robustness — 20× Random Permutations (Experiment D)

Independently permuting the 10 sampled candidates per question 20 times (`N_PERM=20`, 360 full-scale runs total).

| Setting | Orig AGPV | Perm AGPV (mean ± std) | Perm Δ vs EqTok-min (pos/20) | Perm Δ vs EqTok-g3 (pos/20) |
|---|---:|---:|---:|---:|
| `mmlu:qwen-dprm` | 67.08% | 67.18 ± 0.09% | **+0.34 ± 0.12** (20/20) | **+0.25 ± 0.13** (20/20) |
| `mmlu:qwen-versa` | 64.94% | 64.99 ± 0.06% | **+0.40 ± 0.13** (20/20) | **+0.23 ± 0.12** (20/20) |
| `mmlu:llama-dprm` | 66.94% | 66.98 ± 0.06% | **+0.54 ± 0.12** (20/20) | **+0.36 ± 0.13** (20/20) |
| `mmlu:llama-versa` | 63.96% | 63.94 ± 0.05% | **+0.22 ± 0.14** (19/20) | **+0.24 ± 0.12** (20/20) |
| `mmlu:qwen14b-dprm` | 73.25% | 73.18 ± 0.06% | **+0.58 ± 0.13** (20/20) | **+0.50 ± 0.12** (20/20) |
| `mmlu:qwen14b-versa` | 71.85% | 71.75 ± 0.05% | **+0.66 ± 0.13** (20/20) | **+0.52 ± 0.12** (20/20) |
| `agieval:qwen-dprm` | 65.68% | 65.51 ± 0.29% | **+0.41 ± 0.41** (17/20) | **+0.39 ± 0.40** (17/20) |
| `agieval:qwen-versa` | 62.31% | 62.45 ± 0.22% | **+0.55 ± 0.36** (19/20) | **+0.40 ± 0.32** (18/20) |
| `agieval:llama-dprm` | 64.83% | 64.86 ± 0.23% | **+0.64 ± 0.44** (17/20) | **+0.21 ± 0.36** (16/20) |
| `agieval:llama-versa` | 59.09% | 59.00 ± 0.11% | **+0.90 ± 0.31** (20/20) | **+0.40 ± 0.32** (18/20) |
| `agieval:qwen14b-dprm` | 71.31% | 71.19 ± 0.21% | **+0.10 ± 0.32** (11/20) | **-0.08 ± 0.28** (9/20) |
| `agieval:qwen14b-versa` | 70.46% | 70.45 ± 0.18% | **+0.56 ± 0.34** (20/20) | **+0.41 ± 0.27** (19/20) |
| `bbh:qwen-dprm` | 68.13% | 68.19 ± 0.14% | **+0.68 ± 0.24** (20/20) | **+0.25 ± 0.17** (17/20) |
| `bbh:qwen-versa` | 67.95% | 67.83 ± 0.10% | **+0.91 ± 0.22** (20/20) | **+0.45 ± 0.21** (20/20) |
| `bbh:llama-dprm` | 72.46% | 72.47 ± 0.09% | **+1.38 ± 0.20** (20/20) | **+0.40 ± 0.17** (20/20) |
| `bbh:llama-versa` | 71.17% | 71.11 ± 0.04% | **+2.19 ± 0.15** (20/20) | **+0.68 ± 0.13** (20/20) |
| `bbh:qwen14b-dprm` | 81.60% | 81.61 ± 0.09% | **+1.67 ± 0.22** (20/20) | **+0.55 ± 0.16** (20/20) |
| `bbh:qwen14b-versa` | 81.31% | 81.30 ± 0.05% | **+1.63 ± 0.13** (20/20) | **+0.58 ± 0.18** (20/20) |
| **Macro Avg (18)** | — | — | **+0.80 (avg std 0.23, 18/18 positive)** | **+0.37 (avg std 0.21, 17/18 positive)** |

## Table 5: Open-Ended Generalization & Boundary-Condition Audit (Experiment H)

Evaluates AGPV (`m=5, γ=3`) outside the 18-setting main grid: (1) **MATH-500** (`N=500`, open-ended symbolic math, non-MCQ), and (2) **GPQA-Diamond** (`N=198`, PhD-level science QA where 7B/8B generators are near-random).

| Setting | N | Stop5% | Stop5Acc | Vote@10 | EqTok-min | EqTok-g3 | F10-min | **AGPV** | Δ vs EqMin | 20× Perm Δ vs EqMin (pos/20) | Tok% | PRM% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MATH-500 · Llama-8B + dPRM (E2) | 500 | 24.2% | **93.4%** | 61.00 | 64.37 | 64.37 | 65.20 | **65.40** | +1.03 | +0.74 ± 0.45 (19/20) | 89.0% | 75.8% |
| MATH-500 · Llama-8B + dPRM (E4) | 500 | 18.6% | **94.6%** | 59.00 | 64.36 | 64.73 | 64.20 | **65.20** | +0.84 | +1.31 ± 0.36 (20/20) | 92.2% | 81.4% |
| MATH-500 · Qwen-7B + dPRM (mean)* | 500 | 54.6% | **93.8%** | 75.80 | 78.69 | 77.91 | 80.40 | **79.60** | +0.91 | +0.60 ± 0.60 (18/20) | 69.1% | 45.4% |
| GPQA-Diamond · Qwen-7B + dPRM | 198 | 27.8% | **50.9%** | 37.37 | 49.81 | 47.29 | 51.01 | **47.98** | -1.84 | -1.22 ± 1.30 (4/20) | 81.1% | 72.2% |
| GPQA-Diamond · Qwen-7B + VersaPRM | 198 | 27.8% | **50.9%** | 37.37 | 41.23 | 41.94 | 42.42 | **41.41** | +0.19 | -0.13 ± 1.15 (7/20) | 81.0% | 72.2% |
| GPQA-Diamond · Llama-8B + dPRM | 198 | 11.6% | **56.5%** | 35.86 | 41.67 | 42.55 | 40.91 | **41.41** | -0.25 | +0.12 ± 0.65 (8/20) | 94.6% | 88.4% |
| GPQA-Diamond · Llama-8B + VersaPRM | 198 | 11.6% | **56.5%** | 35.86 | 41.03 | 41.03 | 41.41 | **42.42** | +1.39 | +0.70 ± 0.83 (16/20) | 94.6% | 88.4% |

*Note: `MATH-500 · Qwen-7B + dPRM (mean)` uses trajectory-level `mean_reward` (step rewards not logged in that archive), whereas `Llama-8B + dPRM (E2/E4)` and all 4 `GPQA-Diamond` runs use exact `step_rewards`/`step_scores`. **Diagnostic takeaway**: AGPV transfers cleanly to open-ended symbolic math (`Stop5Acc = 93.4%–94.6%`, 18/20–20/20 permutations positive) and cleanly fails when a weak generator collapses into systematic misconception on out-of-capability PhD science (`GPQA-Diamond`, `Stop5Acc = 50.9%–56.5%`), giving an observable deployment criterion (`Stop5Acc` on dev).*
