# AGIEval & BBH Full Evaluation — Qwen2.5-14B-Instruct Dual-PRM (`dPRM` + `VersaPRM`)

Completes the symmetric **3 Benchmarks × 3 Generators (7B / 8B / 14B) × 2 Frozen PRMs = 18 Full-Scale Settings** grid with zero hyperparameter retuning (`AGPV`, `m=5, γ=3`).

| Benchmark ($N$) | PRM | `E1` | `Vote@10` | `Eq-Tok Fixed-K` | `Stop5-min` | **`AGPV (m=5, γ=3)`** | `Fixed-10` | Δ vs `Eq-Tok` (p) | Δ vs `Fixed-10` | Token Save | PRM Save |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AGIEval (1,865) | dPRM | 69.49 | 70.72 | 70.83 | 71.21 | **71.31** | 71.05 | +0.48 (p=0.2892) | +0.26 | -47.0% | -62.7% |
| AGIEval (1,865) | VersaPRM | 69.49 | 70.72 | 68.74 | 70.35 | **70.46** | 70.13 | +1.72 (p=0.001261) | +0.33 | -47.0% | -62.7% |
| BBH (6,511) | dPRM | 75.30 | 81.06 | 79.94 | 80.20 | **81.60** | 79.79 | +1.66 (p=4.107e-11) | +1.81 | -42.1% | -61.8% |
| BBH (6,511) | VersaPRM | 75.30 | 81.06 | 79.60 | 80.16 | **81.31** | 79.68 | +1.71 (p=1.486e-09) | +1.63 | -42.0% | -61.8% |

- **AGIEval Qwen2.5-14B**: Pass@10 = `86.43%`, Stop-5 Rate = `62.73%`, Stop-5 Acc = `85.21%`
- **BBH Qwen2.5-14B**: Pass@10 = `91.37%`, Stop-5 Rate = `61.79%`, Stop-5 Acc = `92.82%`
