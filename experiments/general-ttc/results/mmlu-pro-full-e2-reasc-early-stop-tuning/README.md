# MMLU-Pro ReASC 5→10 早停调整

同一批候选，首轮均为五条，未早停时使用十条候选的 PRM 最低步分选优。原门槛为加权 Beta 后验 0.95，领先答案至少有两条支持。

- 计入所有反对票。把领先答案之外的票权相加，再计算加权后验。
- 票权至多 3。把高置信轨迹权重截到 3，其余维持原规则。
- 允许低置信轨迹少于一票。去掉指数权重的 1 票下限，保留原来的前两名比较。

每格是相对原 5→10 的正确率变化（百分点）、总 token 变化和 PRM 调用数。token 包含生成输入、生成输出和 PRM 输入。

## 同一门槛 0.95（全量 12,032 题）

| 方法 | Qwen + dPRM | Llama + dPRM | Qwen + VersaPRM | Llama + VersaPRM |
|---|---:|---:|---:|---:|
| 计入所有反对票 | +0.02 / +0.41% / 58,990 | +0.02 / +0.26% / 74,300 | +0.02 / +0.33% / 58,430 | -0.03 / +0.24% / 73,500 |
| 票权至多 3 | +0.02 / +0.13% / 58,740 | +0.07 / +0.41% / 74,430 | +0.02 / +0.19% / 58,310 | +0.02 / +0.50% / 73,750 |
| 允许低置信轨迹少于一票 | +0.56 / +12.35% / 75,110 | -0.06 / +1.09% / 75,470 | +0.40 / +12.63% / 74,410 | +0.06 / +1.32% / 74,980 |

## 校准到相近 token 开销（其余 10,632 题）

用冻结的 1,400 题按 token 开销选最接近原版的门槛，选门槛时只读候选分数和成本。表里仍列出其余 10,632 题上的实际开销差。
去掉票权下限的版本由全量错题排查启发。

| 方法 | Qwen + dPRM | Llama + dPRM | Qwen + VersaPRM | Llama + VersaPRM |
|---|---:|---:|---:|---:|
| 计入所有反对票 | +0.03 / +0.31% / 52,350 | -0.03 / -0.13% / 65,260 | -0.05 / -0.38% / 51,420 | -0.02 / +0.16% / 64,770 |
| 票权至多 3 | +0.02 / +0.05% / 52,140 | +0.02 / +0.18% / 65,530 | +0.00 / -0.21% / 51,590 | +0.03 / +0.28% / 64,870 |
| 允许低置信轨迹少于一票 | -0.24 / -1.61% / 51,160 | -0.07 / +0.67% / 66,270 | -0.14 / -1.00% / 51,090 | +0.08 / +1.11% / 65,890 |

[汇总 CSV](comparison.csv) · [参数与阈值](sources.json) · [校验和](SHA256SUMS)

[Qwen + dPRM 逐题结果](qwen-dprm.jsonl.gz) · [Llama + dPRM 逐题结果](llama-dprm.jsonl.gz) · [Qwen + VersaPRM 逐题结果](qwen-versa.jsonl.gz) · [Llama + VersaPRM 逐题结果](llama-versa.jsonl.gz)

## 复现

在仓库根目录运行，Python 环境需要 SciPy。脚本会下载并校验缺失的输入档案。

~~~sh
r=experiments/general-ttc/results
python -B experiments/general-ttc/mmlu-full-e2/replay_reasc_early_stop_tuning.py \
  --replay "$r/mmlu-pro-full-e2-reasc-expanded-budgets" \
  --fixed-k "$r/mmlu-pro-full-e2-fixed-k-sweep" --fixed-ten replay-inputs/fixed-ten \
  --output replay-output
~~~
