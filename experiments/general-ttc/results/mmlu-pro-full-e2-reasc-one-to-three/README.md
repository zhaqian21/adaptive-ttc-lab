# MMLU-Pro ReASC 首条置信度＋PRM 复核

四个组合各回放同一份 12,032 题。首条答案有效且置信度达到 PR #64 的单样本门槛时直接作答。
其余题再取两条候选，沿用 PR #65 的固定三条＋最低步分选优。
沿用 PR #64 按组合在全量首条置信度上无标签拟合的门槛。
每格依次为正确率（题数）、总 token 和 PRM 调用数。总 token 包含生成输入、生成输出和 PRM 输入。该表统计回放用量，在线置信度采集开销与墙钟耗时需实测。

| 组合 | 首条门槛 | 早停题数 | 固定三条＋最低步分 | 1→3 | 正确率变化（百分点） | token 节省 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen + dPRM | 12.1046 | 1,981 | 62.09%（7,471） / 35,271,058 / 36,096 | 61.43%（7,391） / 30,704,092 / 30,153 | -0.66 | 12.95% |
| Llama + dPRM | 8.0810 | 732 | 58.51%（7,040） / 46,927,765 / 36,096 | 58.39%（7,026） / 44,989,756 / 33,900 | -0.12 | 4.13% |
| Qwen + VersaPRM | 12.0853 | 2,003 | 60.78%（7,313） / 34,379,962 / 36,096 | 60.21%（7,245） / 29,965,153 / 30,087 | -0.57 | 12.84% |
| Llama + VersaPRM | 8.2567 | 594 | 56.92%（6,849） / 45,696,589 / 36,096 | 56.81%（6,835） / 44,219,390 / 34,314 | -0.12 | 3.23% |

[汇总 CSV](comparison.csv) · [输入快照和门槛](sources.json) · [校验和](SHA256SUMS)

[Qwen + dPRM 逐题结果](qwen-dprm.jsonl.gz) · [Llama + dPRM 逐题结果](llama-dprm.jsonl.gz) · [Qwen + VersaPRM 逐题结果](qwen-versa.jsonl.gz) · [Llama + VersaPRM 逐题结果](llama-versa.jsonl.gz)

## 复现

从仓库根目录执行下列命令。脚本会下载缺失的固定版本输入并校验。

~~~sh
python -B experiments/general-ttc/mmlu-full-e2/replay_reasc_one_to_three.py \
  --reasc replay-inputs/mmlu-pro-full-e2-reasc \
  --fixed-k experiments/general-ttc/results/mmlu-pro-full-e2-fixed-k-sweep \
  --output replay-output
~~~
