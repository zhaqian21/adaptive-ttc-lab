# MMLU-Pro E2 最低两步均值回放

四个模型组合分别用本轮 E2 的 1,400 题、每题十条的原始候选与完整 PRM 步分。Qwen + dPRM 来自 [PR #46](https://github.com/zhaqian21/adaptive-ttc-lab/pull/46)，其余三组来自 [PR #47](https://github.com/zhaqian21/adaptive-ttc-lab/pull/47)。
前五条给出同一个有效答案时直接返回。分歧题在原十条候选中选优。最低两步均值取单条轨迹最低两个步分的平均。只有一个步分时用该分，无步分按原排序回退规则处理。优先排序有有效答案的候选，并列按原候选顺序。
沿用原始生成与评分开销。平均步分和最低步分的预测及成本均逐题与 PR #49 核对。

| 组合 | 分歧题选优 | 正确率（答对题数） | 相对平均步分（翻对 / 翻错） | 相对最低步分（翻对 / 翻错） |
|---|---|---:|---:|---:|
| Qwen + VersaPRM | 平均步分 | 61.57%（862） | 0 / 0 | 28 / 38 |
| Qwen + VersaPRM | 最低步分 | 62.29%（872） | 38 / 28 | 0 / 0 |
| Qwen + VersaPRM | 最低两步均值 | 62.14%（870） | 32 / 24 | 14 / 16 |
| Llama + VersaPRM | 平均步分 | 61.43%（860） | 0 / 0 | 39 / 34 |
| Llama + VersaPRM | 最低步分 | 61.07%（855） | 34 / 39 | 0 / 0 |
| Llama + VersaPRM | 最低两步均值 | 61.43%（860） | 34 / 34 | 19 / 14 |
| Qwen + dPRM | 平均步分 | 63.79%（893） | 0 / 0 | 18 / 40 |
| Qwen + dPRM | 最低步分 | 65.36%（915） | 40 / 18 | 0 / 0 |
| Qwen + dPRM | 最低两步均值 | 65.00%（910） | 29 / 12 | 12 / 17 |
| Llama + dPRM | 平均步分 | 61.93%（867） | 0 / 0 | 23 / 54 |
| Llama + dPRM | 最低步分 | 64.14%（898） | 54 / 23 | 0 / 0 |
| Llama + dPRM | 最低两步均值 | 63.50%（889） | 43 / 21 | 16 / 25 |

## 复现与逐题结果

在本 PR 仓库根目录用 Python 3.8 或更新版本运行。脚本校验原始归档 SHA-256、冻结题单、候选顺序、PRM 步分和固定十条基线。

```sh
python -B experiments/general-ttc/e2-transfer/replay_lowest_two.py --output-dir replay-output
```

- [comparison.csv](comparison.csv) 记录正确率与相对两种基线的配对翻转数。
- [Qwen + VersaPRM](qwen-versa.jsonl.gz)、[Llama + VersaPRM](llama-versa.jsonl.gz)、[Qwen + dPRM](qwen-dprm.jsonl.gz)、[Llama + dPRM](llama-dprm.jsonl.gz)各有 1,400 条逐题记录，含候选答案、每条候选的最低两个步分、三种规则的选择及开销。候选索引从零开始。
- [sources.json](sources.json) 和 [SHA256SUMS](SHA256SUMS) 记录原始归档与生成文件的校验值。
