# MMLU-Pro E2 同池消融

每个组合都用本轮固定 10 条＋平均步分的 1,400 题候选及原始 PRM 步分回放四种规则。
Qwen + dPRM 取自 [PR #46](https://github.com/zhaqian21/adaptive-ttc-lab/pull/46)，其余组合取自 [PR #47](https://github.com/zhaqian21/adaptive-ttc-lab/pull/47)。
若前五条均给出同一个有效答案，早停组返回该答案，其开销为前五条的生成输入和输出。有分歧时保留全部十条和原 PRM 开销。两种步骤聚合规则均优先选有效答案。
总 token 包含生成输入、生成输出和 PRM 输入。成本是按归档请求回算的用量。

| 组合 | 规则 | 正确率（答对题数） | 总 token | PRM 调用 |
|---|---|---:|---:|---:|
| Qwen + VersaPRM | 固定 10 条＋平均步分 | 61.57%（862） | 12,904,648 | 14,000 |
| Qwen + VersaPRM | 固定 10 条＋最低步分 | 62.36%（873） | 12,904,648 | 14,000 |
| Qwen + VersaPRM | 五条一致早停＋平均步分 | 61.57%（862） | 9,578,016 | 7,950 |
| Qwen + VersaPRM | 五条一致早停＋最低步分 | 62.29%（872） | 9,578,016 | 7,950 |
| Llama + VersaPRM | 固定 10 条＋平均步分 | 61.79%（865） | 17,282,990 | 14,000 |
| Llama + VersaPRM | 固定 10 条＋最低步分 | 61.43%（860） | 17,282,990 | 14,000 |
| Llama + VersaPRM | 五条一致早停＋平均步分 | 61.43%（860） | 14,711,235 | 10,150 |
| Llama + VersaPRM | 五条一致早停＋最低步分 | 61.07%（855） | 14,711,235 | 10,150 |
| Qwen + dPRM | 固定 10 条＋平均步分 | 64.36%（901） | 13,231,396 | 14,000 |
| Qwen + dPRM | 固定 10 条＋最低步分 | 66.00%（924） | 13,231,396 | 14,000 |
| Qwen + dPRM | 五条一致早停＋平均步分 | 63.79%（893） | 9,698,146 | 7,780 |
| Qwen + dPRM | 五条一致早停＋最低步分 | 65.36%（915） | 9,698,146 | 7,780 |
| Llama + dPRM | 固定 10 条＋平均步分 | 62.14%（870） | 17,712,288 | 14,000 |
| Llama + dPRM | 固定 10 条＋最低步分 | 64.43%（902） | 17,712,288 | 14,000 |
| Llama + dPRM | 五条一致早停＋平均步分 | 61.93%（867） | 15,054,874 | 10,130 |
| Llama + dPRM | 五条一致早停＋最低步分 | 64.14%（898） | 15,054,874 | 10,130 |

## 复现与逐题结果

在仓库根目录用 Python 3.8 或更新版本运行 [回放脚本](../../e2-transfer/replay_same_pool.py)。脚本下载固定提交的归档并验证 SHA-256，核对冻结题单、十条候选顺序、PRM 步分和原基线的逐题预测及汇总。

```sh
python -B experiments/general-ttc/e2-transfer/replay_same_pool.py --output-dir replay-output
```

- [comparison.csv](comparison.csv) 含 token 分项、早停数和相对基线翻转数。
- [sources.json](sources.json) 记录源 PR、固定提交、归档文件和 SHA-256。
- [Qwen + VersaPRM](qwen-versa.jsonl.gz)、[Llama + VersaPRM](llama-versa.jsonl.gz)、[Qwen + dPRM](qwen-dprm.jsonl.gz)、[Llama + dPRM](llama-dprm.jsonl.gz)各有 1,400 条逐题记录。每条包括十个候选答案、候选平均与最低步分，以及四种规则的预测和开销。所选候选的索引从零开始。
- [SHA256SUMS](SHA256SUMS) 用于核对生成的交付文件。
