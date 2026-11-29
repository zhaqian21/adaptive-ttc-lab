# MMLU-Pro E2 五条一致早停的选优对照

四个模型组合各用同一份冻结的 1,400 道 MMLU-Pro 题。对每个组合，直接使用原「五条一致早停＋最低步分」组逐题归档的候选，两种规则共享候选、顺序和生成开销。Qwen + dPRM 的归档来自 [PR #46](https://github.com/zhaqian21/adaptive-ttc-lab/pull/46)，其余组合来自 [PR #47](https://github.com/zhaqian21/adaptive-ttc-lab/pull/47)。

前五条候选给出同一个有效答案时，两种规则都直接返回该答案。有分歧的题使用已归档的十条候选。最低步分按已有的 PRM 步分复算排名，优先选择有效答案。多数票只统计有效答案，平票时取并列答案中最早出现的那个。十条均未抽取到有效答案时，多数票返回空预测。

| 组合 | 最低步分正确率（答对题数） | 多数票正确率（答对题数） | 最低步分总 token | 多数票总 token | 最低步分 PRM 调用 | 多数票 PRM 调用 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen + VersaPRM | 62.29%（872） | 58.14%（814） | 9,321,270 | 5,508,840 | 7,470 | 0 |
| Llama + VersaPRM | 61.50%（861） | 57.64%（807） | 14,612,014 | 8,018,016 | 10,050 | 0 |
| Qwen + dPRM | 64.57%（904） | 57.71%（808） | 9,554,997 | 5,503,626 | 7,530 | 0 |
| Llama + dPRM | 63.64%（891） | 56.86%（796） | 14,963,797 | 8,007,897 | 9,970 | 0 |

总 token 包含生成输入、生成输出和 PRM 输入。两种规则的生成输入和输出 token 相同，多数票省下全部 PRM 开销。本次回放统计正确率、token 和调用数，多数票版的实际耗时需通过在线推理测量。

多数票在四个组合分别净少答对 58、54、96、95 题，节省 40.9%、45.1%、42.4%、46.5% 的总 token。以最低步分为参照，多数票逐题翻对／翻错分别为 43／101、60／114、39／135、71／166。两种规则在所有早停题上的预测一致，这些差异都发生在分歧题。

## 复现与逐题输出

用 Python 3.8 或更新版本运行 [回放脚本](../../e2-vote-replay/replay.py)。脚本从固定提交下载原逐题记录，校验 SHA-256，逐题复算最低步分的选项、正确性与开销，并核对两份原归档汇总。

```sh
python experiments/general-ttc/e2-vote-replay/replay.py --output-dir replay-output
```

- [comparison.csv](comparison.csv) 包含指标、生成 token 分项以及配对翻转数。
- [sources.json](sources.json) 记录原 PR 的固定提交与输入文件的 SHA-256。
- [Qwen + VersaPRM](qwen-versa.jsonl.gz)、[Llama + VersaPRM](llama-versa.jsonl.gz)、[Qwen + dPRM](qwen-dprm.jsonl.gz)、[Llama + dPRM](llama-dprm.jsonl.gz) 各有 1,400 条逐题结果。每条保留题号、标准答案、候选答案顺序、最低步分、票数、两个规则的预测与各自开销。最低步分所选候选的索引从零开始。
- [SHA256SUMS](SHA256SUMS) 用于核对回放输出。
