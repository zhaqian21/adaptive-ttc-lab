# MMLU-Pro E2 按票差调用 PRM

四个组合各用 PR #49 冻结的 1,400 道题以及本轮 E2 基线的同一批十条候选。前五条给出同一个有效答案时早停。其余题到第十条时统计有效答案的票数。
最高票数与前两名票差均达到各自门槛时选多数票，否则用原 PRM 最低步分。只有一个有效选项获得投票时第二名记零票。所有候选均无有效答案时最高票数和票差都记零。多数票平票取并列答案中最先出现者。
两道门槛各扫 0–10，端点 0/0 等于纯多数票，10/10 等于对所有分歧题使用 PRM。总 token 含生成输入、生成输出和所选 PRM 的输入。所有阈值共享生成成本，开销根据归档的请求回算。

## 同池回放的阈值对比

每种准确率条件先选 PRM 调用最少的阈值，依次用总 token、正确数和门槛数值打破平局。1 个百分点对应 14 道题。

| 组合 | 条件 | 最低领先票数 | 最低票差 | 正确率（答对数） | 总 token | PRM 调用 |
|---|---|---:|---:|---:|---:|---:|
| Qwen + VersaPRM | 纯多数票 | 0 | 0 | 57.29%（802） | 5,596,066 | 0 |
| Qwen + VersaPRM | 全分歧题 PRM | 10 | 10 | 62.29%（872） | 9,578,016 | 7,950 |
| Qwen + VersaPRM | 至少持平全 PRM | 0 | 8 | 62.29%（872） | 9,136,962 | 6,790 |
| Qwen + VersaPRM | 最多低 1 个百分点 | 7 | 0 | 61.43%（860） | 8,081,522 | 4,530 |
| Llama + VersaPRM | 纯多数票 | 0 | 0 | 57.50%（805） | 8,054,919 | 0 |
| Llama + VersaPRM | 全分歧题 PRM | 10 | 10 | 61.07%（855） | 14,711,235 | 10,150 |
| Llama + VersaPRM | 至少持平全 PRM | 0 | 9 | 61.07%（855） | 14,558,308 | 9,810 |
| Llama + VersaPRM | 最多低 1 个百分点 | 0 | 3 | 60.79%（851） | 11,714,496 | 4,890 |
| Qwen + dPRM | 纯多数票 | 0 | 0 | 57.21%（801） | 5,553,318 | 0 |
| Qwen + dPRM | 全分歧题 PRM | 10 | 10 | 65.36%（915） | 9,698,146 | 7,780 |
| Qwen + dPRM | 至少持平全 PRM | 0 | 9 | 65.36%（915） | 9,609,674 | 7,570 |
| Qwen + dPRM | 最多低 1 个百分点 | 0 | 5 | 64.36%（901） | 8,272,622 | 4,830 |
| Llama + dPRM | 纯多数票 | 0 | 0 | 56.79%（795） | 8,044,209 | 0 |
| Llama + dPRM | 全分歧题 PRM | 10 | 10 | 64.14%（898） | 15,054,874 | 10,130 |
| Llama + dPRM | 至少持平全 PRM | 0 | 7 | 64.14%（898） | 14,244,595 | 8,590 |
| Llama + dPRM | 最多低 1 个百分点 | 0 | 4 | 63.14%（884） | 12,626,606 | 5,990 |

## 复现与逐题结果

用 Python 3.8 或更新版本在本 PR 的仓库根目录运行 [回放脚本](../../e2-transfer/replay_vote_gate.py)。输入取自 [PR #49 的固定提交](https://github.com/zhaqian21/adaptive-ttc-lab/tree/49a8485afe5050e8468e4266864e1e0b23e0d457/experiments/general-ttc/results/mmlu-pro-e2-same-pool)。脚本检查输入校验和并复核两个端点的统计。

```sh
python -B experiments/general-ttc/e2-transfer/replay_vote_gate.py --output-dir replay-output
```

- [comparison.csv](comparison.csv) 有 484 条阈值对比，含逐项 token、PRM 调用数与相对全 PRM 的差异。
- [rules.json](rules.json) 对应各组共用的 121 个阈值组合。每题的 routes 字符串按该文件的规则顺序排列，E 为前五条一致早停，V 为十条多数票，P 为十条最低步分。E 和 V 使用 majority 路径的预测与成本，P 使用 minimum_step。每题同时保存票数、票差和两路的预测、正确性与成本。
- [Qwen + VersaPRM](qwen-versa.jsonl.gz)、[Llama + VersaPRM](llama-versa.jsonl.gz)、[Qwen + dPRM](qwen-dprm.jsonl.gz)、[Llama + dPRM](llama-dprm.jsonl.gz)各有 1,400 条逐题结果。
- [sources.json](sources.json) 和 [SHA256SUMS](SHA256SUMS) 记录来源与输出校验值。
