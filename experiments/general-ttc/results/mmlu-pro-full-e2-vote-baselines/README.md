# MMLU-Pro 全量早停基线同池回放

每格依次为正确率（答对题数） / 总 token / PRM 调用次数。每个条件均为 12,032 题。

| 组合 | E1 直接作答 | ESC（2024 · ICLR） | AC（2023 · EMNLP） | 五条早停＋多数票（无 PRM） | 五条早停＋PRM 平均步分（消融最低步分） | 五条早停＋PRM 最低步分（完整方法） | 五条一致早停＋票差按需评分 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen + dPRM | 51.89%（6,243） / 6,017,853 / 0 | 58.27%（7,011） / 49,973,762 / 0 | 58.29%（7,013） / 43,581,716 / 0 | 58.27%（7,011） / 49,973,762 / 0 | 66.20%（7,965） / 88,138,224 / 69,300 | 67.10%（8,074） / 88,138,224 / 69,300 | 65.08%（7,831） / 75,706,632 / 43,210 |
| Qwen + VersaPRM | 51.89%（6,243） / 6,017,853 / 0 | 58.44%（7,031） / 49,908,950 / 0 | 58.44%（7,032） / 43,574,964 / 0 | 58.44%（7,031） / 49,908,950 / 0 | 64.61%（7,774） / 85,653,714 / 68,890 | 64.82%（7,799） / 85,653,714 / 68,890 | 62.86%（7,563） / 73,575,237 / 41,140 |
| Llama + dPRM | 45.09%（5,425） / 7,899,488 / 0 | 55.97%（6,734） / 71,361,547 / 0 | 55.97%（6,734） / 64,892,395 / 0 | 55.97%（6,734） / 71,361,547 / 0 | 65.80%（7,917） / 134,524,051 / 88,200 | 66.76%（8,033） / 134,524,051 / 88,200 | 64.44%（7,753） / 115,062,407 / 54,040 |
| Llama + VersaPRM | 45.09%（5,425） / 7,899,488 / 0 | 56.52%（6,801） / 71,226,587 / 0 | 56.53%（6,802） / 64,615,170 / 0 | 56.52%（6,801） / 71,226,587 / 0 | 63.86%（7,684） / 130,563,931 / 87,890 | 64.00%（7,701） / 130,563,931 / 87,890 | 61.04%（7,344） / 106,224,371 / 44,690 |

## 票差按需评分相比所有分歧题用最低步分

| 组合 | 最低领先票数 / 最低票差 | 正确率变化（百分点 / 题） | 节省总 token | 节省 PRM 调用 |
|---|---:|---:|---:|---:|
| Qwen + dPRM | 0 / 5 | -2.02 / -243 | 12,431,592（14.10%） | 26,090（37.65%） |
| Qwen + VersaPRM | 7 / 0 | -1.96 / -236 | 12,078,477（14.10%） | 27,750（40.28%） |
| Llama + dPRM | 0 / 4 | -2.33 / -280 | 19,461,644（14.47%） | 34,160（38.73%） |
| Llama + VersaPRM | 0 / 3 | -2.97 / -357 | 24,339,560（18.64%） | 43,200（49.15%） |

## 数据与规则

- 新增 10,632 题使用 [PR #59](https://github.com/zhaqian21/adaptive-ttc-lab/pull/59) 的有序候选。历史 1,400 题恢复同一在线轮次的候选，Qwen + dPRM 来自 [PR #46](https://github.com/zhaqian21/adaptive-ttc-lab/pull/46)，其余来自 [PR #47](https://github.com/zhaqian21/adaptive-ttc-lab/pull/47)。旧候选按选项文本映射到官方字母。
- E1 沿用 [PR #56](https://github.com/zhaqian21/adaptive-ttc-lab/pull/56) 的单次直接作答。校验六个条件的题号、领域、标准答案和新旧题划分，并逐题复核 PR #59 的最低步分结果与开销。
- ESC 用连续非重叠五条窗口，命中一致即返回，最多十条。AC 使用前两名票数的 Beta 后验，阈值 0.95。达到上限时取多数票。五条一致早停＋多数票沿用最低步分方法的生成条数。空答案跳过，平票取最早出现的并列答案。[ESC，ICLR 2024](https://openreview.net/forum?id=ndR8Ytrzhh) · [AC，EMNLP 2023](https://aclanthology.org/2023.emnlp-main.761/)
- 多数票列消融 PRM 选优。平均步分列消融最低步分，沿用原来的早停、候选和 PRM 步分，按每条候选的平均步分排名。PRM 排名优先考虑有效答案，平分时取最早候选。
- 票差方案在前五条一致时直接返回。分歧题完成十条后，领先票数和票差同时满足门槛才用多数票。只有一个有效选项时第二名记零票。阈值沿用在 1,400 题上选择、用于跨题集迁移的「最多低 1 个百分点」四组阈值。全量题单原样复用阈值。[PR #50](https://github.com/zhaqian21/adaptive-ttc-lab/pull/50)
- PR #59 的早停题只生成五条，回放规则均能在已有前缀内作出决定。总 token 取生成输入和输出及 PRM 输入之和。PRM 调用按实际需要评分的轨迹数统计。

## 复现

需要 Python 3.9 或更新版本和 PyArrow。从仓库根目录运行以下命令。PR #59 与历史在线归档均在此分支的父提交中。

```sh
curl -fL 'https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/b189ec765aa7ed75c8acfea42df31fdae71f97be/data/test-00000-of-00001.parquet' -o mmlu-pro-test.parquet
curl -fL 'https://raw.githubusercontent.com/zhaqian21/adaptive-ttc-lab/8ea514bdcbd0f7fa11d0aba85152ff047b70b45f/experiments/general-ttc/results/mmlu-pro-full-e1/predictions-full.jsonl.gz' -o e1-predictions-full.jsonl.gz
python experiments/general-ttc/mmlu-full-e2/replay_vote_baselines.py --e1 e1-predictions-full.jsonl.gz --parquet mmlu-pro-test.parquet --output-dir replay-output
```

[全表 CSV](comparison.csv) 含精确 token 分项。[来源和规则](sources.json) 记录固定版本。[SHA256SUMS](SHA256SUMS) 复核全部输出。四份逐题归档各含 12,032 条，记录候选顺序、E1 预测和各策略的选答、正确性及开销。

[Qwen + dPRM](qwen-dprm.jsonl.gz) · [Qwen + VersaPRM](qwen-versa.jsonl.gz) · [Llama + dPRM](llama-dprm.jsonl.gz) · [Llama + VersaPRM](llama-versa.jsonl.gz)
