# MMLU-Pro 全量早停基线同池回放

每格依次为正确率（答对题数） / 总 token / PRM 调用次数。每个条件均为 12,032 题。

| 组合 | E1 直接作答 | ESC（2024 · ICLR） | AC（2023 · EMNLP） | 五条一致早停＋多数票 | 五条一致早停＋最低步分（我们的方法） |
|---|---:|---:|---:|---:|---:|
| Qwen + dPRM | 51.89%（6,243） / 6,017,853 / 0 | 58.27%（7,011） / 49,973,762 / 0 | 58.29%（7,013） / 43,581,716 / 0 | 58.27%（7,011） / 49,973,762 / 0 | 67.10%（8,074） / 88,138,224 / 69,300 |
| Qwen + VersaPRM | 51.89%（6,243） / 6,017,853 / 0 | 58.44%（7,031） / 49,908,950 / 0 | 58.44%（7,032） / 43,574,964 / 0 | 58.44%（7,031） / 49,908,950 / 0 | 64.82%（7,799） / 85,653,714 / 68,890 |
| Llama + dPRM | 45.09%（5,425） / 7,899,488 / 0 | 55.97%（6,734） / 71,361,547 / 0 | 55.97%（6,734） / 64,892,395 / 0 | 55.97%（6,734） / 71,361,547 / 0 | 66.76%（8,033） / 134,524,051 / 88,200 |
| Llama + VersaPRM | 45.09%（5,425） / 7,899,488 / 0 | 56.52%（6,801） / 71,226,587 / 0 | 56.53%（6,802） / 64,615,170 / 0 | 56.52%（6,801） / 71,226,587 / 0 | 64.00%（7,701） / 130,563,931 / 87,890 |

## 数据与规则

- 新增 10,632 题使用 [PR #59](https://github.com/zhaqian21/adaptive-ttc-lab/pull/59) 的有序候选。历史 1,400 题恢复同一在线轮次的候选，Qwen + dPRM 来自 [PR #46](https://github.com/zhaqian21/adaptive-ttc-lab/pull/46)，其余来自 [PR #47](https://github.com/zhaqian21/adaptive-ttc-lab/pull/47)。旧候选按选项文本映射到官方字母。
- E1 沿用 [PR #56](https://github.com/zhaqian21/adaptive-ttc-lab/pull/56) 的单次直接作答。校验六个条件的题号、领域、标准答案和新旧题划分，并逐题复核 PR #59 的最低步分结果与开销。
- ESC 用连续非重叠五条窗口，命中一致即返回，最多十条。AC 使用前两名票数的 Beta 后验，阈值 0.95。达到上限时取多数票。五条一致早停＋多数票沿用最低步分方法的生成条数。空答案跳过，平票取最早出现的并列答案。[ESC，ICLR 2024](https://openreview.net/forum?id=ndR8Ytrzhh) · [AC，EMNLP 2023](https://aclanthology.org/2023.emnlp-main.761/)
- PR #59 的早停题只生成五条，这些题在三个回放规则下都能在已有前缀内作出决定。总 token 取生成输入和输出及 PRM 输入之和。PRM 调用按实际需要评分的轨迹数统计。

## 复现

需要 Python 3.9 或更新版本和 PyArrow。从仓库根目录运行以下命令。PR #59 与历史在线归档均在此分支的父提交中。

```sh
curl -fL 'https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/b189ec765aa7ed75c8acfea42df31fdae71f97be/data/test-00000-of-00001.parquet' -o mmlu-pro-test.parquet
curl -fL 'https://raw.githubusercontent.com/zhaqian21/adaptive-ttc-lab/8ea514bdcbd0f7fa11d0aba85152ff047b70b45f/experiments/general-ttc/results/mmlu-pro-full-e1/predictions-full.jsonl.gz' -o e1-predictions-full.jsonl.gz
python experiments/general-ttc/mmlu-full-e2/replay_vote_baselines.py --e1 e1-predictions-full.jsonl.gz --parquet mmlu-pro-test.parquet --output-dir replay-output
```

[全表 CSV](comparison.csv) 含精确 token 分项。[来源和规则](sources.json) 记录固定版本。[SHA256SUMS](SHA256SUMS) 复核全部输出。四份逐题归档各含 12,032 条，记录候选顺序、E1 预测和各策略的选答、正确性及开销。

[Qwen + dPRM](qwen-dprm.jsonl.gz) · [Qwen + VersaPRM](qwen-versa.jsonl.gz) · [Llama + dPRM](llama-dprm.jsonl.gz) · [Llama + VersaPRM](llama-versa.jsonl.gz)
