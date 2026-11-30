# ESC、AC 和 BoM 同池回放

在冻结的 MMLU-Pro 1,400 题与 GPQA Diamond 198 题上，比较 Qwen2.5-7B-Instruct、
Llama-3.1-8B-Instruct 分别搭配 VersaPRM 和 dPRM 的八种策略。
每个题目和模型组合共用十条候选的原始顺序、已解析答案、PRM 步分和请求用量。
MMLU-Pro 沿用 [PR #49](https://github.com/zhaqian21/adaptive-ttc-lab/pull/49) 的固定十条基线，
GPQA 用 [PR #55](https://github.com/zhaqian21/adaptive-ttc-lab/pull/55) 采用的截断补跑后候选池。

[完整对比表](comparison.md) 同时列出两套数据、四个模型组合的正确率、总 token 和 PRM 调用数。
[CSV](comparison.csv) 也包含生成调用数、生成输入和输出 token、PRM 输入 token、生成到十条前的早停数、BoM 候选筛空数。

## 规则

- **固定 K=5/10 多数票**取相应前缀，按有效答案票数选优。平票取最早出现的并列答案，全空则返回空答案。
  [Self-Consistency，ICLR 2023](https://openreview.net/forum?id=1PL1NIMMrw)
- **原 E2** 为固定十条加平均步分。**固定 K=10＋最低步分**改用轨迹的最低步分。
  **我们的方法**在前五条都是同一个有效答案时直接返回，否则生成至十条并用最低步分选优。
- **ESC** 用两个连续的非重叠五条窗口。窗口内五条有效答案一致即取该答案。两窗均有分歧时，按十条多数票选优。
  第二窗也参加判断，命中时已经生成十条，计入十条生成开销。
  [Li et al.，ICLR 2024，算法 1](https://openreview.net/pdf/cb1e865be5cc18836e1f61dc8d857a0e438c9911.pdf)
- **AC** 在每条有效答案后累计票数，用前两名的 `Beta(v1 + 1, v2 + 1)` 后验计算领先概率。
  第二名暂无票时用零。达到论文的 `0.95` 就停，最多生成十条。预算用完时按有效答案多数票选优。
  [Aggarwal et al.，EMNLP 2023，§3.1 与 §4](https://aclanthology.org/2023.emnlp-main.761/)
- **BoM** 用固定十条和单答案输出适配原方法。按有效答案分组，至少两票才入围（`α=0.2`），
  组分是组内候选最低步分的均值。取组分最高的答案，再记录组内最高分候选。两处平分都取最早出现者。
  筛空时回退到固定十条最低步分。两票门槛在回放前固定，评分开销按论文实验口径计入所有轨迹。
  [Di et al.，ICLR 2026，算法 3 与 §7.1](https://arxiv.org/html/2510.03199#S7.SS1)

总 token 为生成输入、生成输出和 PRM 输入的合计。PRM 调用数按需要评分的轨迹计数，
其中已经归档但被策略跳过的评分免计。回放复用归档记录，真实新增生成与评分请求均为零。

## 复现和逐题文件

在本 PR 的仓库根目录用 Python 3.9 或更新版本运行以下命令。脚本核对输入校验和、题号和候选顺序，
逐题复核原 E2、固定十条最低步分和五条一致早停＋最低步分的选答与开销。

```sh
python -B experiments/general-ttc/baseline-replay/replay_baselines.py --output-dir work/e2-literature-baseline-replay
```

[replay.json](replay.json) 记录固定提交和规则参数。[SHA256SUMS](SHA256SUMS) 可核对输出。
以下逐题 JSONL 均包含有序候选答案、原始步分、用量和八种规则的选择结果。候选编号从零开始。

| 数据集 | Qwen + VersaPRM | Llama + VersaPRM | Qwen + dPRM | Llama + dPRM |
|---|---|---|---|---|
| MMLU-Pro | [逐题](mmlu-pro-qwen-versa.jsonl.gz) | [逐题](mmlu-pro-llama-versa.jsonl.gz) | [逐题](mmlu-pro-qwen-dprm.jsonl.gz) | [逐题](mmlu-pro-llama-dprm.jsonl.gz) |
| GPQA Diamond | [逐题](gpqa-diamond-qwen-versa.jsonl.gz) | [逐题](gpqa-diamond-llama-versa.jsonl.gz) | [逐题](gpqa-diamond-qwen-dprm.jsonl.gz) | [逐题](gpqa-diamond-llama-dprm.jsonl.gz) |
