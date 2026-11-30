# ReASC 同池回放

沿用 [PR #57](https://github.com/zhaqian21/adaptive-ttc-lab/pull/57) 的 MMLU-Pro 1,400 题和 GPQA Diamond 198 题。
各组合的候选顺序、选择题答案解析和最多十条预算均沿用归档。原有八种方法保留在同一张汇总表。

## 方法

采用 ReASC 的无标签校准。各题集和模型组合仅用每题首候选置信度拟合二成分 GMM，
目标后验为 0.90。未通过单样本门槛的题，用置信度对答案加权并累积票数，
Beta 后验达到 0.95 时停止，置信权重系数为 0.7。无效答案消耗生成预算，跳过投票。
[Kim et al.，Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.1085/)

置信度沿用作者实现，使用前 20 个 logprob，实际选中 token 不在其中时额外计入它。
从每个位置开始取至多 128 token 的窗口，包括尾部不满 128 token 的窗口。取最低 10% 的窗口均值，
向下取整且至少取一个窗口。用同版本的 Qwen 和 Llama 对归档文本做 teacher forcing。
输入 token 数逐条与原请求核对。归档保留的是解码文本，补算时重新切分输出，原始停止 token 无法从文本恢复。
[作者固定代码版本](https://github.com/junseokkim00/ReASC/tree/8ee1c76ea0c04bb3cdb81d09bc2655dbc3a8cecb)

主表中的 token 仍按实际使用的候选前缀回算，与 PR #57 的口径相同。ReASC 由生成模型自身提供置信信号，
PRM 调用为零。补算置信度的用量另存于两份模型元数据，其中包含重新切分前后的长度差异。

## 复现

在仓库根目录使用可访问指定模型权重的 CUDA 环境运行。评分环境使用 BF16 和 SDPA。
回放依赖 NumPy 2.2.6、SciPy 1.15.3 和 scikit-learn 1.6.1。

```sh
runner=experiments/general-ttc/baseline-replay
python -B "$runner/reasc_inputs.py" --output-dir work/reasc/inputs
python -B "$runner/reasc_score.py" --model qwen --model-path "$QWEN_MODEL" --inputs work/reasc/inputs --output-dir work/reasc/confidence
python -B "$runner/reasc_score.py" --model llama --model-path "$LLAMA_MODEL" --inputs work/reasc/inputs --output-dir work/reasc/confidence
python -B "$runner/reasc_replay.py" --inputs work/reasc/inputs --confidence work/reasc/confidence --output-dir work/reasc/results
```

`comparison.md` 和 `comparison.csv` 合并九种方法。逐题 JSONL 含候选答案、置信度、停止位置、选中答案和逻辑用量。
`calibration.json` 记录输入校验和、阈值和拟合参数，`SHA256SUMS` 用于验收结果。
