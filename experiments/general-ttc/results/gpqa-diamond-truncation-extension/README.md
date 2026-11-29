# GPQA Diamond 16,384 token 补跑

将 8,192 轮仍以长度上限结束的 Qwen 1 条、Llama 92 条按原题号、候选编号和种子重新生成。两套 PRM 各为这 93 条打一次完整步分，原池其他 3,867 条候选及其步分复用。四个组合沿用 198 题和七种规则。表中 token 和 PRM 次数按回放实际使用的候选计算。

| 模型 | 8,192 触顶 | 16,384 触顶 | 补跑候选无答案（前 → 后） | 并发上限 | KV 抢占 | 生成秒数 |
|---|---:|---:|---:|---:|---:|---:|
| qwen | 1 | 1 | 1 → 1 | 1 | 0 | 269.3 |
| llama | 92 | 51 | 92 → 55 | 12 | 0 | 2483.9 |

| 组合 | 规则 | 正确率（8K → 16K） | 总 token（8K → 16K） | PRM 次数（8K → 16K） | 翻对 / 翻错 |
|---|---|---:|---:|---:|---:|
| Qwen + VersaPRM | 固定 10 条＋平均 | 42.93% → 42.93% | 2,296,823 → 2,313,207 | 1,980 → 1,980 | 0 / 0 |
| Qwen + VersaPRM | 固定 10 条＋最低 | 42.42% → 42.42% | 2,296,823 → 2,313,207 | 1,980 → 1,980 | 0 / 0 |
| Qwen + VersaPRM | 五条一致早停＋平均 | 41.92% → 41.92% | 1,857,955 → 1,874,339 | 1,430 → 1,430 | 0 / 0 |
| Qwen + VersaPRM | 五条一致早停＋最低 | 41.92% → 41.92% | 1,857,955 → 1,874,339 | 1,430 → 1,430 | 0 / 0 |
| Qwen + VersaPRM | 五条一致早停＋最低两步均值 | 40.91% → 40.91% | 1,857,955 → 1,874,339 | 1,430 → 1,430 | 0 / 0 |
| Qwen + VersaPRM | 五条一致早停＋多数票 | 37.37% → 37.37% | 1,024,467 → 1,032,659 | 0 → 0 | 0 / 0 |
| Qwen + VersaPRM | 五条一致早停＋票差按需评分 | 43.43% → 43.43% | 1,504,040 → 1,520,424 | 860 → 860 | 0 / 0 |
| Llama + VersaPRM | 固定 10 条＋平均 | 40.40% → 40.91% | 4,514,314 → 4,789,739 | 1,980 → 1,980 | 1 / 0 |
| Llama + VersaPRM | 固定 10 条＋最低 | 40.40% → 41.41% | 4,514,314 → 4,789,739 | 1,980 → 1,980 | 2 / 0 |
| Llama + VersaPRM | 五条一致早停＋平均 | 40.40% → 40.91% | 4,256,584 → 4,531,084 | 1,750 → 1,750 | 1 / 0 |
| Llama + VersaPRM | 五条一致早停＋最低 | 41.41% → 42.42% | 4,256,584 → 4,531,084 | 1,750 → 1,750 | 2 / 0 |
| Llama + VersaPRM | 五条一致早停＋最低两步均值 | 38.89% → 38.89% | 4,256,584 → 4,531,084 | 1,750 → 1,750 | 1 / 1 |
| Llama + VersaPRM | 五条一致早停＋多数票 | 35.35% → 35.86% | 2,193,199 → 2,328,338 | 0 → 0 | 1 / 0 |
| Llama + VersaPRM | 五条一致早停＋票差按需评分 | 36.87% → 37.88% | 3,558,631 → 3,701,839 | 890 → 880 | 2 / 0 |
| Qwen + dPRM | 固定 10 条＋平均 | 44.44% → 44.44% | 2,323,305 → 2,339,689 | 1,980 → 1,980 | 0 / 0 |
| Qwen + dPRM | 固定 10 条＋最低 | 51.01% → 51.01% | 2,323,305 → 2,339,689 | 1,980 → 1,980 | 0 / 0 |
| Qwen + dPRM | 五条一致早停＋平均 | 44.44% → 44.44% | 1,880,357 → 1,896,741 | 1,430 → 1,430 | 0 / 0 |
| Qwen + dPRM | 五条一致早停＋最低 | 50.51% → 50.51% | 1,880,357 → 1,896,741 | 1,430 → 1,430 | 0 / 0 |
| Qwen + dPRM | 五条一致早停＋最低两步均值 | 47.98% → 47.98% | 1,880,357 → 1,896,741 | 1,430 → 1,430 | 0 / 0 |
| Qwen + dPRM | 五条一致早停＋多数票 | 37.37% → 37.37% | 1,024,467 → 1,032,659 | 0 → 0 | 0 / 0 |
| Qwen + dPRM | 五条一致早停＋票差按需评分 | 50.51% → 50.51% | 1,591,170 → 1,607,554 | 990 → 990 | 0 / 0 |
| Llama + dPRM | 固定 10 条＋平均 | 40.91% → 41.41% | 4,619,875 → 4,879,871 | 1,980 → 1,980 | 1 / 0 |
| Llama + dPRM | 固定 10 条＋最低 | 40.40% → 40.91% | 4,619,875 → 4,879,871 | 1,980 → 1,980 | 1 / 0 |
| Llama + dPRM | 五条一致早停＋平均 | 40.91% → 41.41% | 4,360,547 → 4,618,007 | 1,750 → 1,750 | 1 / 0 |
| Llama + dPRM | 五条一致早停＋最低 | 39.90% → 40.40% | 4,360,547 → 4,618,007 | 1,750 → 1,750 | 1 / 0 |
| Llama + dPRM | 五条一致早停＋最低两步均值 | 39.39% → 39.90% | 4,360,547 → 4,618,007 | 1,750 → 1,750 | 1 / 0 |
| Llama + dPRM | 五条一致早停＋多数票 | 35.35% → 35.86% | 2,193,199 → 2,328,338 | 0 → 0 | 1 / 0 |
| Llama + dPRM | 五条一致早停＋票差按需评分 | 41.92% → 42.42% | 3,904,272 → 4,117,457 | 1,160 → 1,150 | 1 / 0 |

## 复现

沿用上一轮的 vLLM 模型、采样参数和端口，服务端设 max-num-seqs=16。客户端按实测 KV 缓存与单请求最大长度计算并发。以下命令读取已发布的 8,192 归档，在相应模型服务就绪后执行对应的生成命令。

```sh
tool=experiments/general-ttc/gpqa-replay
baseline=experiments/general-ttc/results/gpqa-diamond-e2-replay
previous=experiments/general-ttc/results/gpqa-diamond-truncation-repair
python "$tool/extend_repair.py" generate --model qwen --engine-log qwen-vllm.log --max-num-seqs 16 --baseline "$baseline" --previous "$previous" --checkpoints work/extension/checkpoints
python "$tool/extend_repair.py" generate --model llama --engine-log llama-vllm.log --max-num-seqs 16 --baseline "$baseline" --previous "$previous" --checkpoints work/extension/checkpoints
python "$tool/extend_repair.py" merge --baseline "$baseline" --previous "$previous" --checkpoints work/extension/checkpoints --output work/extension/merged
python "$tool/score.py" --scorer versa --models "$VERSA_MODELS" --max-context 32768 --pool-dir work/extension/merged --output-dir work/extension/scores --candidate-selection work/extension/merged/selection.json
python "$tool/score.py" --scorer dprm --models "$DPRM_MODELS" --max-context 32768 --pool-dir work/extension/merged --output-dir work/extension/scores --candidate-selection work/extension/merged/selection.json
python "$tool/compare_extension.py" --baseline "$baseline" --previous "$previous" --run-dir work/extension --output work/extension/results
```

离线复算时将 run-dir 指向本目录。[comparison.csv](comparison.csv) 包含 1,024、8,192、16,384 三轮指标。[extension-summary.json](extension-summary.json) 保存新增生成和重新打分的实际 token。四份组合 JSONL 保存 792 条逐题记录，[SHA256SUMS](SHA256SUMS) 可验证归档。
