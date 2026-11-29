# GPQA Diamond 截断候选补跑

锁定 PR #52 的 442 条触顶候选。保留题号、候选编号和种子，先按 4,096 重新生成，只将仍触顶的候选升到 8,192。每个位置采用最后一次生成的结果。原有 3,518 条轨迹、生成用量和步分直接复用。
两套 PRM 只重评替换的候选。沿用 PR #52 的七种回放规则和 MMLU-Pro 票差门槛。表中用量按最终保留的候选计，补跑尝试的实际额外用量另存在 repair-summary.json。

| 模型 | 1,024 触顶 | 4,096 触顶 | 8,192 触顶 | 替换候选无有效答案（前 → 后） |
|---|---:|---:|---:|---:|
| qwen | 20 | 3 | 1 | 20 → 1 |
| llama | 422 | 169 | 92 | 422 → 133 |

| 组合 | 规则 | 正确率（前 → 后） | 总 token（前 → 后） | PRM 次数（前 → 后） | 翻对 / 翻错 |
|---|---|---:|---:|---:|---:|
| Qwen + VersaPRM | 固定 10 条＋平均 | 43.43% → 42.93% | 2,292,400 → 2,296,823 | 1,980 → 1,980 | 0 / 1 |
| Qwen + VersaPRM | 固定 10 条＋最低 | 42.42% → 42.42% | 2,292,400 → 2,296,823 | 1,980 → 1,980 | 0 / 0 |
| Qwen + VersaPRM | 五条一致早停＋平均 | 42.42% → 41.92% | 1,865,923 → 1,857,955 | 1,440 → 1,430 | 0 / 1 |
| Qwen + VersaPRM | 五条一致早停＋最低 | 41.92% → 41.92% | 1,865,923 → 1,857,955 | 1,440 → 1,430 | 0 / 0 |
| Qwen + VersaPRM | 五条一致早停＋最低两步均值 | 40.40% → 40.91% | 1,865,923 → 1,857,955 | 1,440 → 1,430 | 1 / 0 |
| Qwen + VersaPRM | 五条一致早停＋多数票 | 37.37% → 37.37% | 1,027,345 → 1,024,467 | 0 → 0 | 0 / 0 |
| Qwen + VersaPRM | 五条一致早停＋票差按需评分 | 43.43% → 43.43% | 1,511,482 → 1,504,040 | 870 → 860 | 0 / 0 |
| Llama + VersaPRM | 固定 10 条＋平均 | 39.39% → 40.40% | 3,247,266 → 4,514,314 | 1,980 → 1,980 | 10 / 8 |
| Llama + VersaPRM | 固定 10 条＋最低 | 39.39% → 40.40% | 3,247,266 → 4,514,314 | 1,980 → 1,980 | 9 / 7 |
| Llama + VersaPRM | 五条一致早停＋平均 | 39.39% → 40.40% | 3,071,156 → 4,256,584 | 1,790 → 1,750 | 10 / 8 |
| Llama + VersaPRM | 五条一致早停＋最低 | 39.90% → 41.41% | 3,071,156 → 4,256,584 | 1,790 → 1,750 | 10 / 7 |
| Llama + VersaPRM | 五条一致早停＋最低两步均值 | 38.89% → 38.89% | 3,071,156 → 4,256,584 | 1,790 → 1,750 | 7 / 7 |
| Llama + VersaPRM | 五条一致早停＋多数票 | 37.37% → 35.35% | 1,601,369 → 2,193,199 | 0 → 0 | 6 / 10 |
| Llama + VersaPRM | 五条一致早停＋票差按需评分 | 37.88% → 36.87% | 2,527,206 → 3,558,631 | 1,010 → 890 | 7 / 9 |
| Qwen + dPRM | 固定 10 条＋平均 | 45.45% → 44.44% | 2,319,538 → 2,323,305 | 1,980 → 1,980 | 0 / 2 |
| Qwen + dPRM | 固定 10 条＋最低 | 51.01% → 51.01% | 2,319,538 → 2,323,305 | 1,980 → 1,980 | 0 / 0 |
| Qwen + dPRM | 五条一致早停＋平均 | 45.45% → 44.44% | 1,889,387 → 1,880,357 | 1,440 → 1,430 | 0 / 2 |
| Qwen + dPRM | 五条一致早停＋最低 | 51.01% → 50.51% | 1,889,387 → 1,880,357 | 1,440 → 1,430 | 0 / 1 |
| Qwen + dPRM | 五条一致早停＋最低两步均值 | 47.98% → 47.98% | 1,889,387 → 1,880,357 | 1,440 → 1,430 | 0 / 0 |
| Qwen + dPRM | 五条一致早停＋多数票 | 37.37% → 37.37% | 1,027,345 → 1,024,467 | 0 → 0 | 0 / 0 |
| Qwen + dPRM | 五条一致早停＋票差按需评分 | 51.01% → 50.51% | 1,599,666 → 1,591,170 | 1,000 → 990 | 0 / 1 |
| Llama + dPRM | 固定 10 条＋平均 | 38.38% → 40.91% | 3,287,252 → 4,619,875 | 1,980 → 1,980 | 13 / 8 |
| Llama + dPRM | 固定 10 条＋最低 | 36.87% → 40.40% | 3,287,252 → 4,619,875 | 1,980 → 1,980 | 10 / 3 |
| Llama + dPRM | 五条一致早停＋平均 | 38.38% → 40.91% | 3,110,595 → 4,360,547 | 1,790 → 1,750 | 13 / 8 |
| Llama + dPRM | 五条一致早停＋最低 | 36.36% → 39.90% | 3,110,595 → 4,360,547 | 1,790 → 1,750 | 10 / 3 |
| Llama + dPRM | 五条一致早停＋最低两步均值 | 38.89% → 39.39% | 3,110,595 → 4,360,547 | 1,790 → 1,750 | 7 / 6 |
| Llama + dPRM | 五条一致早停＋多数票 | 37.37% → 35.35% | 1,601,369 → 2,193,199 | 0 → 0 | 6 / 10 |
| Llama + dPRM | 五条一致早停＋票差按需评分 | 37.37% → 41.92% | 2,721,068 → 3,904,272 | 1,230 → 1,160 | 12 / 3 |

## 生成调度记录

| 模型 | 输出上限 | 本轮请求 | 峰值在途请求 | KV 抢占 | 生成耗时（秒） |
|---|---:|---:|---:|---:|---:|
| qwen | 4,096 | 20 | 20 | 0 | 69.1 |
| qwen | 8,192 | 3 | 3 | 0 | 132.0 |
| llama | 4,096 | 422 | 224 | 139 | 490.1 |
| llama | 8,192 | 169 | 150 | 135 | 867.4 |

## 复现

原始候选和步分取自 [PR #52 固定提交](https://github.com/zhaqian21/adaptive-ttc-lab/tree/2bb68c7ea3fb3529edca7472d50ba6c567100b90/experiments/general-ttc/results/gpqa-diamond-e2-replay)。沿用其 vLLM 启动参数，客户端根据 KV 缓存压力调整，并发最多 384。先启动 Qwen 服务完成对应生成，再切换 Llama。

```sh
tool=experiments/general-ttc/gpqa-replay
baseline=experiments/general-ttc/results/gpqa-diamond-e2-replay
python "$tool/repair.py" generate --model qwen --baseline "$baseline" --output work/repair/checkpoints
python "$tool/repair.py" generate --model llama --baseline "$baseline" --output work/repair/checkpoints
python "$tool/repair.py" merge --baseline "$baseline" --checkpoints work/repair/checkpoints --output work/repair/merged
python "$tool/score.py" --scorer versa --models "$VERSA_MODELS" --pool-dir work/repair/merged --output-dir work/repair/scores --candidate-selection work/repair/merged/selection.json
python "$tool/score.py" --scorer dprm --models "$DPRM_MODELS" --max-context 32768 --pool-dir work/repair/merged --output-dir work/repair/scores --candidate-selection work/repair/merged/selection.json
python "$tool/compare_repair.py" --baseline "$baseline" --run-dir work/repair --output work/repair/results
```

只复算已上传结果时，将 run-dir 指向本归档目录即可使用原始 PR #52 步分和新增步分离线回放。

- [comparison.csv](comparison.csv) 含 28 组精确前后指标和配对翻转。
- [replacement-attempts.jsonl.gz](replacement-attempts.jsonl.gz) 保存全部补跑请求的候选和用量。两份 repair-scores JSONL 保存新增的完整步分。
- 四份组合 JSONL 共 792 条逐题前后对照。
- [repair-summary.json](repair-summary.json) 保存实测并发、评分配置和补跑用量。
- [SHA256SUMS](SHA256SUMS) 核对归档。
