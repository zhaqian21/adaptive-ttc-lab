# GPQA Diamond E2 自生成候选回放

原始 GPQA Diamond 全量 198 题。题目取自 Rein 等人发布的 GPQA，经 OpenAI simple-evals 镜像下载。选项顺序由题号和种子 0 固定，两套生成模型共享同一题单和选项顺序。
Qwen2.5-7B-Instruct 和 Llama-3.1-8B-Instruct 各自直接生成每题 10 条轨迹。生成提示、逐候选种子派生、温度 0.7、top-p 0.9 和输出上限 1,024 与本轮 MMLU-Pro E2 相同。vLLM 0.33.0 使用 95% 显存预算、16,384 批 token 上限和 384 路候选并发，保留每次请求的真实 token 用量。
两个 PRM 对两份新候选池各评分一遍，批量保留完整步分。固定 10 条、五条一致早停、最低步分和最低两步均值均使用上述同一批候选。触及生成上限的候选数为 Qwen 20 和 Llama 422，各有 1,980 条候选。回放保留这些候选的真实输出与解析状态。
票差门槛沿用 [PR #50](https://github.com/zhaqian21/adaptive-ttc-lab/pull/50) 的最多低一个百分点配置。当最高票数和前两名票差都达到门槛时选多数票。Qwen + VersaPRM、Llama + VersaPRM、Qwen + dPRM、Llama + dPRM 的两道门槛分别为 (7,0)、(0,3)、(0,5)、(0,4)。
总 token 为生成请求的实际输入输出用量和 PRM 实际输入 token 之和。早停与按需评分的用量根据这些逐请求记录回算，PRM 调用统计逻辑轨迹评分数。

| 组合 | 规则 | 正确率（答对数） | 总 token | PRM 输入 token | PRM 调用 |
|---|---|---:|---:|---:|---:|
| Qwen + VersaPRM | 固定 10 条＋平均 | 43.43%（86） | 2,292,400 | 1,118,211 | 1,980 |
| Qwen + VersaPRM | 固定 10 条＋最低 | 42.42%（84） | 2,292,400 | 1,118,211 | 1,980 |
| Qwen + VersaPRM | 五条一致早停＋平均 | 42.42%（84） | 1,865,923 | 838,578 | 1,440 |
| Qwen + VersaPRM | 五条一致早停＋最低 | 41.92%（83） | 1,865,923 | 838,578 | 1,440 |
| Qwen + VersaPRM | 五条一致早停＋最低两步均值 | 40.40%（80） | 1,865,923 | 838,578 | 1,440 |
| Qwen + VersaPRM | 五条一致早停＋多数票 | 37.37%（74） | 1,027,345 | 0 | 0 |
| Qwen + VersaPRM | 五条一致早停＋票差按需评分 | 43.43%（86） | 1,511,482 | 484,137 | 870 |
| Llama + VersaPRM | 固定 10 条＋平均 | 39.39%（78） | 3,247,266 | 1,585,093 | 1,980 |
| Llama + VersaPRM | 固定 10 条＋最低 | 39.39%（78） | 3,247,266 | 1,585,093 | 1,980 |
| Llama + VersaPRM | 五条一致早停＋平均 | 39.39%（78） | 3,071,156 | 1,469,787 | 1,790 |
| Llama + VersaPRM | 五条一致早停＋最低 | 39.90%（79） | 3,071,156 | 1,469,787 | 1,790 |
| Llama + VersaPRM | 五条一致早停＋最低两步均值 | 38.89%（77） | 3,071,156 | 1,469,787 | 1,790 |
| Llama + VersaPRM | 五条一致早停＋多数票 | 37.37%（74） | 1,601,369 | 0 | 0 |
| Llama + VersaPRM | 五条一致早停＋票差按需评分 | 37.88%（75） | 2,527,206 | 925,837 | 1,010 |
| Qwen + dPRM | 固定 10 条＋平均 | 45.45%（90） | 2,319,538 | 1,145,349 | 1,980 |
| Qwen + dPRM | 固定 10 条＋最低 | 51.01%（101） | 2,319,538 | 1,145,349 | 1,980 |
| Qwen + dPRM | 五条一致早停＋平均 | 45.45%（90） | 1,889,387 | 862,042 | 1,440 |
| Qwen + dPRM | 五条一致早停＋最低 | 51.01%（101） | 1,889,387 | 862,042 | 1,440 |
| Qwen + dPRM | 五条一致早停＋最低两步均值 | 47.98%（95） | 1,889,387 | 862,042 | 1,440 |
| Qwen + dPRM | 五条一致早停＋多数票 | 37.37%（74） | 1,027,345 | 0 | 0 |
| Qwen + dPRM | 五条一致早停＋票差按需评分 | 51.01%（101） | 1,599,666 | 572,321 | 1,000 |
| Llama + dPRM | 固定 10 条＋平均 | 38.38%（76） | 3,287,252 | 1,625,079 | 1,980 |
| Llama + dPRM | 固定 10 条＋最低 | 36.87%（73） | 3,287,252 | 1,625,079 | 1,980 |
| Llama + dPRM | 五条一致早停＋平均 | 38.38%（76） | 3,110,595 | 1,509,226 | 1,790 |
| Llama + dPRM | 五条一致早停＋最低 | 36.36%（72） | 3,110,595 | 1,509,226 | 1,790 |
| Llama + dPRM | 五条一致早停＋最低两步均值 | 38.89%（77） | 3,110,595 | 1,509,226 | 1,790 |
| Llama + dPRM | 五条一致早停＋多数票 | 37.37%（74） | 1,601,369 | 0 | 0 |
| Llama + dPRM | 五条一致早停＋票差按需评分 | 37.37%（74） | 2,721,068 | 1,119,699 | 1,230 |

## 来源和逐题结果

- [questions.json](questions.json) 含冻结的题号、选项顺序、标准答案和原始数据 SHA-256。
- [Qwen 候选](qwen-pool.jsonl.gz) 和 [Llama 候选](llama-pool.jsonl.gz) 各有 1,980 条新生成轨迹，保存候选顺序、随机种子、文本和请求用量。各自的 generation.json 保存模型版本和运行参数。
- [scorers.json](scorers.json) 记录评分器与适配器和冻结的门槛。
- [comparison.csv](comparison.csv) 汇总准确率和分项 token。四个组合的 JSONL 每题保存所有原始步分、候选答案和七种规则的逐题结果。
- [SHA256SUMS](SHA256SUMS) 核对提交文件。

## 复现

在仓库根目录运行以下命令。按当前模型启用 vLLM 的 BF16 服务，模型名分别为 published-qwen25 和 published-llama31，绑定本机 19520 端口。评分前停止生成服务。模型目录参数沿用通用框架的 VersaPRM 与 dPRM 布局。

```sh
python experiments/general-ttc/gpqa-replay/prepare.py --output work/gpqa/questions.json
# 对 Qwen 和 Llama 分别设置权重目录 MODEL_PATH，模型别名依次为 published-qwen25 和 published-llama31
vllm serve "$MODEL_PATH" --host 127.0.0.1 --port 19520 --served-model-name "$MODEL_ALIAS" --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 32768 --max-num-seqs 384 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.95 --enable-prefix-caching --generation-config vllm
# 对应服务就绪后，在另一个终端执行相应的生成命令
python experiments/general-ttc/gpqa-replay/generate.py --model qwen --manifest work/gpqa/questions.json --output-dir work/gpqa/pools
python experiments/general-ttc/gpqa-replay/generate.py --model llama --manifest work/gpqa/questions.json --output-dir work/gpqa/pools
python experiments/general-ttc/gpqa-replay/score.py --scorer versa --models "$VERSA_MODELS" --pool-dir work/gpqa/pools --output-dir work/gpqa/scores
python experiments/general-ttc/gpqa-replay/score.py --scorer dprm --models "$DPRM_MODELS" --pool-dir work/gpqa/pools --output-dir work/gpqa/scores
python experiments/general-ttc/gpqa-replay/replay.py --manifest work/gpqa/questions.json --pool-dir work/gpqa/pools --scores-dir work/gpqa/scores --output-dir work/gpqa/results
```
