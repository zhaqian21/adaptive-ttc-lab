# MMLU-Pro E2 五条一致早停＋最低步分

四个组合补跑 E1 的同一批 10,632 个官方题号。每条最多 1,024 输出 token，种子 0 和 96 并发，前五条有效答案一致时直接返回，否则补到 10 条并以最低步分选优。走完四组需要分别启用对应的生成和评分模型。每组实测时间按新增题统计。

全量栏合并 PR #46/#47 的 1,400 道旧题，按官方选项文本和答案键对齐。[逐领域表](comparison.csv) 另列新增题和合并全量的正确率与开销。四份压缩逐题记录含新增候选的答案、逐步分数、请求数、token、种子和最终选择。原始生成文本保存在 AutoDL 实验目录，旧题原始轨迹见 PR #46/#47。

| 组合 | 新增正确率 | 合并全量正确率 | 新增总 token | 新增 PRM 调用 | 新增耗时（秒） |
|---|---:|---:|---:|---:|---:|
| qwen-dprm | 67.42% | 67.10% | 78,583,227 | 61,770 | 12563.8 |
| llama-dprm | 67.17% | 66.76% | 119,560,254 | 78,230 | 21984.8 |
| qwen-versa | 65.14% | 64.82% | 76,332,444 | 61,420 | 11640.2 |
| llama-versa | 64.32% | 64.00% | 115,951,917 | 77,840 | 20729.3 |

复现使用同一固定补集与 PR #46 的框架。按 PR #47 各组的 pinned vLLM 和 PRM 配置启动服务，先按原流程预热冻结旧题单的前 8 题。正式参数如下。

```sh
python experiments/general-ttc/run.py --manifest mmlu-pro-new.json --output result --method E2 --generator-url http://127.0.0.1:18420/v1 \
  --generator-model "$alias" --prm-url http://127.0.0.1:18423 --seed 0 --k 10 --max-tokens 1024 --workers 96 \
  --prm-aggregation min --agreement-stop 5 --code-revision 275f76459db89fab7ceca84b46d8f0373d224513
```
