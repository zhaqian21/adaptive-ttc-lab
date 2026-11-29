# MMLU-Pro 全量 E1 基线

Qwen2.5-7B-Instruct 和 Llama-3.1-8B-Instruct 各在官方 test 的 12,032 个题号上完成 E1。每个模型新增推理 10,632 题，复用 PR #45 dPRM 批次的 1,400 条 E1 预测。单次直接作答的输出上限是 1,024 token，生成输入沿用通用 E1 提示，PRM 调用为 0。

| 领域 | 题数 | Qwen 答对数与正确率 | Llama 答对数与正确率 |
|---|---:|---:|---:|
| 总体 | 12,032 | 6,243（51.89%） | 5,425（45.09%） |
| 生物 | 717 | 502（70.01%） | 465（64.85%） |
| 商业 | 789 | 448（56.78%） | 382（48.42%） |
| 化学 | 1,132 | 551（48.67%） | 447（39.49%） |
| 计算机 | 410 | 220（53.66%） | 190（46.34%） |
| 经济 | 844 | 528（62.56%） | 481（56.99%） |
| 工程 | 969 | 356（36.74%） | 238（24.56%） |
| 健康与医学 | 818 | 437（53.42%） | 455（55.62%） |
| 历史 | 381 | 163（42.78%） | 156（40.94%） |
| 法律 | 1,101 | 323（29.34%） | 326（29.61%） |
| 数学 | 1,351 | 862（63.80%） | 660（48.85%） |
| 其他 | 924 | 458（49.57%） | 424（45.89%） |
| 哲学 | 499 | 234（46.89%） | 195（39.08%） |
| 物理 | 1,299 | 681（52.42%） | 515（39.65%） |
| 心理学 | 798 | 480（60.15%） | 491（61.53%） |

## 题单与旧结果对齐

- 官方 Parquet 锁定在 [Hugging Face 提交](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be)。原题单和预测取自 [PR #45](https://github.com/zhaqian21/adaptive-ttc-lab/tree/7e3e36afd426de8f74a3e65edf787301e5f80529/experiments/general-ttc/results/mmlu-pro-1400)。
- 对旧题按官方题号连接。正规化空白后核对题干和选项集合，按选项文本把作答映射到官方选项字母。其中 20 道旧题的选项顺序有变，仍使用历史提示产生的作答。官方答案键与旧键实际指向不同选项的题号保存在汇总 JSON。原始字母和旧评分保存在逐题文件里。

## 归档与复现

- [comparison.csv](comparison.csv) 包含总体和 14 个领域的精确题量、正确题数、正确率和 token。
- [predictions-full.jsonl.gz](predictions-full.jsonl.gz) 每个官方题号一行，含两个模型的作答和来源。runs 下保存两份新跑的原始生成记录和配置。
- [summary.json](summary.json) 含数据版本、重用范围和按官方键重评前后的计数。[SHA256SUMS](SHA256SUMS) 校验归档。
- 新题按官方题号升序，通过下文命令生成固定补集。已上传的原始预测可直接用同一合并脚本重算。

需要 Python 和 PyArrow。下载锁定的官方 parquet，以及 VersaPRM 提交 [81a3c99](https://github.com/UW-Madison-Lee-Lab/VersaPRM/blob/81a3c993eb80c38ee3900405bee67405dd79f610/synth_cot_generation/data/mmlu_eval_questions.json) 中的原始评测题单。下列命令从仓库根目录运行。

```sh
root=experiments/general-ttc
old=$root/results/mmlu-pro-1400
new=$root/results/mmlu-pro-full-e1
python "$root/mmlu-full-e1/prepare_full.py" mmlu-pro-test.parquet mmlu-eval.json "$old/mmlu-pro-1400.json.gz" mmlu-pro-new.json
python "$root/mmlu-full-e1/combine_full.py" mmlu-pro-test.parquet mmlu-eval.json "$old" mmlu-pro-new.json "$new/runs" out
```

重新生成时，启动与旧归档相同的 vLLM 0.33.0 单卡 BF16 生成服务。服务参数为 max-model-len=32768、启用前缀缓存。Qwen 初始 96 并发阶段使用 max-num-seqs=112、max-num-batched-tokens=8192 和 0.60 显存比例。切换后设 max-num-seqs=288、max-num-batched-tokens=16384 和 0.92 显存比例，Qwen 256 并发，Llama 192 并发。对应模型就绪后执行以下命令，服务别名分别为 published-qwen25 和 published-llama31。

```sh
python "$root/run.py" --manifest mmlu-pro-new.json --output "runs/$model" --method E1 \
  --generator-url http://127.0.0.1:19520/v1 --generator-model "$alias" --seed 0 \
  --max-tokens 1024 --search-steps 2 --workers "$workers" --code-revision 2046e098ed83869a4d71fe772cc18b62336ac3de
```
