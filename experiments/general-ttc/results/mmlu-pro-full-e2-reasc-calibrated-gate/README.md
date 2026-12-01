# MMLU-Pro 1→3 置信度门槛校准

用冻结 1,400 题的标签，在全部首条置信度切点上找总 token 节省最多的门槛。准确率相对同池固定 3 条＋PRM 最低步分最多下降 0.5 个百分点，校准集最多净少答对 7 题。
同分候选成组选入，阈值精确值见 sources.json。带有效答案的首条达标就早停，否则用原三条 PRM 结果。另用 10,632 题验证锁定门槛，最多净少答对 53 题。

## 10,632 题保留集

| 模型组合 | 门槛 | 早停题数 | 固定三条正确率 | 校准版正确率 | 正确率变化（百分点） | 总 token 节省 | 达标 |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen + dPRM | 12.1046 → 11.9298 | 1,932 | 62.35% | 61.55% | -0.80 | 14.39% | 否 |
| Llama + dPRM | 8.0810 → 6.8972 | 2,055 | 58.47% | 57.20% | -1.27 | 13.48% | 否 |
| Qwen + VersaPRM | 12.0853 → 11.5401 | 2,182 | 60.93% | 60.05% | -0.87 | 16.24% | 否 |
| Llama + VersaPRM | 8.2567 → 6.4642 | 2,980 | 57.16% | 55.49% | -1.66 | 19.58% | 否 |

## 两批题共同选出的候选门槛

这一轮分别约束两批题的正确率降幅都在 0.5 个百分点以内，并选择合计最省 token 的门槛。由于 10,632 题也参与了选阈值，下表是数据内结果，后续需要用其他题验证。

| 模型组合 | 门槛 | 早停题数（10,632 题） | 正确率变化（百分点） | 总 token 节省 |
|---|---:|---:|---:|---:|
| Qwen + dPRM | 12.4919 | 1,586 | -0.50 | 11.45% |
| Llama + dPRM | 7.5724 | 1,098 | -0.50 | 7.21% |
| Qwen + VersaPRM | 12.2489 | 1,698 | -0.50 | 12.06% |
| Llama + VersaPRM | 7.2659 | 1,445 | -0.50 | 9.29% |

汇总 CSV 保留固定三条、原门槛、仅校准集门槛和两批题共同选出的门槛在两个题集上的统计。
成本按原始生成 token 与 PRM 输入 token 计算。逐题文件保留四个策略的预测与开销。

[汇总 CSV](comparison.csv) · [阈值与输入](sources.json) · [校验和](SHA256SUMS)

[Qwen + dPRM 逐题结果](qwen-dprm.jsonl.gz) · [Llama + dPRM 逐题结果](llama-dprm.jsonl.gz) · [Qwen + VersaPRM 逐题结果](qwen-versa.jsonl.gz) · [Llama + VersaPRM 逐题结果](llama-versa.jsonl.gz)

## 复现

从仓库根目录执行。脚本根据固定提交与 SHA-256 校验和读取输入，缺失的档案会自动下载。

~~~sh
python -B experiments/general-ttc/mmlu-full-e2/calibrate_reasc_one_to_three.py \
  --replay experiments/general-ttc/results/mmlu-pro-full-e2-reasc-one-to-three \
  --original replay-inputs/mmlu-pro-full-e2-stop5-min --history replay-inputs \
  --output replay-output
~~~
