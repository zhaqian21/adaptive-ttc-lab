"""Replay the frozen MMLU-Pro E2 policies on freshly generated GPQA Diamond candidates."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
import math
import shutil
from pathlib import Path
from statistics import fmean

from pools import load_pools


GATES = {
    "qwen-versa": (7, 0),
    "llama-versa": (0, 3),
    "qwen-dprm": (0, 5),
    "llama-dprm": (0, 4),
}
PAIR_LABELS = {
    "qwen-versa": "Qwen + VersaPRM",
    "llama-versa": "Llama + VersaPRM",
    "qwen-dprm": "Qwen + dPRM",
    "llama-dprm": "Llama + dPRM",
}
ARMS = {
    "fixed-mean": "固定 10 条＋平均",
    "fixed-min": "固定 10 条＋最低",
    "stop5-mean": "五条一致早停＋平均",
    "stop5-min": "五条一致早停＋最低",
    "stop5-lowest-two": "五条一致早停＋最低两步均值",
    "stop5-vote": "五条一致早停＋多数票",
    "stop5-gate-min": "五条一致早停＋票差按需评分",
}
FIELDS = ("correct", "generation_calls", "generation_input_tokens",
          "generation_output_tokens", "prm_calls", "prm_input_tokens")


def rank(candidates, rule):
    def key(index):
        values = candidates[index]["step_scores"]
        reduce = {"mean": fmean, "min": min, "lowest-two": lambda x: fmean(sorted(x)[:2])}[rule]
        score = reduce(values) if values else -1.0
        return bool(candidates[index]["answer"]), score

    return max(range(len(candidates)), key=key)


def candidate_outcome(row, candidates, index, count, route):
    visited = candidates[:count]
    prediction = candidates[index]["answer"] if index is not None else None
    return {
        "prediction": prediction, "selected_cot_id": candidates[index]["cot_id"] if index is not None else None,
        "correct": prediction == row["gold"], "route": route,
        "generation_calls": count,
        "generation_input_tokens": sum(c["generation_input_tokens"] for c in visited),
        "generation_output_tokens": sum(c["generation_output_tokens"] for c in visited),
        "prm_calls": sum(c["prm_calls"] for c in visited) if route == "prm" else 0,
        "prm_input_tokens": sum(c["prm_input_tokens"] for c in visited) if route == "prm" else 0,
    }


def replay_question(row, candidates, gate):
    answers = [candidate["answer"] for candidate in candidates]
    early = len(candidates) >= 5 and bool(answers[0]) and answers[:5] == [answers[0]] * 5
    generated = 5 if early else len(candidates)
    votes = Counter(answer for answer in answers[:generated] if answer)
    majority = max(votes, key=votes.get, default=None)
    highest, runner_up = (sorted(votes.values(), reverse=True) + [0, 0])[:2]
    margin = highest - runner_up
    use_vote = highest >= gate[0] and margin >= gate[1]
    ranked = {rule: rank(candidates, rule) for rule in ("mean", "min", "lowest-two")}
    majority_index = answers.index(majority) if majority else None

    def outcome(index, count, route):
        return candidate_outcome(row, candidates, index, count, route)

    outcomes = {
        "fixed-mean": outcome(ranked["mean"], len(candidates), "prm"),
        "fixed-min": outcome(ranked["min"], len(candidates), "prm"),
    }
    if early:
        outcomes.update({arm: outcome(0, 5, "agreement") for arm in ARMS if arm.startswith("stop5-")})
    else:
        for rule in ("mean", "min", "lowest-two"):
            outcomes["stop5-" + rule] = outcome(ranked[rule], generated, "prm")
        outcomes["stop5-vote"] = outcome(majority_index, generated, "vote")
        selected, route = (majority_index, "vote") if use_vote else (ranked["min"], "prm")
        outcomes["stop5-gate-min"] = outcome(selected, generated, route)
    return {
        "task_id": row["task_id"], "gold": row["gold"], "category": row["category"],
        "early_stopped": early, "vote_counts": dict(votes), "leading_votes": highest, "vote_margin": margin,
        "candidates": candidates, "outcomes": outcomes,
    }


def load_scores(path):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = tuple(row[field] for field in ("model", "task_id", "cot_id"))
            if key in records:
                raise ValueError(f"Duplicate PRM result: {path} {key}")
            records[key] = {k: v for k, v in row.items() if k not in ("model", "task_id", "cot_id")}
    return records


def summarize(pair, rows):
    table = []
    for arm in ARMS:
        outcomes = [row["outcomes"][arm] for row in rows]
        total = {key: sum(row[key] for row in outcomes) for key in FIELDS}
        table.append({
            "combination": pair, "arm": arm, "questions": len(rows),
            "accuracy": total["correct"] / len(rows), **total,
            "total_tokens": sum(total[k] for k in ("generation_input_tokens",
                                                            "generation_output_tokens", "prm_input_tokens")),
        })
    return table


def write_report(output, comparison, generation_stats):
    lines = [
        "# GPQA Diamond E2 自生成候选回放", "",
        "原始 GPQA Diamond 全量 198 题。题目取自 Rein 等人发布的 GPQA，经 OpenAI simple-evals 镜像下载。"
        "选项顺序由题号和种子 0 固定，两套生成模型共享同一题单和选项顺序。",
        "Qwen2.5-7B-Instruct 和 Llama-3.1-8B-Instruct 各自直接生成每题 10 条轨迹。"
        "生成提示、逐候选种子派生、温度 0.7、top-p 0.9 和输出上限 1,024 与本轮 MMLU-Pro E2 相同。"
        "vLLM 0.33.0 使用 95% 显存预算、16,384 批 token 上限和 384 路候选并发，保留每次请求的真实 token 用量。",
        "两个 PRM 对两份新候选池各评分一遍，批量保留完整步分。"
        "固定 10 条、五条一致早停、最低步分和最低两步均值均使用上述同一批候选。"
        "触及生成上限的候选数为 Qwen "
        f"{generation_stats['qwen']['finish_reason_counts'].get('length', 0)} 和 Llama "
        f"{generation_stats['llama']['finish_reason_counts'].get('length', 0)}，各有 1,980 条候选。"
        "回放保留这些候选的真实输出与解析状态。",
        "票差门槛沿用 [PR #50](https://github.com/zhaqian21/adaptive-ttc-lab/pull/50) 的最多低一个百分点配置。"
        "当最高票数和前两名票差都达到门槛时选多数票。Qwen + VersaPRM、Llama + VersaPRM、"
        "Qwen + dPRM、Llama + dPRM 的两道门槛分别为 (7,0)、(0,3)、(0,5)、(0,4)。",
        "总 token 为生成请求的实际输入输出用量和 PRM 实际输入 token 之和。"
        "早停与按需评分的用量根据这些逐请求记录回算，PRM 调用统计逻辑轨迹评分数。", "",
        "| 组合 | 规则 | 正确率（答对数） | 总 token | PRM 输入 token | PRM 调用 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in comparison:
        lines.append(
            f"| {PAIR_LABELS[row['combination']]} | {ARMS[row['arm']]} | "
            f"{row['accuracy']:.2%}（{row['correct']}） | {row['total_tokens']:,} | "
            f"{row['prm_input_tokens']:,} | {row['prm_calls']:,} |"
        )
    lines.extend([
        "", "## 来源和逐题结果", "",
        "- [questions.json](questions.json) 含冻结的题号、选项顺序、标准答案和原始数据 SHA-256。",
        "- [Qwen 候选](qwen-pool.jsonl.gz) 和 [Llama 候选](llama-pool.jsonl.gz) 各有 1,980 条新生成轨迹，"
        "保存候选顺序、随机种子、文本和请求用量。各自的 generation.json 保存模型版本和运行参数。",
        "- [scorers.json](scorers.json) 记录评分器与适配器和冻结的门槛。",
        "- [comparison.csv](comparison.csv) 汇总准确率和分项 token。四个组合的 JSONL 每题保存所有原始步分、"
        "候选答案和七种规则的逐题结果。",
        "- [SHA256SUMS](SHA256SUMS) 核对提交文件。", "",
        "## 复现", "",
        "在仓库根目录运行以下命令。按当前模型启用 vLLM 的 BF16 服务，模型名分别为 "
        "published-qwen25 和 published-llama31，绑定本机 19520 端口。"
        "评分前停止生成服务。模型目录参数沿用通用框架的 VersaPRM 与 dPRM 布局。", "",
    ])
    runner = "experiments/general-ttc/gpqa-replay"
    fence = chr(96) * 3
    lines.extend([
        fence + "sh",
        f"python {runner}/prepare.py --output work/gpqa/questions.json",
        "# 对 Qwen 和 Llama 分别设置权重目录 MODEL_PATH，模型别名依次为 published-qwen25 和 published-llama31",
        'vllm serve "$MODEL_PATH" --host 127.0.0.1 --port 19520 --served-model-name "$MODEL_ALIAS"'
        " --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 32768 --max-num-seqs 384"
        " --max-num-batched-tokens 16384 --gpu-memory-utilization 0.95 --enable-prefix-caching --generation-config vllm",
        "# 对应服务就绪后，在另一个终端执行相应的生成命令",
        f"python {runner}/generate.py --model qwen --manifest work/gpqa/questions.json --output-dir work/gpqa/pools",
        f"python {runner}/generate.py --model llama --manifest work/gpqa/questions.json --output-dir work/gpqa/pools",
        f'python {runner}/score.py --scorer versa --models "$VERSA_MODELS" --pool-dir work/gpqa/pools --output-dir work/gpqa/scores',
        f'python {runner}/score.py --scorer dprm --models "$DPRM_MODELS" --pool-dir work/gpqa/pools --output-dir work/gpqa/scores',
        f"python {runner}/replay.py --manifest work/gpqa/questions.json --pool-dir work/gpqa/pools"
        " --scores-dir work/gpqa/scores --output-dir work/gpqa/results",
        fence, "",
    ])
    (output / "README.md").write_bytes("\n".join(lines).encode())


def run(manifest, pool_dir, scores_dir, output):
    rows, provenance = load_pools(pool_dir)
    frozen = json.loads(manifest.read_bytes())
    manifest_sha = sha256(manifest.read_bytes()).hexdigest()
    for model in ("qwen", "llama"):
        cfg = json.loads((pool_dir / f"{model}-generation.json").read_bytes())
        official = [{k: row[k] for k in ("task_id", "category", "subcategory", "question", "options", "gold")}
                    for row in rows if row["model"] == model]
        if cfg["manifest_sha256"] != manifest_sha or official != frozen["questions"]:
            raise ValueError(f"Generated pools do not use the supplied frozen manifest: {model}")
    scores = {name: load_scores(scores_dir / f"{name}.jsonl") for name in ("versa", "dprm")}
    metadata = {name: json.loads((scores_dir / f"{name}-metadata.json").read_bytes()) for name in scores}
    if any(m["pools_sha256"] != provenance for m in metadata.values()):
        raise ValueError("PRMs scored different generation archives")
    required = {(row["model"], row["task_id"], c["cot_id"]) for row in rows for c in row["candidates"]}
    if len(required) != 3960 or any(values.keys() != required for values in scores.values()):
        raise ValueError("Incomplete or extraneous PRM score records")

    output.mkdir(parents=True, exist_ok=True)
    comparison, files = [], []
    for pair, gate in GATES.items():
        model, scorer = pair.split("-")
        replays = []
        for row in (value for value in rows if value["model"] == model):
            candidates = []
            for trajectory in row["candidates"]:
                key = model, row["task_id"], trajectory["cot_id"]
                scored = scores[scorer][key]
                count = len(trajectory["steps"]) + bool(trajectory["answer"])
                values = scored["step_scores"]
                if (len(values) != count or scored["scored_step_count"] != count
                        or scored["prm_calls"] != bool(count)
                        or not all(math.isfinite(x) and 0 <= x <= 1 for x in values)):
                    raise ValueError(f"Invalid or incomplete PRM scores: {pair} {key}")
                candidates.append({
                    **{field: trajectory[field] for field in (
                        "cot_id", "answer", "seed", "generation_input_tokens",
                        "generation_output_tokens", "finish_reason")},
                    **scored,
                })
            replays.append(replay_question(row, candidates, gate))
        comparison.extend(summarize(pair, replays))
        target = output / f"{pair}.jsonl.gz"
        with target.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as handle:
            for row in replays:
                handle.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
        files.append(target)
    table = output / "comparison.csv"
    with table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, comparison[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparison)
    (output / "questions.json").write_bytes(manifest.read_bytes())
    generation_stats = {}
    for model in ("qwen", "llama"):
        candidates = [c for row in rows if row["model"] == model for c in row["candidates"]]
        generation_stats[model] = {
            "finish_reason_counts": dict(Counter(c["finish_reason"] for c in candidates)),
            "invalid_answers": sum(c["answer"] is None for c in candidates),
        }
    provenance = {"scorers": metadata, "generation": generation_stats, "mmlu_vote_gate_pr": 50,
                  "mmlu_vote_gate_commit": "a7487998fe9115634771c6b675de080c6047b68a", "vote_gates": GATES}
    (output / "scorers.json").write_bytes((json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode())
    for model in ("qwen", "llama"):
        for suffix in ("pool.jsonl.gz", "generation.json"):
            name = f"{model}-{suffix}"
            shutil.copyfile(pool_dir / name, output / name)
            files.append(output / name)
    write_report(output, comparison, generation_stats)
    files.extend(output / name for name in ("comparison.csv", "questions.json", "scorers.json", "README.md"))
    checksums = "".join(f"{sha256(file.read_bytes()).hexdigest()}  {file.name}\n" for file in sorted(files))
    (output / "SHA256SUMS").write_bytes(checksums.encode())
    print(table.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "pool-dir", "scores-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.manifest, args.pool_dir, args.scores_dir, args.output_dir)
