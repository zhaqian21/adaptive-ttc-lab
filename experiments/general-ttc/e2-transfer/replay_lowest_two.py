"""Compare mean, minimum and mean of the lowest two PRM step scores."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
from statistics import fmean

from archive_transfer import PAIR_LABELS, csv_rows
from replay_same_pool import PAIRS, audited_replay, load_sources, replay_row, sha256


REFERENCE_COMMIT = "49a8485afe5050e8468e4266864e1e0b23e0d457"
REFERENCE_DIR = Path(__file__).resolve().parents[1] / "results" / "mmlu-pro-e2-same-pool"
ARMS = {
    "stop5-mean": "平均步分",
    "stop5-min": "最低步分",
    "stop5-lowest-two": "最低两步均值",
}


def replay_question(original):
    reference = replay_row(original)
    outcomes = {arm: reference["outcomes"][arm] for arm in ("stop5-mean", "stop5-min")}
    minimum = outcomes["stop5-min"]
    lowest_steps = [sorted(candidate["step_scores"])[:2] for candidate in original["candidates"]]
    lowest_two_means = [fmean(scores) if scores else None for scores in lowest_steps]
    answers = reference["candidate_answers"]

    def rank(index):
        score = lowest_two_means[index]
        return bool(answers[index]), score if score is not None else -1.0

    selected = 0 if minimum["early_stopped"] else max(range(len(answers)), key=rank)
    prediction = answers[selected]
    outcomes["stop5-lowest-two"] = {
        **minimum,
        "prediction": prediction,
        "selected_candidate_index": selected,
        "correct": prediction == reference["gold"],
    }
    return {
        "task_id": reference["task_id"],
        "category": reference["category"],
        "gold": reference["gold"],
        "candidate_answers": answers,
        "candidate_lowest_step_scores": lowest_steps,
        "candidate_lowest_two_means": lowest_two_means,
        "outcomes": outcomes,
    }


def summarize(pair, rows):
    comparisons = []
    for arm in ARMS:
        current = [row["outcomes"][arm]["correct"] for row in rows]
        report = {
            "combination": pair,
            "arm": arm,
            "questions": len(rows),
            "correct": sum(current),
            "accuracy": sum(current) / len(rows),
        }
        for label, baseline in (("mean", "stop5-mean"), ("min", "stop5-min")):
            before = [row["outcomes"][baseline]["correct"] for row in rows]
            report[f"flip_correct_vs_{label}"] = sum(not x and y for x, y in zip(before, current))
            report[f"flip_wrong_vs_{label}"] = sum(x and not y for x, y in zip(before, current))
        comparisons.append(report)
    return comparisons


def replay_model(pair, base, checksums, expected, reference_dir):
    name = pair[0]
    rows, _, _, used = audited_replay(pair, base, checksums, expected, replay_question)
    reference_path = reference_dir / f"{name}.jsonl.gz"
    with gzip.open(reference_path, "rt", encoding="utf-8") as handle:
        reference_rows = list(map(json.loads, handle))
    if len(reference_rows) != len(rows):
        raise ValueError(f"Source and PR #49 question counts differ for {name}")
    for row, reference in zip(rows, reference_rows):
        if (
            any(row[field] != reference[field] for field in ("task_id", "category", "gold", "candidate_answers"))
            or any(row["outcomes"][arm] != reference["outcomes"][arm] for arm in ("stop5-mean", "stop5-min"))
        ):
            raise ValueError(f"Replay differs from PR #49 for {name} {row['task_id']}")
    return rows, summarize(name, rows), used, sha256(reference_path.read_bytes())


def write_report(path, comparisons):
    lines = [
        "# MMLU-Pro E2 最低两步均值回放", "",
        "四个模型组合分别用本轮 E2 的 1,400 题、每题十条的原始候选与完整 PRM 步分。"
        "Qwen + dPRM 来自 [PR #46](https://github.com/zhaqian21/adaptive-ttc-lab/pull/46)，"
        "其余三组来自 [PR #47](https://github.com/zhaqian21/adaptive-ttc-lab/pull/47)。",
        "前五条给出同一个有效答案时直接返回。分歧题在原十条候选中选优。"
        "最低两步均值取单条轨迹最低两个步分的平均。只有一个步分时用该分，"
        "无步分按原排序回退规则处理。优先排序有有效答案的候选，并列按原候选顺序。",
        "沿用原始生成与评分开销。平均步分和最低步分的预测及成本均逐题与 PR #49 核对。", "",
        "| 组合 | 分歧题选优 | 正确率（答对题数） | 相对平均步分（翻对 / 翻错） | 相对最低步分（翻对 / 翻错） |",
        "|---|---|---:|---:|---:|",
    ]
    for row in comparisons:
        mean = f"{row['flip_correct_vs_mean']} / {row['flip_wrong_vs_mean']}"
        minimum = f"{row['flip_correct_vs_min']} / {row['flip_wrong_vs_min']}"
        lines.append(
            f"| {PAIR_LABELS[row['combination']]} | {ARMS[row['arm']]} | "
            f"{row['accuracy']:.2%}（{row['correct']}） | {mean} | {minimum} |"
        )
    fence = chr(96) * 3
    lines.extend([
        "", "## 复现与逐题结果", "",
        "在本 PR 仓库根目录用 Python 3.8 或更新版本运行。脚本校验原始归档 SHA-256、"
        "冻结题单、候选顺序、PRM 步分和固定十条基线。", "", fence + "sh",
        "python -B experiments/general-ttc/e2-transfer/replay_lowest_two.py --output-dir replay-output",
        fence, "",
        "- [comparison.csv](comparison.csv) 记录正确率与相对两种基线的配对翻转数。",
        "- [Qwen + VersaPRM](qwen-versa.jsonl.gz)、[Llama + VersaPRM](llama-versa.jsonl.gz)、"
        "[Qwen + dPRM](qwen-dprm.jsonl.gz)、[Llama + dPRM](llama-dprm.jsonl.gz)"
        "各有 1,400 条逐题记录，含候选答案、每条候选的最低两个步分、三种规则的选择及开销。"
        "候选索引从零开始。",
        "- [sources.json](sources.json) 和 [SHA256SUMS](SHA256SUMS) 记录原始归档与生成文件的校验值。", "",
    ])
    path.write_bytes("\n".join(lines).encode("utf-8"))


def run(reference_dir, output):
    expected, archives, sources = load_sources()
    sources["reference"] = {"pull_request": 49, "commit": REFERENCE_COMMIT, "files": {}}
    with ThreadPoolExecutor(max_workers=len(PAIRS)) as pool:
        jobs = [pool.submit(replay_model, pair, *archives[pair[1]], expected, reference_dir) for pair in PAIRS]
        groups = [job.result() for job in jobs]
    output.mkdir(parents=True, exist_ok=True)
    files, comparisons = [], []
    for (pair, archive, _), (rows, table, used, reference_hash) in zip(PAIRS, groups):
        path = output / f"{pair}.jsonl.gz"
        with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
            for row in rows:
                zipped.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
        files.append(path)
        comparisons.extend(table)
        sources["archives"][archive]["files"].update(used)
        sources["reference"]["files"][path.name] = reference_hash
    csv_path = output / "comparison.csv"
    csv_rows(csv_path, comparisons)
    report = output / "README.md"
    write_report(report, comparisons)
    sources_path = output / "sources.json"
    sources_path.write_bytes((json.dumps(sources, indent=2, sort_keys=True) + "\n").encode())
    files.extend((csv_path, report, sources_path))
    checksums = "".join(f"{sha256(path.read_bytes())}  {path.name}\n" for path in sorted(files))
    (output / "SHA256SUMS").write_bytes(checksums.encode())
    for row in comparisons:
        print(row["combination"], row["arm"], row["correct"],
              row["flip_correct_vs_mean"], row["flip_wrong_vs_mean"],
              row["flip_correct_vs_min"], row["flip_wrong_vs_min"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.reference_dir, args.output_dir)
