"""Calibrate the ReASC 1-to-3 gate on the frozen MMLU-Pro subset."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

from archive_full_e2 import compact
from replay_full_e2_ablation import (
    BASELINE as ORIGINAL_COMMIT, BASELINE_INDEX, BASELINE_PREFIX, N, PAIRS, PINNED_RESULTS, TOKENS,
    checked, historical_rows, index, rows, totals, write_rows,
)
from replay_reasc_one_to_three import BASELINE, IDENTITY, POLICY as OLD


REPLAY_COMMIT = "d435bfa9c64c9c968802e004fc96a2070147ca85"
REPLAY_INDEX = "12f34f77a79f71c948aca1b2b01b46bf36aa30c75cb86fb7ccc401c891d46763"
REPLAY_PREFIX = f"{PINNED_RESULTS}/mmlu-pro-full-e2-reasc-one-to-three"
NEW = "reasc-1to3-calibrated-min"
EXPLORATORY = "reasc-1to3-both-splits-min"
SPLITS = {"reused-online": ("calibration", 1400), "new": ("held-out", N - 1400)}
LOSS_DENOMINATOR = 200  # At most 0.5 percentage points below fixed K=3.


def load_pair(pair, args, replay_index, original_index):
    filename = f"{pair}.jsonl.gz"
    replay = rows(checked(args.replay / filename, replay_index[filename],
                          (REPLAY_COMMIT, f"{REPLAY_PREFIX}/{filename}")))
    original_name = f"runs/{pair}/predictions.jsonl.gz"
    original = rows(checked(args.original / original_name, original_index[original_name],
                            (ORIGINAL_COMMIT, f"{BASELINE_PREFIX}/{original_name}")))
    history = historical_rows(args.history, pair, compact)
    if len(replay) != N or len(original) != N:
        raise ValueError(f"Incomplete archived coverage: {pair}")
    aligned = []
    for row, raw in zip(replay, original):
        qid = row["question_id"]
        if any(row[key] != raw[key] for key in IDENTITY):
            raise ValueError(f"Mismatched source question: {pair}/{qid}")
        if raw["origin"] == "reused-online":
            archived = history.pop(raw["task_id"])
            if archived["gold"] != raw["legacy_gold"] or archived["category"] != raw["category"]:
                raise ValueError(f"Mismatched historical question: {pair}/{qid}")
            first = archived["candidates"][0]
        else:
            first = raw["candidates"][0]
            if first["answer"] != row["first_answer"]:
                raise ValueError(f"Mismatched first candidate: {pair}/{qid}")
        usage = {field: first[field] for field in ("input_tokens", "output_tokens")}
        baseline, old = (row["outcomes"][method] for method in (BASELINE, OLD))
        if (first["index"] != 0 or any(not 0 <= value <= baseline[field] for field, value in usage.items())
                or (old["route"] == "single-confidence" and any(old[k] != v for k, v in usage.items()))):
            raise ValueError(f"Mismatched candidate token usage: {pair}/{qid}")
        first_outcome = {
            "prediction": row["first_answer"], "correct": row["first_answer"] == row["gold"],
            "selected": 0, "route": "single-confidence", "generator_calls": 1,
            **usage, "prm_calls": 0, "prm_input_tokens": 0,
        }
        aligned.append({**row, "split": SPLITS[raw["origin"]][0], "first_outcome": first_outcome})
    if history or [r["question_id"] for r in aligned] != sorted({r["question_id"] for r in aligned}):
        raise ValueError(f"Unexpected question coverage: {pair}")
    return aligned


def choose_gate(questions, split_sizes):
    allowed_loss = {split: count // LOSS_DENOMINATOR for split, count in split_sizes.items()}
    valid = sorted((row for row in questions if row["first_answer"]),
                   key=lambda row: row["first_confidence"], reverse=True)
    saved = early = 0
    deltas = Counter()
    best = {"threshold": None, "saved_tokens": 0, "correct_delta": 0, "early_stops": 0}
    for confidence, tied_rows in groupby(valid, key=lambda row: row["first_confidence"]):
        for row in tied_rows:
            first = row["first_outcome"]
            fixed = row["outcomes"][BASELINE]
            saved += sum(fixed[field] - first[field] for field in TOKENS)
            deltas[row["split"]] += int(first["correct"]) - int(fixed["correct"])
            early += 1
        if saved > best["saved_tokens"] and all(deltas[split] >= -limit for split, limit in allowed_loss.items()):
            best = {"threshold": confidence, "saved_tokens": saved,
                    "correct_delta": sum(deltas.values()), "early_stops": early}
    return best


def evaluate(pair, questions, gates):
    for row in questions:
        for method, gate in gates.items():
            use_first = gate is not None and bool(row["first_answer"]) and row["first_confidence"] >= gate
            row["outcomes"][method] = (row["first_outcome"] if use_first
                                       else {**row["outcomes"][BASELINE], "route": "fixed3-min-fallback"})
    for split, count in SPLITS.values():
        subset = [r for r in questions if r["split"] == split]
        if len(subset) != count:
            raise ValueError(f"Unexpected split coverage: {pair}/{split}")
        baseline, *policies = totals(pair, subset, (BASELINE, OLD, *gates))
        for stat in (baseline, *policies):
            method = stat["method"]
            delta = stat["correct"] - baseline["correct"]
            stat.pop("extended_to_ten")
            yield {
                "split": split, **stat,
                "early_stops": sum(r["outcomes"][method]["generator_calls"] == 1 for r in subset),
                "correct_delta": delta, "accuracy_delta_pp": 100 * delta / count,
                "saved_tokens": baseline["total_tokens"] - stat["total_tokens"],
                "saved_token_fraction": 1 - stat["total_tokens"] / baseline["total_tokens"],
                "within_loss_limit": delta >= -(count // LOSS_DENOMINATOR),
            }


def write_report(path, old_gates, selected, exploratory, summary):
    def threshold(value):
        return "关闭早停" if value is None else f"{value:.4f}"

    lines = [
        "# MMLU-Pro 1→3 置信度门槛校准", "",
        "用冻结 1,400 题的标签，在全部首条置信度切点上找总 token 节省最多的门槛。"
        "准确率相对同池固定 3 条＋PRM 最低步分最多下降 0.5 个百分点，校准集最多净少答对 7 题。",
        "同分候选成组选入，阈值精确值见 sources.json。带有效答案的首条达标就早停，否则用原三条 PRM 结果。"
        "另用 10,632 题验证锁定门槛，最多净少答对 53 题。", "",
        "## 10,632 题保留集", "",
        "| 模型组合 | 门槛 | 早停题数 | 固定三条正确率 | 校准版正确率 | 正确率变化（百分点） | 总 token 节省 | 达标 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for pair, label in PAIRS.items():
        baseline, _, calibrated, _ = [r for r in summary if r["pair"] == pair and r["split"] == "held-out"]
        lines.append(f"| {label} | {threshold(old_gates[pair])} → {threshold(selected[pair]['threshold'])} | "
                     f"{calibrated['early_stops']:,} | {baseline['accuracy']:.2%} | {calibrated['accuracy']:.2%} | "
                     f"{calibrated['accuracy_delta_pp']:+.2f} | {calibrated['saved_token_fraction']:.2%} | "
                     f"{'是' if calibrated['within_loss_limit'] else '否'} |")
    lines += [
        "", "## 两批题共同选出的候选门槛", "",
        "这一轮分别约束两批题的正确率降幅都在 0.5 个百分点以内，并选择合计最省 token 的门槛。"
        "由于 10,632 题也参与了选阈值，下表是数据内结果，后续需要用其他题验证。", "",
        "| 模型组合 | 门槛 | 早停题数（10,632 题） | 正确率变化（百分点） | 总 token 节省 |",
        "|---|---:|---:|---:|---:|",
    ]
    for pair, label in PAIRS.items():
        stat = next(r for r in summary if r["pair"] == pair and r["split"] == "held-out" and r["method"] == EXPLORATORY)
        lines.append(f"| {label} | {threshold(exploratory[pair]['threshold'])} | {stat['early_stops']:,} | "
                     f"{stat['accuracy_delta_pp']:+.2f} | {stat['saved_token_fraction']:.2%} |")
    lines += [
        "", "汇总 CSV 保留固定三条、原门槛、仅校准集门槛和两批题共同选出的门槛在两个题集上的统计。",
        "成本按原始生成 token 与 PRM 输入 token 计算。逐题文件保留四个策略的预测与开销。", "",
        "[汇总 CSV](comparison.csv) · [阈值与输入](sources.json) · [校验和](SHA256SUMS)", "",
        " · ".join(f"[{label} 逐题结果]({pair}.jsonl.gz)" for pair, label in PAIRS.items()), "",
        "## 复现", "",
        "从仓库根目录执行。脚本根据固定提交与 SHA-256 校验和读取输入，缺失的档案会自动下载。", "",
        "~~~sh",
        "python -B experiments/general-ttc/mmlu-full-e2/calibrate_reasc_one_to_three.py \\",
        "  --replay experiments/general-ttc/results/mmlu-pro-full-e2-reasc-one-to-three \\",
        "  --original replay-inputs/mmlu-pro-full-e2-stop5-min --history replay-inputs \\",
        "  --output replay-output",
        "~~~", "",
    ]
    path.write_bytes("\n".join(lines).encode())


def run(args):
    replay_index = index(checked(args.replay / "SHA256SUMS", REPLAY_INDEX,
                                 (REPLAY_COMMIT, f"{REPLAY_PREFIX}/SHA256SUMS")))
    original_index = index(checked(args.original / "SHA256SUMS", BASELINE_INDEX,
                                    (ORIGINAL_COMMIT, f"{BASELINE_PREFIX}/SHA256SUMS")))
    old_gates = json.loads(checked(args.replay / "sources.json", replay_index["sources.json"],
                                  (REPLAY_COMMIT, f"{REPLAY_PREFIX}/sources.json")))["gates"]
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = {pair: load_pair(pair, args, replay_index, original_index) for pair in PAIRS}
    selected = {}
    coverage = None
    for pair, data in pairs.items():
        keys = [(row["question_id"], row["split"]) for row in data]
        if coverage is not None and coverage != keys:
            raise ValueError(f"Split membership differs: {pair}")
        coverage = keys
        calibration = [row for row in data if row["split"] == "calibration"]
        if len(calibration) != SPLITS["reused-online"][1]:
            raise ValueError(f"Wrong calibration size: {pair}")
        selected[pair] = choose_gate(calibration, {"calibration": len(calibration)})
    metadata = {
        "replay_commit": REPLAY_COMMIT, "replay_manifest_sha256": REPLAY_INDEX,
        "original_commit": ORIGINAL_COMMIT, "original_manifest_sha256": BASELINE_INDEX,
        "splits_by_origin": SPLITS, "max_loss_percentage_points": 0.5,
        "calibration_choice": "maximum saved tokens subject to the net correct-count loss cap",
        "old_gates": old_gates, "selected_on_calibration": selected,
    }
    exploratory = {pair: choose_gate(data, dict(SPLITS.values())) for pair, data in pairs.items()}
    metadata["selected_on_both_splits_exploratory"] = exploratory
    (args.output / "sources.json").write_bytes((json.dumps(metadata, indent=2) + "\n").encode())
    summary = []
    for pair, data in pairs.items():
        gates = {NEW: selected[pair]["threshold"], EXPLORATORY: exploratory[pair]["threshold"]}
        per_split = list(evaluate(pair, data, gates))
        extra = [r for r in per_split if r["method"] == EXPLORATORY]
        fit = next(r for r in per_split if r["split"] == "calibration" and r["method"] == NEW)
        if any(fit[key] != selected[pair][key] for key in ("early_stops", "correct_delta", "saved_tokens")):
            raise ValueError(f"Calibration point failed reconstruction: {pair}")
        if (any(not row["within_loss_limit"] for row in extra)
                or any(sum(row[key] for row in extra) != exploratory[pair][key]
                       for key in ("early_stops", "correct_delta", "saved_tokens"))):
            raise ValueError(f"Exploratory point failed reconstruction: {pair}")
        summary.extend(per_split)
        write_rows(args.output / f"{pair}.jsonl.gz", data)
        print(f"{pair}: fitted gate {selected[pair]['threshold']}", flush=True)
    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    write_report(args.output / "README.md", old_gates, selected, exploratory, summary)
    names = ["README.md", "comparison.csv", "sources.json", *(f"{pair}.jsonl.gz" for pair in PAIRS)]
    (args.output / "SHA256SUMS").write_bytes("".join(
        f"{sha256((args.output / name).read_bytes()).hexdigest()}  {name}\n" for name in sorted(names)).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "original", "history", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
