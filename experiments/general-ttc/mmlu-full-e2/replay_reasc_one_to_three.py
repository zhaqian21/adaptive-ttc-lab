"""Replay the ReASC single-response gate with a fixed three-candidate PRM fallback."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from replay_full_e2_ablation import COST, N, PAIRS, PINNED_RESULTS, checked, index, rows, totals, write_rows


REASC = "mmlu-pro-full-e2-reasc"
FIXED_K = "mmlu-pro-full-e2-fixed-k-sweep"
SOURCES = {
    REASC: ("2b83135d11a8f851c7111d562672e4851fb0e649", "1d76dfea76fb0a312955191087a1e3a6d98931e2420973bd16c78b141c66815c"),
    FIXED_K: ("727334bed5056f70f7ea605bdb0703b6b030fb13", "78af9041b990c62f26079914f77f8082aacc3c4afff0c1134e7037c634825a47"),
}
BASELINE = "fixed3-min"
POLICY = "reasc-1to3-min"
IDENTITY = ("question_id", "task_id", "category", "gold", "origin")


def source(directory, name, references=SOURCES):
    commit, digest = references[name]
    prefix = f"{PINNED_RESULTS}/{name}"
    manifest = index(checked(directory / "SHA256SUMS", digest, (commit, f"{prefix}/SHA256SUMS")))

    def read(filename):
        return checked(directory / filename, manifest[filename], (commit, f"{prefix}/{filename}"))

    return read


def replay_question(reasc, fixed, gate):
    qid = fixed["question_id"]
    if any(reasc[key] != fixed[key] for key in IDENTITY):
        raise ValueError(f"Question identity mismatch: {qid}")
    answers = reasc["candidate_answers"]
    confidences = reasc["confidences"]
    if len(answers) != 10 or len(confidences) != 10 or not isfinite(confidences[0]):
        raise ValueError(f"Incomplete confidence record: {qid}")
    baseline = fixed["outcomes"][BASELINE]
    vote = fixed["outcomes"]["fixed3-vote"]
    counts = Counter(answer for answer in answers[:3] if answer)
    selected_vote = answers.index(max(counts, key=counts.get)) if counts else None
    if (baseline["generator_calls"] != 3 or baseline["prm_calls"] != 3
            or not 0 <= baseline["selected"] < 3
            or baseline["prediction"] != answers[baseline["selected"]]
            or baseline["correct"] != (baseline["prediction"] == fixed["gold"])
            or vote["selected"] != selected_vote
            or vote["prediction"] != (answers[selected_vote] if selected_vote is not None else None)):
        raise ValueError(f"First three candidates disagree across archives: {qid}")

    confidence, answer = confidences[0], answers[0]
    early_stop = bool(answer) and confidence >= gate
    recorded = reasc["outcome"]
    if early_stop != (recorded["route"] == "single-confidence"):
        raise ValueError(f"First-answer gate differs from PR #64: {qid}")
    if early_stop:
        if (recorded["selected_cot_id"] != 0 or recorded["generation_calls"] != 1
                or recorded["prediction"] != answer or recorded["correct"] != (answer == fixed["gold"])
                or recorded["prm_calls"] or recorded["prm_input_tokens"]):
            raise ValueError(f"Invalid single-generation usage: {qid}")
        outcome = {
            "prediction": answer, "correct": recorded["correct"], "selected": 0, "route": "single-confidence",
            "generator_calls": 1, "input_tokens": recorded["generation_input_tokens"],
            "output_tokens": recorded["generation_output_tokens"], "prm_calls": 0, "prm_input_tokens": 0,
        }
    else:
        outcome = {**baseline, "route": "fixed3-min-fallback"}
    return {
        **{key: fixed[key] for key in IDENTITY}, "first_answer": answer, "first_confidence": confidence,
        "outcomes": {BASELINE: baseline, POLICY: outcome},
    }


def write_report(path, table, gates):
    def cell(row):
        return (f"{row['accuracy']:.2%}（{row['correct']:,}） / "
                f"{row['total_tokens']:,} / {row['prm_calls']:,}")

    lines = [
        "# MMLU-Pro ReASC 首条置信度＋PRM 复核", "",
        "四个组合各回放同一份 12,032 题。首条答案有效且置信度达到 PR #64 的单样本门槛时直接作答。",
        "其余题再取两条候选，沿用 PR #65 的固定三条＋最低步分选优。",
        "沿用 PR #64 按组合在全量首条置信度上无标签拟合的门槛。",
        "每格依次为正确率（题数）、总 token 和 PRM 调用数。总 token 包含生成输入、生成输出和 PRM 输入。"
        "该表统计回放用量，在线置信度采集开销与墙钟耗时需实测。", "",
        "| 组合 | 首条门槛 | 早停题数 | 固定三条＋最低步分 | 1→3 | 正确率变化（百分点） | token 节省 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pair, label in PAIRS.items():
        base, policy = [row for row in table if row["pair"] == pair]
        lines.append(f"| {label} | {gates[pair]:.4f} | {policy['early_stops']:,} | {cell(base)} | {cell(policy)} | "
                     f"{100 * (policy['accuracy'] - base['accuracy']):+.2f} | "
                     f"{1 - policy['total_tokens'] / base['total_tokens']:.2%} |")
    lines += [
        "", "[汇总 CSV](comparison.csv) · [输入快照和门槛](sources.json) · [校验和](SHA256SUMS)", "",
        " · ".join(f"[{label} 逐题结果]({pair}.jsonl.gz)" for pair, label in PAIRS.items()), "",
        "## 复现", "",
        "从仓库根目录执行下列命令。脚本会下载缺失的固定版本输入并校验。", "",
        "~~~sh",
        "python -B experiments/general-ttc/mmlu-full-e2/replay_reasc_one_to_three.py \\",
        "  --reasc replay-inputs/mmlu-pro-full-e2-reasc \\",
        "  --fixed-k experiments/general-ttc/results/mmlu-pro-full-e2-fixed-k-sweep \\",
        "  --output replay-output",
        "~~~", "",
    ]
    path.write_bytes("\n".join(lines).encode())


def run(args):
    read_reasc = source(args.reasc, REASC)
    read_fixed = source(args.fixed_k, FIXED_K)
    reasc, fixed = (json.loads(read("sources.json")) for read in (read_reasc, read_fixed))
    if (reasc["questions"] != N or fixed["questions"] != N or reasc["calibration_labels"] is not False
            or reasc["ablation"]["commit"] != fixed["fixed_k_sweep"]["reference_commit"]
            or reasc["ablation"]["manifest_sha256"] != fixed["fixed_k_sweep"]["reference_manifest_sha256"]
            or reasc["continuation"]["commit"] != fixed["continuation_commit"]
            or reasc["continuation"]["manifest_sha256"] != fixed["continuation_manifest_sha256"]):
        raise ValueError("Confidence and fixed-K artifacts use different candidate pools")
    gates = {pair: reasc["reasc_calibration"][pair]["calibration"]["gate"] for pair in PAIRS}
    if not all(isfinite(gate) for gate in gates.values()):
        raise ValueError("Nonfinite ReASC gate")
    reference = {row["pair"]: row for row in csv.DictReader(read_fixed("comparison.csv").decode().splitlines())
                 if row["method"] == BASELINE}
    args.output.mkdir(parents=True, exist_ok=True)
    table, coverage = [], None
    for pair in PAIRS:
        filename = f"{pair}.jsonl.gz"
        archived, baseline_rows = (rows(read(filename)) for read in (read_reasc, read_fixed))
        ids = [row["question_id"] for row in archived]
        if (len(ids) != N or ids != sorted(set(ids)) or len(baseline_rows) != N
                or (coverage is not None and coverage != ids)):
            raise ValueError(f"Question coverage mismatch: {pair}")
        coverage = ids
        results = [replay_question(a, b, gates[pair]) for a, b in zip(archived, baseline_rows)]
        early = sum(row["outcomes"][POLICY]["generator_calls"] == 1 for row in results)
        if early != reasc["reasc_calibration"][pair]["routes"].get("single-confidence", 0):
            raise ValueError(f"ReASC single-answer count differs: {pair}")
        flips = Counter((row["outcomes"][BASELINE]["correct"], row["outcomes"][POLICY]["correct"])
                        for row in results)
        base, policy = totals(pair, results, (BASELINE, POLICY))
        if any(base[key] != int(reference[pair][key]) for key in ("questions", "correct", *COST)):
            raise ValueError(f"Baseline totals differ from PR #65: {pair}")
        for row in (base, policy):
            del row["extended_to_ten"]
        base.update(early_stops=0, wrong_to_correct=0, correct_to_wrong=0)
        policy.update(early_stops=early, wrong_to_correct=flips[False, True], correct_to_wrong=flips[True, False])
        table.extend((base, policy))
        write_rows(args.output / filename, results)
        print(f"{pair}: {early:,}/{N:,} early exits, {policy['correct']:,}/{N:,} correct", flush=True)

    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    metadata = {
        "dataset": "MMLU-Pro test", "questions": N, "input_archives": SOURCES,
        "candidate_pool": reasc["ablation"], "continuation": reasc["continuation"],
        "gates": gates, "calibration_labels": False, "calibration_questions": N,
        "gate_rule": "first answer is valid and archived first-candidate confidence >= gate",
        "fallback": BASELINE, "new_generation_calls": 0, "new_prm_calls": 0,
    }
    (args.output / "sources.json").write_bytes((json.dumps(metadata, indent=2) + "\n").encode())
    write_report(args.output / "README.md", table, gates)
    names = ["README.md", "comparison.csv", "sources.json", *(f"{pair}.jsonl.gz" for pair in PAIRS)]
    (args.output / "SHA256SUMS").write_bytes("".join(
        f"{sha256((args.output / name).read_bytes()).hexdigest()}  {name}\n" for name in sorted(names)).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reasc", "fixed-k", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
