"""Replay two-stage ReASC gates with larger minimum-step PRM fallback budgets."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import exp, isfinite
from pathlib import Path

from scipy.special import betainc

from replay_full_e2_ablation import COST, N, PAIRS, PR_62, PR_62_INDEX, PR_62_RESULTS, rows, totals, write_rows
from replay_reasc_one_to_three import FIXED_K, IDENTITY, REASC, SOURCES, source


GATES = "mmlu-pro-full-e2-reasc-calibrated-gate"
INPUTS = {
    **SOURCES,
    PR_62_RESULTS: (PR_62, PR_62_INDEX),
    GATES: ("e9ac2246c3ca78183439b13c4273b51b1be80296", "0f053c009c369bf94401d150c91a72e22e434b77e66779bb0ac3355a92e6d828"),
}
SIZES = range(3, 11)
PREFIXES = (3, 5)
FIXED = tuple(f"fixed{k}-min" for k in SIZES)
POLICIES = {f"reasc-1to{k}-min": k for k in SIZES}
POLICIES.update({f"reasc-{k}to10-min": 10 for k in PREFIXES})
WEIGHTED_POSTERIOR = 0.95
MIN_SUPPORT = 2


def weighted_check(answers, weights, *, compare_all=False):
    shares = Counter()
    support = Counter()
    for answer, weight in zip(answers, weights):
        if answer:
            shares[answer] += weight
            support[answer] += 1
    if not shares:
        return {"leader": None, "support": 0, "posterior": None, "early": False}
    leader, top = shares.most_common(1)[0]
    other_weights = [score for answer, score in shares.items() if answer != leader]
    opposition = sum(other_weights) if compare_all else max(other_weights, default=0)
    # At 0.5 the Beta survival probability equals the swapped-shape CDF.
    posterior = float(betainc(1 + opposition, 1 + top, 0.5))
    return {"leader": leader, "support": support[leader], "posterior": posterior,
            "early": support[leader] >= MIN_SUPPORT and posterior >= WEIGHTED_POSTERIOR}


def early_prefix_outcome(fixed, answers, leader, gold):
    return {
        **fixed, "prediction": leader, "correct": leader == gold, "selected": answers.index(leader),
        "route": "weighted-confidence", "prm_calls": 0, "prm_input_tokens": 0,
    }


def replay_question(calibrated, prefixes, full, confidence, gate, stats, weight_scale):
    others = (prefixes, full, confidence)
    if any(other[key] != calibrated[key] for other in others for key in IDENTITY):
        raise ValueError(f"Question alignment differs: {calibrated['question_id']}")
    answers = confidence["candidate_answers"]
    values = confidence["confidences"]
    if (len(answers) != 10 or len(values) != 10 or not all(isfinite(value) for value in values)
            or answers[0] != calibrated["first_answer"] or values[0] != calibrated["first_confidence"]):
        raise ValueError(f"Confidence archive differs: {calibrated['question_id']}")
    first, gold = calibrated["first_outcome"], calibrated["gold"]
    full_fixed = full["outcomes"]["fixed10-min"]
    fixed = {method: prefixes["outcomes"][method] for method in FIXED[:-1]}
    fixed["fixed10-min"] = full_fixed
    first_early = gate is not None and bool(answers[0]) and values[0] >= gate
    outcomes = dict(fixed)
    for k, method in zip(SIZES, FIXED):
        original = fixed[method]
        selected = original["selected"]
        if (not 0 <= selected < k or original["prediction"] != answers[selected]
                or original["generator_calls"] != k or original["prm_calls"] != k
                or original["correct"] != (original["prediction"] == gold)):
            raise ValueError(f"Archived fixed-{k} outcome differs: {calibrated['question_id']}")
        outcomes[f"reasc-1to{k}-min"] = first if first_early else original
    anchor = calibrated["outcomes"]["reasc-1to3-both-splits-min"]
    if any(outcomes["reasc-1to3-min"][key] != anchor[key] for key in ("prediction", "correct", "selected", *COST)):
        raise ValueError(f"Calibrated 1-to-3 result differs: {calibrated['question_id']}")

    weights = [max(1.0, exp(weight_scale * (score - stats["mean"]) / stats["std"])) for score in values[:5]]
    checks = {}
    for k in PREFIXES:
        evidence = weighted_check(answers[:k], weights[:k])
        checks[str(k)] = evidence
        outcomes[f"reasc-{k}to10-min"] = (early_prefix_outcome(fixed[f"fixed{k}-min"], answers[:k], evidence["leader"], gold)
                                          if evidence["early"] else full_fixed)
    return {
        **{key: calibrated[key] for key in IDENTITY}, "first_confidence": values[0], "first_early": first_early,
        "first_five_answers": answers[:5], "first_five_confidences": values[:5],
        "weighted_checks": checks, "outcomes": outcomes,
    }


def verify_baseline(row, reference):
    if any(row[field] != int(reference[field]) for field in ("questions", "correct", *COST)):
        raise ValueError(f"Baseline totals differ: {row['pair']}/{row['method']}")


def write_report(path, report):
    indexed = {(r["pair"], r["method"]): r for r in report}

    def cells(method, display):
        return " | ".join(display(indexed[pair, method]) for pair in PAIRS)

    def numbers(row):
        return f"{row['accuracy']:.2%} / {row['total_tokens'] / 1_000_000:.2f}M / {row['prm_calls']:,}"

    def changes(row):
        return f"{row['accuracy_delta_pp']:+.2f} / {row['saved_token_fraction']:.2%} / {row['early_stops']:,}"

    labels = {f"reasc-1to{k}-min": f"1→{k}" for k in SIZES}
    labels.update({f"reasc-{k}to10-min": f"{k}→10" for k in PREFIXES})
    header = "| 方法 | " + " | ".join(PAIRS.values()) + " |"
    separator = "|---|" + "---:|" * len(PAIRS)
    lines = [
        "# MMLU-Pro ReASC 与 PRM 两阶段预算对照", "",
        "每个组合回放同一份 12,032 道题。1→K 沿用 PR #67 在两批题上共同选择的候选门槛，"
        "首条过门槛就答，否则补到固定 K 条。", "",
        "3→10 和 5→10 先取三条或五条。沿用 PR #64 的置信度权重公式，"
        "领先答案至少有两条支持，且与第二名比较的 Beta 后验达到 0.95 时早停。"
        "所有进入第二阶段的题按同池 PRM 最低步分选优。早停题计入已生成候选，PRM 调用为零。", "",
        "总 token 合计生成输入、生成输出和 PRM 输入。此表是回放成本，置信度采集开销和实际耗时需在线测量。", "",
        "## 正确率、总 token、PRM 调用数", "", header, separator,
    ]
    for method, label in labels.items():
        lines.append(f"| {label} | {cells(method, numbers)} |")
    lines += ["", "## 相对同上限固定 K＋最低步分", "",
              "每格依次为正确率变化（百分点）、token 节省和早停题数。", "", header, separator]
    for method, label in labels.items():
        lines.append(f"| {label} | {cells(method, changes)} |")
    lines += [
        "", "[汇总 CSV](comparison.csv) · [固定输入与参数](sources.json) · [校验和](SHA256SUMS)", "",
        " · ".join(f"[{label} 逐题结果]({pair}.jsonl.gz)" for pair, label in PAIRS.items()), "",
        "## 复现", "",
        "在仓库根目录执行，Python 环境需要 SciPy。脚本会下载并校验缺失的归档。", "",
        "~~~sh",
        "r=experiments/general-ttc/results",
        "python -B experiments/general-ttc/mmlu-full-e2/replay_reasc_expanded_budgets.py \\",
        '  --calibrated "$r/mmlu-pro-full-e2-reasc-calibrated-gate" \\',
        '  --fixed-k "$r/mmlu-pro-full-e2-fixed-k-sweep" --fixed-ten replay-inputs/fixed-ten \\',
        "  --confidence replay-inputs/reasc --output replay-output",
        "~~~", "",
    ]
    path.write_bytes("\n".join(lines).encode())


def run(args):
    read_gate = source(args.calibrated, GATES, INPUTS)
    read_fixed = source(args.fixed_k, FIXED_K, INPUTS)
    read_ten = source(args.fixed_ten, PR_62_RESULTS, INPUTS)
    read_confidence = source(args.confidence, REASC, INPUTS)
    gate_meta, fixed_meta, conf_meta = (
        json.loads(read("sources.json")) for read in (read_gate, read_fixed, read_confidence))
    if (fixed_meta["fixed_k_sweep"]["reference_commit"] != PR_62 or conf_meta["ablation"]["commit"] != PR_62
            or conf_meta["ablation"]["manifest_sha256"] != PR_62_INDEX
            or any(meta["questions"] != N for meta in (fixed_meta, conf_meta))):
        raise ValueError("Different candidate pool provenance")
    gates = {pair: gate_meta["selected_on_both_splits_exploratory"][pair]["threshold"] for pair in PAIRS}
    stats = {pair: conf_meta["reasc_calibration"][pair]["calibration"] for pair in PAIRS}
    weight_scale = conf_meta["confidence_weight"]
    references = {}
    for read in (read_fixed, read_ten):
        references.update({(r["pair"], r["method"]): r
                           for r in csv.DictReader(read("comparison.csv").decode().splitlines())
                           if r["method"] in FIXED})
    args.output.mkdir(parents=True, exist_ok=True)
    report, coverage = [], None
    for pair in PAIRS:
        filename = f"{pair}.jsonl.gz"
        archives = [rows(read(filename)) for read in (read_gate, read_fixed, read_ten, read_confidence)]
        ids = [r["question_id"] for r in archives[0]]
        if (any(len(archive) != N for archive in archives) or ids != sorted(set(ids))
                or (coverage is not None and coverage != ids)):
            raise ValueError(f"Question coverage differs: {pair}")
        coverage = ids
        if not isfinite(stats[pair]["std"]) or stats[pair]["std"] <= 0:
            raise ValueError(f"Invalid confidence calibration: {pair}")
        cases = [replay_question(*records, gates[pair], stats[pair], weight_scale) for records in zip(*archives)]
        summarized = {r["method"]: r for r in totals(pair, cases, (*FIXED, *POLICIES))}
        for method, row in summarized.items():
            fixed_k = POLICIES[method] if method in POLICIES else int(method[5:-4])
            reference_method = f"fixed{fixed_k}-min"
            baseline = summarized[reference_method]
            row.pop("extended_to_ten")
            row.update({
                "fallback_k": fixed_k,
                "accuracy_delta_pp": 100 * (row["correct"] - baseline["correct"]) / N,
                "saved_token_fraction": 1 - row["total_tokens"] / baseline["total_tokens"],
                "early_stops": sum(case["outcomes"][method]["generator_calls"] < fixed_k for case in cases),
            })
            if method in FIXED:
                verify_baseline(row, references[pair, method])
            report.append(row)
        for case in cases:
            case["outcomes"] = {method: case["outcomes"][method] for method in POLICIES}
        write_rows(args.output / filename, cases)
        print(f"{pair}: {N:,} questions, {len(POLICIES)} two-stage policies", flush=True)
    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, report[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
    metadata = {
        "dataset": "MMLU-Pro test", "questions": N, "input_archives": INPUTS,
        "single_response_gates": gates, "single_gate_selection": "PR #67 joint-cohort exploratory",
        "weighted_checkpoints": list(PREFIXES),
        "weighted_posterior_threshold": WEIGHTED_POSTERIOR,
        "weighted_minimum_support": MIN_SUPPORT, "confidence_weight_scale": weight_scale,
        "confidence_normalization": {pair: {k: v for k, v in stats[pair].items() if k in ("mean", "std")} for pair in PAIRS},
        "policies": POLICIES, "new_generation_calls": 0, "new_prm_calls": 0,
    }
    (args.output / "sources.json").write_bytes((json.dumps(metadata, indent=2) + "\n").encode())
    write_report(args.output / "README.md", report)
    names = ["README.md", "comparison.csv", "sources.json", *(f"{pair}.jsonl.gz" for pair in PAIRS)]
    (args.output / "SHA256SUMS").write_bytes("".join(
        f"{sha256((args.output / name).read_bytes()).hexdigest()}  {name}\n" for name in sorted(names)).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calibrated", "fixed-k", "fixed-ten", "confidence", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
