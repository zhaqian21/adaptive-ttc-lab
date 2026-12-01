"""Compare simple changes to the ReASC gate for five-to-ten PRM selection."""

import argparse
import csv
from hashlib import sha256
from itertools import groupby
import json
from math import exp
from pathlib import Path

from replay_full_e2_ablation import COST, N, PAIRS, PR_62_RESULTS, TOKENS, rows, totals, write_rows
from replay_reasc_expanded_budgets import INPUTS, MIN_SUPPORT, WEIGHTED_POSTERIOR, early_prefix_outcome, weighted_check
from replay_reasc_one_to_three import FIXED_K, IDENTITY, source


REPLAY = "mmlu-pro-full-e2-reasc-expanded-budgets"
REFERENCES = {
    **INPUTS,
    REPLAY: ("9f180cf54295674d8563ae1fe99f498efaf3d4d1", "5640ddff8e6f48c3f9404bcd29a599c94129642834f8ac926649f78e5981deb9"),
}
BASE = "reasc-5to10-min"
TEN = "fixed10-min"
VARIANTS = {"all-opposition": "计入所有反对票", "cap-three": "票权至多 3", "no-floor": "允许低置信轨迹少于一票"}
CAP = 3.0
CALIBRATION_ORIGIN = "reused-online"
EXPECTED_COUNTS = {"calibration": 1400, "remaining": N - 1400, "all": N}
METHODS = (TEN, BASE, *VARIANTS, *(f"{name}-matched" for name in VARIANTS))


def token_cost(row):
    return sum(row[field] for field in TOKENS)


def gate_checks(answers, confidence, stats, scale):
    weights = [exp(scale * (score - stats["mean"]) / stats["std"]) for score in confidence]
    floored = [max(1.0, weight) for weight in weights]
    return {
        BASE: weighted_check(answers, floored),
        "all-opposition": weighted_check(answers, floored, compare_all=True),
        "cap-three": weighted_check(answers, [min(CAP, weight) for weight in floored]),
        "no-floor": weighted_check(answers, weights),
    }


def decisions(row, prefix, full, stats, scale):
    if any(other[key] != row[key] for other in (prefix, full) for key in IDENTITY):
        raise ValueError(f"Question alignment differs: {row['question_id']}")
    answers, confidence = row["first_five_answers"], row["first_five_confidences"]
    five = prefix["outcomes"]["fixed5-min"]
    ten = full["outcomes"][TEN]
    if len(answers) != 5 or len(confidence) != 5 or five["generator_calls"] != 5 or ten["generator_calls"] != 10:
        raise ValueError(f"Candidate budget differs: {row['question_id']}")
    saved = token_cost(ten) - five["input_tokens"] - five["output_tokens"]
    checks = gate_checks(answers, confidence, stats, scale)
    original = row["outcomes"][BASE]
    original_check = checks[BASE]
    replayed = (early_prefix_outcome(five, answers, original_check["leader"], row["gold"])
                if original_check["early"] else ten)
    if (saved <= 0 or checks[BASE] != row["weighted_checks"]["5"]
            or any(replayed[key] != original[key] for key in ("prediction", "selected", "correct", *COST))):
        raise ValueError(f"Original weighted decision or cost differs: {row['question_id']}")
    return {
        **{key: row[key] for key in IDENTITY}, "answers": answers, "confidence": confidence,
        "checks": checks, "five": five, "saved_if_early": saved,
        "outcomes": {TEN: ten, BASE: original},
    }


def match_budget(calibration, variant, target):
    eligible = [r for r in calibration if r["checks"][variant]["support"] >= MIN_SUPPORT]
    eligible.sort(key=lambda r: r["checks"][variant]["posterior"], reverse=True)
    saved = 0
    best = {"threshold": None, "saved_tokens": 0}
    for posterior, tied in groupby(eligible, key=lambda r: r["checks"][variant]["posterior"]):
        saved += sum(row["saved_if_early"] for row in tied)
        if abs(saved - target) < abs(best["saved_tokens"] - target):
            best = {"threshold": posterior, "saved_tokens": saved}
    return best


def apply_gates(row, matched):
    def outcome(evidence, threshold):
        if threshold is None or evidence["support"] < MIN_SUPPORT or evidence["posterior"] < threshold:
            return row["outcomes"][TEN]
        return early_prefix_outcome(row["five"], row["answers"], evidence["leader"], row["gold"])

    for name in VARIANTS:
        evidence = row["checks"][name]
        row["outcomes"][name] = outcome(evidence, WEIGHTED_POSTERIOR)
        row["outcomes"][f"{name}-matched"] = outcome(evidence, matched[name]["threshold"])


def summarize(pair, subset, split):
    if len(subset) != EXPECTED_COUNTS[split]:
        raise ValueError(f"Unexpected split: {pair}/{split}")
    table = list(totals(pair, subset, METHODS))
    base = next(r for r in table if r["method"] == BASE)
    for stat in table:
        method = stat["method"]
        del stat["extended_to_ten"]
        yield {
            "split": split, **stat,
            "accuracy_delta_pp": 100 * (stat["correct"] - base["correct"]) / len(subset),
            "token_delta_fraction": stat["total_tokens"] / base["total_tokens"] - 1,
            "early_stops": sum(row["outcomes"][method]["generator_calls"] == 5 for row in subset),
            "pruned_correct": sum(row["outcomes"][method]["generator_calls"] == 5
                                  and row["outcomes"][TEN]["correct"] and not row["outcomes"][method]["correct"]
                                  for row in subset),
        }


def write_report(path, report):
    indexed = {(row["pair"], row["split"], row["method"]): row for row in report}
    header = "| 方法 | " + " | ".join(PAIRS.values()) + " |"
    separator = "|---|" + "---:|" * len(PAIRS)

    def line(method, label, split):
        cells = [
            f"{r['accuracy_delta_pp']:+.2f} / {r['token_delta_fraction']:+.2%} / {r['prm_calls']:,}"
            for pair in PAIRS for r in (indexed[pair, split, method],)
        ]
        return f"| {label} | " + " | ".join(cells) + " |"

    lines = [
        "# MMLU-Pro ReASC 5→10 早停调整", "",
        "同一批候选，首轮均为五条，未早停时使用十条候选的 PRM 最低步分选优。"
        "原门槛为加权 Beta 后验 0.95，领先答案至少有两条支持。", "",
        "- 计入所有反对票。把领先答案之外的票权相加，再计算加权后验。",
        "- 票权至多 3。把高置信轨迹权重截到 3，其余维持原规则。",
        "- 允许低置信轨迹少于一票。去掉指数权重的 1 票下限，保留原来的前两名比较。", "",
        "每格是相对原 5→10 的正确率变化（百分点）、总 token 变化和 PRM 调用数。"
        "token 包含生成输入、生成输出和 PRM 输入。", "",
        "## 同一门槛 0.95（全量 12,032 题）", "", header, separator,
        *(line(method, label, "all") for method, label in VARIANTS.items()),
        "", "## 校准到相近 token 开销（其余 10,632 题）", "",
        "用冻结的 1,400 题按 token 开销选最接近原版的门槛，选门槛时只读候选分数和成本。"
        "表里仍列出其余 10,632 题上的实际开销差。",
        "去掉票权下限的版本由全量错题排查启发。", "", header, separator,
        *(line(f"{method}-matched", label, "remaining") for method, label in VARIANTS.items()),
        "", "[汇总 CSV](comparison.csv) · [参数与阈值](sources.json) · [校验和](SHA256SUMS)", "",
        " · ".join(f"[{label} 逐题结果]({pair}.jsonl.gz)" for pair, label in PAIRS.items()), "",
        "## 复现", "",
        "在仓库根目录运行，Python 环境需要 SciPy。脚本会下载并校验缺失的输入档案。", "",
        "~~~sh",
        "r=experiments/general-ttc/results",
        "python -B experiments/general-ttc/mmlu-full-e2/replay_reasc_early_stop_tuning.py \\",
        '  --replay "$r/mmlu-pro-full-e2-reasc-expanded-budgets" \\',
        '  --fixed-k "$r/mmlu-pro-full-e2-fixed-k-sweep" --fixed-ten replay-inputs/fixed-ten \\',
        "  --output replay-output",
        "~~~", "",
    ]
    path.write_bytes("\n".join(lines).encode())


def run(args):
    read_replay = source(args.replay, REPLAY, REFERENCES)
    read_prefix = source(args.fixed_k, FIXED_K, REFERENCES)
    read_full = source(args.fixed_ten, PR_62_RESULTS, REFERENCES)
    config = json.loads(read_replay("sources.json"))
    if (config["questions"] != N or config["weighted_posterior_threshold"] != WEIGHTED_POSTERIOR
            or config["weighted_minimum_support"] != MIN_SUPPORT
            or any(tuple(config["input_archives"][key]) != REFERENCES[key] for key in (FIXED_K, PR_62_RESULTS))):
        raise ValueError("Unexpected source configuration")
    args.output.mkdir(parents=True, exist_ok=True)
    report, thresholds, coverage = [], {}, None
    for pair in PAIRS:
        filename = f"{pair}.jsonl.gz"
        archives = [rows(read(filename)) for read in (read_replay, read_prefix, read_full)]
        ids = [row["question_id"] for row in archives[0]]
        if (any(len(archive) != N for archive in archives) or ids != sorted(set(ids))
                or (coverage is not None and coverage != ids)):
            raise ValueError(f"Question coverage differs: {pair}")
        coverage = ids
        stats = config["confidence_normalization"][pair]
        scale = config["confidence_weight_scale"]
        cases = [decisions(*records, stats, scale) for records in zip(*archives)]
        calibration = [row for row in cases if row["origin"] == CALIBRATION_ORIGIN]
        remaining = [row for row in cases if row["origin"] != CALIBRATION_ORIGIN]
        target = sum(row["saved_if_early"] for row in calibration if row["checks"][BASE]["early"])
        matched = {name: match_budget(calibration, name, target) for name in VARIANTS}
        thresholds[pair] = {"target_calibration_savings": target, "matched": matched}
        for row in cases:
            apply_gates(row, matched)
        calibration_stats = list(summarize(pair, calibration, "calibration"))
        fixed_calibration = calibration_stats[0]["total_tokens"]
        for stat in calibration_stats:
            if stat["method"].endswith("-matched"):
                name = stat["method"].removesuffix("-matched")
                if fixed_calibration - stat["total_tokens"] != matched[name]["saved_tokens"]:
                    raise ValueError(f"Calibrated cost mismatch: {pair}/{name}")
        report.extend(calibration_stats)
        report.extend(summarize(pair, remaining, "remaining"))
        report.extend(summarize(pair, cases, "all"))
        for row in cases:
            del row["five"]
            del row["saved_if_early"]
        write_rows(args.output / filename, cases)
        print(f"{pair}: {N:,} questions, {len(VARIANTS)} gate changes and token-matched variants", flush=True)
    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, report[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
    metadata = {
        "dataset": "MMLU-Pro test", "input_archives": {key: REFERENCES[key] for key in (REPLAY, FIXED_K, PR_62_RESULTS)},
        "questions_per_split": EXPECTED_COUNTS, "calibration_origin": CALIBRATION_ORIGIN,
        "original_posterior_threshold": WEIGHTED_POSTERIOR, "minimum_support": MIN_SUPPORT, "weight_cap": CAP,
        "weight_scale": config["confidence_weight_scale"], "normalization": config["confidence_normalization"],
        "token_match": thresholds, "new_generation_calls": 0, "new_prm_calls": 0,
    }
    (args.output / "sources.json").write_bytes((json.dumps(metadata, indent=2) + "\n").encode())
    write_report(args.output / "README.md", report)
    names = ["README.md", "comparison.csv", "sources.json", *(f"{pair}.jsonl.gz" for pair in PAIRS)]
    (args.output / "SHA256SUMS").write_bytes("".join(
        f"{sha256((args.output / name).read_bytes()).hexdigest()}  {name}\n" for name in sorted(names)).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "fixed-k", "fixed-ten", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
