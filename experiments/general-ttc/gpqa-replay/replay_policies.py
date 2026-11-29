"""Replay budget and answer selection rules on the frozen GPQA PR #54 pool."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
from math import fsum
from pathlib import Path
from statistics import fmean

from compare_extension import csv_index, load_extensions, verified_index
from compare_repair import (FIELDS, GEN_FIELDS, load_replacement_scores, load_replacements,
                            read_jsonl, verify_baseline, write_json, write_jsonl)
from extend_repair import extension_targets
from replay import ARMS, GATES, PAIR_LABELS, candidate_outcome, rank, replay_question


SOURCE_COMMIT = "04b5cd935f8f5c62f801741073eafa54bb1b4b07"
PREVIOUS_INDEX = "8c55c6150f1ba3766691c21134d831c814f510274f80f127329fd36ed918cb70"
SOURCE_INDEX = "cc695c1d847347df56efdc415da7d55a4e6fbff811cda50ef0e40d532015cdd5"
FIXED_K = (3, 4, 5)
STOP_AFTER = (2, 3, 4, 6, 7, 8, 9)
SCORING = {"mean": "平均步分", "min": "最低步分"}
AGGREGATION = {"fixed-sum-mean": "固定 10 条＋答案级 PRM 聚合",
               "stop5-sum-mean": "五条一致早停＋答案级 PRM 聚合"}
METHODS = {
    **ARMS,
    **{f"fixed{k}-{score}": f"固定 {k} 条＋{label}"
       for k in FIXED_K for score, label in SCORING.items()},
    **{f"stop{n}-{score}": f"前 {n} 条一致早停＋{label}"
       for n in STOP_AFTER for score, label in SCORING.items()},
    "dynamic3-5-mean": "动态 K=3/5＋平均步分",
    **AGGREGATION,
}
THRESHOLDS = tuple(product(range(11), repeat=2))
ROUTE_METHODS = {"E": "stop5-vote", "V": "stop5-vote", "P": "stop5-min"}
COST_FIELDS = tuple(field for field in FIELDS if field not in ("accuracy", "total_tokens"))
TOKEN_FIELDS = ("generation_input_tokens", "generation_output_tokens", "prm_input_tokens")
RESULTS = Path(__file__).resolve().parents[1] / "results"


def gate_id(lead, gap):
    return f"gate-{lead}-{gap}"


def frozen_inputs(baseline, previous, source):
    verify_baseline(baseline)
    if verified_index(previous) != PREVIOUS_INDEX or verified_index(source) != SOURCE_INDEX:
        raise ValueError("Use the frozen PR #53 and #54 archives")
    originals, repaired, selection, _ = load_replacements(baseline, previous)
    settings = json.loads((previous / "repair-summary.json").read_bytes())
    repaired_scores, _, _ = load_replacement_scores(baseline, previous, settings, repaired, selection)
    _, targets = extension_targets(baseline, previous)
    extended, selection, _ = load_extensions(source, targets)
    settings = json.loads((source / "extension-summary.json").read_bytes())
    if settings["previous_sha256sums"] != PREVIOUS_INDEX:
        raise ValueError("The PR #54 archive does not use this PR #53 archive")
    extended_scores, _, _ = load_replacement_scores(baseline, source, settings, extended, selection)
    scores = {prm: {**rows, **extended_scores[prm]} for prm, rows in repaired_scores.items()}
    return originals, {**repaired, **extended}, scores


def current_candidates(original, archived, replacements, scores):
    combined = []
    for candidate, scored in zip(original["candidates"], archived["candidates"]):
        if any(candidate[field] != scored[field] for field in GEN_FIELDS):
            raise ValueError(f"Different original candidate at {original['task_id']}")
        key = original["model"], original["task_id"], candidate["cot_id"]
        if key in replacements:
            generation = {field: replacements[key][field] for field in GEN_FIELDS}
            combined.append({**generation, **scores[key]})
        else:
            combined.append(scored)
    if [candidate["cot_id"] for candidate in combined] != list(range(10)):
        raise ValueError(f"Different candidate order at {original['task_id']}")
    return combined


def agree(answers, n):
    return bool(answers[0]) and all(answer == answers[0] for answer in answers[:n])


def aggregated(candidates, fallback):
    """Sum candidate mean step scores within each answer, as in PR #8."""
    rewards = [fmean(c["step_scores"]) if c["step_scores"] else 0.0 for c in candidates]
    members = {}
    for i, c in enumerate(candidates):
        if c["answer"]:
            members.setdefault(c["answer"], []).append(i)
    groups = []
    for indices in members.values():
        best = max(indices, key=rewards.__getitem__)
        groups.append((fsum(rewards[i] for i in indices), rewards[best], -best))
    if not groups or not any(total for total, _, _ in groups):
        return fallback
    return -max(groups)[2]


def evaluate(row, candidates, pair):
    base = replay_question(row, candidates, GATES[pair])
    outcomes = dict(base["outcomes"])
    answers = [c["answer"] for c in candidates]

    def choose(index, count, route):
        return candidate_outcome(row, candidates, index, count, route)

    for k in FIXED_K:
        for score in SCORING:
            outcomes[f"fixed{k}-{score}"] = choose(rank(candidates[:k], score), k, "prm")
    for n in STOP_AFTER:
        for score in SCORING:
            outcomes[f"stop{n}-{score}"] = (choose(0, n, "agreement") if agree(answers, n)
                                          else outcomes[f"fixed-{score}"])
    outcomes["dynamic3-5-mean"] = (choose(0, 3, "agreement") if agree(answers, 3)
                                   else outcomes["fixed5-mean"])
    fallback = outcomes["fixed-mean"]["selected_cot_id"]
    outcomes["fixed-sum-mean"] = choose(aggregated(candidates, fallback), 10, "prm")
    outcomes["stop5-sum-mean"] = (choose(0, 5, "agreement") if base["early_stopped"]
                                  else outcomes["fixed-sum-mean"])

    leading, margin = base["leading_votes"], base["vote_margin"]
    routes = "".join("E" if base["early_stopped"] else "V" if leading >= lead and margin >= gap
                     else "P" for lead, gap in THRESHOLDS)
    if (outcomes[ROUTE_METHODS[routes[0]]] != outcomes["stop5-vote"]
            or outcomes[ROUTE_METHODS[routes[-1]]] != outcomes["stop5-min"]
            or outcomes[ROUTE_METHODS[routes[THRESHOLDS.index(GATES[pair])]]] != outcomes["stop5-gate-min"]):
        raise ValueError(f"Vote gate endpoints disagree for {pair} {row['task_id']}")
    return {"task_id": row["task_id"], "category": row["category"], "gold": row["gold"],
            "candidate_answers": answers, "leading_votes": leading, "vote_margin": margin,
            "outcomes": outcomes, "vote_gate_routes": routes}


def count_results(rows, pair, reference):
    gates = {gate_id(*t): t for t in THRESHOLDS}
    totals = {name: Counter() for name in (*METHODS, *gates)}
    for row in rows:
        outcomes = row["outcomes"]
        choices = list(outcomes.items())
        choices.extend((name, outcomes[ROUTE_METHODS[route]])
                       for name, route in zip(gates, row["vote_gate_routes"]))
        for name, result in choices:
            counts = totals[name]
            counts.update({field: result[field] for field in COST_FIELDS})
            counts["early_stops"] += result["route"] == "agreement"
    gates["stop5-gate-min"] = GATES[pair]
    baseline = totals["fixed-mean"]
    baseline_token_count = sum(baseline[field] for field in TOKEN_FIELDS)

    all_rows = []
    for name, counts in totals.items():
        gate = gates.get(name, ("", ""))
        fields = {"combination": pair, "arm": name, "questions": len(rows),
                  "accuracy": counts["correct"] / len(rows), **counts,
                  "total_tokens": sum(counts[field] for field in TOKEN_FIELDS),
                  "minimum_leading_votes": gate[0], "minimum_vote_margin": gate[1]}
        if name in ARMS and any(fields[f] != float(reference[pair, name][f"at_16384_{f}"]) for f in FIELDS):
            raise ValueError(f"Replayed PR #54 aggregate disagrees for {pair} {name}")
        all_rows.append({
            **fields,
            "correct_delta_vs_fixed_10_mean": counts["correct"] - baseline["correct"],
            "tokens_delta_vs_fixed_10_mean": fields["total_tokens"] - baseline_token_count,
            "prm_calls_delta_vs_fixed_10_mean": counts["prm_calls"] - baseline["prm_calls"],
        })
    return all_rows


def pair_replay(pair, baseline, source, originals, replacements, scores, output):
    model, prm = pair.split("-")
    rows = [row for row in originals if row["model"] == model]
    original_scored = read_jsonl(baseline / f"{pair}.jsonl.gz")
    reference = read_jsonl(source / f"{pair}.jsonl.gz")
    if not len(rows) == len(original_scored) == len(reference) == 198:
        raise ValueError(f"Incorrect question count for {pair}")
    decisions = []
    for row, old, expected in zip(rows, original_scored, reference):
        for tag in ("task_id", "gold", "category"):
            if not row[tag] == old[tag] == expected[tag]:
                raise ValueError(f"Question mismatch for {pair}: {row['task_id']}")
        candidates = current_candidates(row, old, replacements, scores[prm])
        result = evaluate(row, candidates, pair)
        if {arm: result["outcomes"][arm] for arm in ARMS} != expected["at_16384"]:
            raise ValueError(f"Replayed PR #54 question disagrees for {pair}: {row['task_id']}")
        decisions.append(result)
    write_jsonl(output / f"{pair}.jsonl.gz", decisions)
    return decisions


def write_report(path, table):
    pairs = tuple(GATES)
    data = {(row["combination"], row["arm"]): row for row in table}

    def display(row):
        return f"{row['accuracy']:.2%} / {row['total_tokens'] / 10000:.2f} / {row['prm_calls']:,}"

    lines = [
        "# GPQA Diamond E2 候选预算与选优回放", "",
        f"使用 [PR #54 的固定提交](https://github.com/zhaqian21/adaptive-ttc-lab/tree/{SOURCE_COMMIT})"
        " 重建 198 题的最终候选池。每个生成模型每题 10 条，按原顺序取前缀。"
        "两套评分器各沿用已归档的逐步分数和 token 用量。回放重现了原 7 个规则的所有逐题输出。", "",
        "- 固定 K=3/4/5 分别用平均和最低步分。前 2–9 条一致需要全部解析成同一个选项，"
        "命中时跳过 PRM，否则补齐至 10 条。前五条沿用原规则并逐题核验。",
        "- 动态 K=3/5 沿用 [PR #39 的预算规则](https://github.com/zhaqian21/adaptive-ttc-lab/pull/39)。"
        "前三条一致时直接选答案，否则取前五条并用平均步分排名。选优沿用 GPQA 有效答案优先的规则。",
        "- 答案级聚合沿用 [PR #8](https://github.com/zhaqian21/adaptive-ttc-lab/pull/8)。"
        "按答案对各候选的平均步分求和。分数相同先比较最强候选，再取最先出现的最强候选。"
        "测试固定 10 条和五条一致早停两种预算。",
        "- 票差沿用 [PR #50 的扫描范围](https://github.com/zhaqian21/adaptive-ttc-lab/pull/50)。"
        "五条一致先早停。其余题补到 10 条，两道门槛均满足时投多数票，否则用最低步分。"
        "原来在 MMLU-Pro 冻结的门槛保留在原方法行中。", "",
        "每格依次为正确率 / 总 token（万）/ PRM 调用次数。总 token 含生成模型输入输出及 PRM 输入。"
        "调用数为按规则会评分的候选条数，回放没有实际生成或评分请求。"
        "[完整表](comparison.csv) 包含 604 行，涵盖全部 121 个门槛组合在四个模型对上的结果。", "",
        "| 方法 | " + " | ".join(PAIR_LABELS[pair] for pair in pairs) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, label in METHODS.items():
        lines.append("| " + " | ".join([label] + [display(data[pair, name]) for pair in pairs]) + " |")

    lines += [
        "", "## 票差门槛扫描", "",
        "在 GPQA 当前这 198 题上选出的门槛用于探索。最高正确率并列时优先选总 token 更少的点。"
        "持平点要求答对数至少达到本组合的五条早停＋最低步分，先找总 token 最少的门槛。", "",
        "| 组合 | 冻结门槛 | 扫描最高正确率 | 持平时最少 token |",
        "|---|---|---|---|",
    ]
    for pair in pairs:
        points = [data[pair, gate_id(*t)] for t in THRESHOLDS]
        best = min(points, key=lambda r: (-r["correct"], r["total_tokens"], r["prm_calls"]))
        target = data[pair, "stop5-min"]["correct"]
        cheap = min((r for r in points if r["correct"] >= target),
                    key=lambda r: (r["total_tokens"], -r["correct"], r["prm_calls"]))

        def point(row):
            return f"{row['minimum_leading_votes']}/{row['minimum_vote_margin']} · {display(row)}"

        lines.append(f"| {PAIR_LABELS[pair]} | {point(data[pair, 'stop5-gate-min'])} | "
                     f"{point(best)} | {point(cheap)} |")
    lines += [
        "", "## 复现", "",
        "在本 PR 的仓库根目录运行以下命令。四份逐题 JSONL 各有 198 题，保存 30 项策略的结果与"
        " 121 个门槛的路由。门槛顺序和路由含义保存在 [rules.json](rules.json)。"
        "逐题结果按 E/V/P 分别读取早停、多数票、最低步分的对应记录。", "",
        "```sh",
        "python -B experiments/general-ttc/gpqa-replay/replay_policies.py --output-dir work/gpqa-policy-replay",
        "```", "", "[SHA256SUMS](SHA256SUMS) 可复核全部归档。", "",
    ]
    path.write_bytes("\n".join(lines).encode())


def run(baseline, previous, source, output):
    if output.resolve() in (baseline.resolve(), previous.resolve(), source.resolve()):
        raise ValueError("Select a separate output directory")
    originals, replacements, scores = frozen_inputs(baseline, previous, source)
    reference = csv_index(source / "comparison.csv")
    output.mkdir(parents=True, exist_ok=True)
    table = []
    for pair in GATES:
        rows = pair_replay(pair, baseline, source, originals, replacements, scores, output)
        table.extend(count_results(rows, pair, reference))
    if len(table) != 604:
        raise ValueError("Missing an experiment condition")
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    write_json(output / "rules.json", {
        "source_commit": SOURCE_COMMIT, "source_sha256sums": SOURCE_INDEX,
        "methods": METHODS, "frozen_vote_gates": GATES,
        "threshold_grid": [{"arm": gate_id(*t), "minimum_leading_votes": t[0], "minimum_vote_margin": t[1]}
                           for t in THRESHOLDS],
        "vote_gate_routes": ROUTE_METHODS, "actual_new_generation_calls": 0, "actual_new_prm_calls": 0,
    })
    write_report(output / "README.md", table)
    names = ["README.md", "comparison.csv", "rules.json", *(f"{pair}.jsonl.gz" for pair in GATES)]
    index = "".join(f"{sha256((output / name).read_bytes()).hexdigest()}  {name}\n" for name in sorted(names))
    (output / "SHA256SUMS").write_bytes(index.encode())
    print("Reproduced 28 archived conditions, replayed 604 conditions and saved 792 paired question rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=RESULTS / "gpqa-diamond-e2-replay")
    parser.add_argument("--previous", type=Path, default=RESULTS / "gpqa-diamond-truncation-repair")
    parser.add_argument("--source", type=Path, default=RESULTS / "gpqa-diamond-truncation-extension")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.baseline, args.previous, args.source, args.output_dir)
