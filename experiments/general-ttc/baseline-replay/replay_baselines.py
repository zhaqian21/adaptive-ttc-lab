"""Replay literature baselines on the frozen PR #49 and #55 candidate pools."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from math import comb
from pathlib import Path
from statistics import fmean
import sys


FRAMEWORK = Path(__file__).resolve().parents[1]
RESULTS = FRAMEWORK / "results"
sys.path[:0] = [str(FRAMEWORK / directory) for directory in
                ("e2-transfer", "gpqa-replay", ".")]

from archive_transfer import csv_rows, expected_questions, read_csv
from audit_transfer import audit, load
from compare_extension import verified_index
from compare_repair import read_jsonl, write_json, write_jsonl
from replay import GATES, PAIR_LABELS, candidate_outcome, replay_question
from replay_policies import current_candidates, frozen_inputs
from replay_same_pool import PAIRS as MMLU_PAIRS


CAP = 10
WINDOW = 5
AC_THRESHOLD = 0.95
BOM_VOTES = 2
METHODS = {
    "vote5": "固定 K=5 多数票",
    "vote10": "固定 K=10 多数票",
    "fixed-mean": "原 E2 · 固定 K=10＋平均步分",
    "fixed-min": "固定 K=10＋最低步分",
    "esc": "ESC（2024 · ICLR）",
    "ac": "AC（2023 · EMNLP）",
    "bom": "BoM（2026 · ICLR，单答案适配）",
    "stop5-min": "五条一致早停＋最低步分（我们的方法）",
}
DATASETS = {"mmlu-pro": "MMLU-Pro（1,400 题）", "gpqa-diamond": "GPQA Diamond（198 题）"}
SOURCES = {
    "mmlu-pro": (49, "49a8485afe5050e8468e4266864e1e0b23e0d457", "mmlu-pro-e2-same-pool",
                 "3d55a0675cac66827539934b7871c83e2ae6839f8ef2ea36b37f71119ace2ccd"),
    "gpqa-diamond": (55, "a6edb84ba1aeca92fabdab2d094db792b2f5c56b", "gpqa-diamond-e2-policy-replay",
                     "cd61b97cc16c4ef1a2d4b4e26e038d2bbe0b7acc20afb35a88340590395d2f18"),
}
GEN_COST = ("generation_input_tokens", "generation_output_tokens")
PRM_COST = ("prm_calls", "prm_input_tokens")
PRM_ARMS = ("fixed-mean", "fixed-min", "stop5-min")
MMLU_ARM = {"fixed-mean": "k10-mean", "fixed-min": "k10-min", "stop5-min": "stop5-min"}
MMLU_FIELDS = {"selected_cot_id": "selected_candidate_index", "generation_calls": "generator_calls",
               "generation_input_tokens": "input_tokens", "generation_output_tokens": "output_tokens"}


def majority_index(answers):
    """Resolve vote ties with the earliest valid tied answer."""
    votes = Counter(answer for answer in answers if answer)
    winner = max(votes, key=votes.get, default=None)
    return answers.index(winner) if winner else None


def esc(answers):
    for start in range(0, CAP, WINDOW):
        window = answers[start:start + WINDOW]
        if window[0] and window == [window[0]] * WINDOW:
            return start, start + WINDOW, "unanimous-window"
    return majority_index(answers), CAP, "vote-at-cap"


def beta_leader_probability(leading, second):
    """P(p1 > p2) for Beta(leading + 1, second + 1), via the binomial CDF."""
    trials = leading + second + 1
    return sum(comb(trials, n) for n in range(leading + 1)) / (2 ** trials)


def adaptive_consistency(answers):
    votes = Counter()
    for count, answer in enumerate(answers, start=1):
        if not answer:
            continue
        votes[answer] += 1
        leaders = votes.most_common(2)
        winner, leading = leaders[0]
        second = leaders[1][1] if len(leaders) == 2 else 0
        if beta_leader_probability(leading, second) >= AC_THRESHOLD:
            return answers.index(winner), count, "beta-threshold"
    return majority_index(answers), CAP, "vote-at-cap"


def best_of_majority(candidates, fallback):
    """Use the mean reward of each answer group, starting from trajectory minima."""
    groups = defaultdict(list)
    for index, candidate in enumerate(candidates):
        scores = candidate["step_scores"]
        if candidate["answer"]:
            groups[candidate["answer"]].append((min(scores) if scores else -1.0, index))
    eligible = [members for members in groups.values() if len(members) >= BOM_VOTES]
    if not eligible:
        return fallback, "empty-shortlist"
    winning_group = max(eligible, key=lambda group: (fmean(score for score, _ in group), -group[0][1]))
    _, selected = max(winning_group, key=lambda member: (member[0], -member[1]))
    return selected, "frequency-filter"


def evaluate(row, candidates, pair):
    if [candidate["cot_id"] for candidate in candidates] != list(range(CAP)):
        raise ValueError(f"Unexpected candidate order for {pair} {row['task_id']}")
    archived_rules = replay_question(row, candidates, GATES[pair])["outcomes"]
    outcomes = {method: archived_rules[method] for method in PRM_ARMS}
    answers = [candidate["answer"] for candidate in candidates]
    for size in (5, CAP):
        outcomes[f"vote{size}"] = candidate_outcome(row, candidates, majority_index(answers[:size]), size, "vote")
    for method, decision in (("esc", esc), ("ac", adaptive_consistency)):
        outcomes[method] = candidate_outcome(row, candidates, *decision(answers))
    selected, reason = best_of_majority(candidates, outcomes["fixed-min"]["selected_cot_id"])
    bom = candidate_outcome(row, candidates, selected, CAP, "prm")
    outcomes["bom"] = {**bom, "decision": reason}
    return {
        "task_id": row["task_id"], "category": row["category"], "gold": row["gold"],
        "candidates": [{key: c[key] for key in ("cot_id", "answer", "step_scores", *GEN_COST, *PRM_COST)}
                       for c in candidates],
        "outcomes": {method: outcomes[method] for method in METHODS},
    }


def checked_mmlu(path, expected):
    data = path.read_bytes()
    if path.suffix != ".gz":
        data = data.replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"MMLU-Pro source checksum mismatch: {path}")
    return data


def mmlu_candidates(row):
    scoring = {event["iteration"]: event for event in row["events"] if event["kind"] == "prm"}
    generation = [event["usage"] for event in row["events"] if event["kind"] == "generation"]
    return [{
        "cot_id": index, "answer": candidate["answer"], "step_scores": candidate["step_scores"],
        "generation_input_tokens": gen["prompt_tokens"], "generation_output_tokens": gen["completion_tokens"],
        "prm_calls": int(index in scoring), "prm_input_tokens": scoring.get(index, {}).get("input_tokens", 0),
    } for index, (candidate, gen) in enumerate(zip(row["candidates"], generation))]


def mmlu_baseline_inputs(reference):
    sources = load(reference / "sources.json")
    frozen = sources["frozen_questions"]
    frozen_path = RESULTS / "mmlu-pro-1400" / frozen["url"].rsplit("/", 1)[1]
    expected = expected_questions(gzip.decompress(checked_mmlu(frozen_path, frozen["sha256"])))
    for pair, archive, folder in MMLU_PAIRS:
        inputs = RESULTS / archive
        checksums = sources["archives"][archive]["files"]
        files = [path for path in sorted(checksums) if path.startswith(folder + "/")]
        paths = [inputs / path for path in files if path.endswith(".jsonl.gz")]
        for path in files:
            checked_mmlu(inputs / path, checksums[path])
        raw = [row for path in paths for row in read_jsonl(path)]
        run = inputs / folder
        audit(run, "k10-mean", raw, expected, load(run / "config.json"))
        previous = read_jsonl(reference / f"{pair}.jsonl.gz")
        if [row["task_id"] for row in raw] != [row["task_id"] for row in previous]:
            raise ValueError(f"PR #49 question order differs for {pair}")
        yield pair, raw, previous


def replay_mmlu(reference):
    for pair, raw, previous in mmlu_baseline_inputs(reference):
        rows = []
        for source, archived in zip(raw, previous):
            result = evaluate(source, mmlu_candidates(source), pair)
            if [c["answer"] for c in result["candidates"]] != archived["candidate_answers"]:
                raise ValueError(f"PR #49 candidates differ for {pair} {source['task_id']}")
            for method, prior in MMLU_ARM.items():
                actual = result["outcomes"][method]
                expected_arm = archived["outcomes"][prior]
                for field in ("prediction", "correct", "selected_cot_id", "generation_calls", *GEN_COST, *PRM_COST):
                    if actual[field] != expected_arm[MMLU_FIELDS.get(field, field)]:
                        raise ValueError(f"PR #49 {field} differs for {pair} {source['task_id']} {method}")
            rows.append(result)
        yield pair, rows


def replay_gpqa(reference):
    baseline = RESULTS / "gpqa-diamond-e2-replay"
    repair = RESULTS / "gpqa-diamond-truncation-repair"
    extension = RESULTS / "gpqa-diamond-truncation-extension"
    originals, replacements, scores = frozen_inputs(baseline, repair, extension)
    for pair in PAIR_LABELS:
        model, scorer = pair.split("-")
        sources = [row for row in originals if row["model"] == model]
        scored = read_jsonl(baseline / f"{pair}.jsonl.gz")
        previous = read_jsonl(reference / f"{pair}.jsonl.gz")
        if not len(sources) == len(scored) == len(previous) == 198:
            raise ValueError(f"Wrong GPQA question count for {pair}")
        rows = []
        for source, original, archived in zip(sources, scored, previous):
            for field in ("task_id", "gold", "category"):
                if not source[field] == original[field] == archived[field]:
                    raise ValueError(f"GPQA {field} mismatch for {pair} {source['task_id']}")
            result = evaluate(source, current_candidates(source, original, replacements, scores[scorer]), pair)
            if [c["answer"] for c in result["candidates"]] != archived["candidate_answers"]:
                raise ValueError(f"PR #55 candidates differ for {pair} {source['task_id']}")
            for method in PRM_ARMS:
                if result["outcomes"][method] != archived["outcomes"][method]:
                    raise ValueError(f"PR #55 result differs for {pair} {source['task_id']} {method}")
            rows.append(result)
        yield pair, rows


def summarize(dataset, pair, rows, methods=METHODS):
    for method, label in methods.items():
        outcomes = [row["outcomes"][method] for row in rows]
        fields = ("correct", "generation_calls", *GEN_COST, *PRM_COST)
        totals = {key: sum(outcome[key] for outcome in outcomes) for key in fields}
        yield {
            "dataset": dataset, "combination": pair, "method": method, "label": label,
            "questions": len(rows), "accuracy": totals["correct"] / len(rows), **totals,
            "total_tokens": sum(totals[field] for field in (*GEN_COST, "prm_input_tokens")),
            "stopped_before_cap": sum(outcome["generation_calls"] < CAP for outcome in outcomes)
            if method not in ("vote5", "vote10") else 0,
            "empty_shortlist": sum(outcome.get("decision") == "empty-shortlist" for outcome in outcomes),
        }


def verify_totals(comparisons, references):
    for row in comparisons:
        dataset, pair, method = (row[key] for key in ("dataset", "combination", "method"))
        if method in PRM_ARMS:
            arm = MMLU_ARM[method] if dataset == "mmlu-pro" else method
            prior = references[dataset][pair, arm]
            for field in ("correct", "total_tokens", "prm_calls"):
                if row[field] != int(prior[field]):
                    raise ValueError(f"Archived {field} differs for {dataset} {pair} {method}")


def write_table(path, comparisons, methods=METHODS):
    lookup = {(row["dataset"], row["combination"], row["method"]): row for row in comparisons}
    header = "| 数据集 | 方法 | " + " | ".join(PAIR_LABELS.values()) + " |"
    lines = ["# 两个数据集上的同池基线对照", "", "每格依次为正确率（答对题数） / 总 token / PRM 调用数。", "",
             header, "|---|---|---:|---:|---:|---:|"]
    for dataset, name in DATASETS.items():
        for method, label in methods.items():
            cells = [name, label]
            for pair in PAIR_LABELS:
                row = lookup[dataset, pair, method]
                cells.append(f"{row['accuracy']:.2%}（{row['correct']}） / {row['total_tokens']:,} / {row['prm_calls']:,}")
            lines.append("| " + " | ".join(cells) + " |")
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def run(output):
    comparisons = []
    references = {}
    if any(output.resolve() == (RESULTS / source[2]).resolve() for source in SOURCES.values()):
        raise ValueError("Choose an output directory outside the input archives")
    output.mkdir(parents=True, exist_ok=True)
    files = []
    for dataset, replay in (("mmlu-pro", replay_mmlu), ("gpqa-diamond", replay_gpqa)):
        _, _, directory, expected_hash = SOURCES[dataset]
        reference = RESULTS / directory
        if verified_index(reference) != expected_hash:
            raise ValueError(f"Unexpected archived checksum manifest for {dataset}")
        references[dataset] = {(row["combination"], row["arm"]): row
                               for row in read_csv(reference / "comparison.csv")}
        order = None
        for pair, rows in replay(reference):
            ids = [row["task_id"] for row in rows]
            if len(set(ids)) != len(ids) or (order is not None and ids != order):
                raise ValueError(f"Question IDs differ across combinations for {dataset} {pair}")
            order = ids
            target = output / f"{dataset}-{pair}.jsonl.gz"
            write_jsonl(target, rows)
            files.append(target)
            comparisons.extend(summarize(dataset, pair, rows))
    if len(comparisons) != len(DATASETS) * len(PAIR_LABELS) * len(METHODS):
        raise ValueError("Missing a dataset, model combination, or method")
    verify_totals(comparisons, references)
    csv_path, table_path, config_path = (output / name for name in ("comparison.csv", "comparison.md", "replay.json"))
    csv_rows(csv_path, comparisons)
    write_table(table_path, comparisons)
    write_json(config_path, {
        "sources": {dataset: {"pull_request": pr, "commit": commit, "archive": directory,
                             "sha256sums_sha256": digest}
                    for dataset, (pr, commit, directory, digest) in SOURCES.items()},
        "candidate_cap": CAP,
        "esc_window_size": WINDOW,
        "ac_posterior_threshold": AC_THRESHOLD,
        "bom_min_votes": BOM_VOTES,
        "bom_output_size": 1,
        "bom_group_reward": "mean of trajectory minima",
        "bom_empty_shortlist": "fixed-min",
        "bom_charge_all_candidates": True,
        "actual_generation_requests": 0,
        "actual_prm_requests": 0,
    })
    files += [csv_path, table_path, config_path]
    sums = "".join(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in sorted(files))
    (output / "SHA256SUMS").write_bytes(sums.encode("utf-8"))
    print(f"Wrote {len(comparisons)} conditions, {sum(row['questions'] for row in comparisons)} decisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    run(parser.parse_args().output_dir)
