"""Replay AGIEval policies from checked-in configurations and archived candidates."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import zip_longest
from hashlib import sha256
from math import exp, fsum
from pathlib import Path
from statistics import fmean
import shutil

from collect import encode, load_job, read, read_rows, write, write_rows
from replay_full_e2_ablation import COST, TOKENS, evaluate
from replay_reasc_expanded_budgets import weighted_check


MAIN = "reasc-5to10-min"
HARD = "stop5-min"
MATCHED = "fixed-k-token-matched"
PAIRS = ("qwen-dprm", "qwen-versa", "llama-dprm", "llama-versa")


def pool(job, model, questions, k):
    expected = [(q["id"], i) for q in questions for i in range(k)]
    collected = []
    generation = job / "generation" / model
    if read(generation / "complete.json")["candidates"] != len(expected):
        raise ValueError(f"Incomplete generator: {model}")
    for chunk in sorted(generation.glob("[0-9]*/rows.jsonl.gz")):
        sources = [read_rows(chunk)]
        for prm in ("dprm", "versa"):
            root = job / "scores" / prm / model
            if read(root / "complete.json")["candidates"] != len(expected):
                raise ValueError(f"Incomplete scorer: {prm}/{model}")
            sources.append(read_rows(root / (chunk.parent.name + ".jsonl.gz")))
        for candidate, dprm, versa in zip_longest(*sources):
            identity = (candidate["id"], candidate["index"])
            for scoring in (dprm, versa):
                if (scoring["id"], scoring["index"]) != identity or scoring["steps_sha256"] != sha256(encode(candidate["steps"])).hexdigest():
                    raise ValueError(f"Candidate or step alignment differs: {identity}")
            collected.append({
                **{key: candidate[key] for key in ("id", "index", "seed", "answer", "confidence", "finish_reason",
                                                   "input_tokens", "output_tokens")},
                "scores": {"dprm": dprm, "versa": versa},
            })
    if [(row["id"], row["index"]) for row in collected] != expected:
        raise ValueError(f"Candidate order or coverage differs: {model}")
    return collected


def outcome(candidates, count, selected, gold, *, score=False, route):
    prefix = candidates[:count]
    answer = candidates[selected]["answer"] if selected is not None else None
    return {
        "prediction": answer, "correct": answer == gold, "selected": selected, "route": route,
        "generator_calls": count, "input_tokens": sum(c["input_tokens"] for c in prefix),
        "output_tokens": sum(c["output_tokens"] for c in prefix),
        "prm_calls": sum(c["prm_calls"] for c in prefix) if score else 0,
        "prm_input_tokens": sum(c["prm_input_tokens"] for c in prefix) if score else 0,
    }


def replay(q, candidates, pair, frozen, historical):
    gold = q["answer"]
    answers = [row["answer"] for row in candidates]
    raw = [row["confidence"] for row in candidates]
    rules = evaluate(gold, candidates, fixed_sizes=range(3, 10))
    rules["single"] = outcome(candidates, 1, 0, gold, route="direct")
    rules["fixed1-min"] = outcome(candidates, 1, 0, gold, score=True, route="min")
    selected = max(range(2), key=lambda i: (bool(answers[i]), min(candidates[i]["step_scores"], default=-1)))
    rules["fixed2-min"] = outcome(candidates, 2, selected, gold, score=True, route="min")
    stats = frozen["confidence_normalization"][pair]
    scale = frozen["confidence_weight_scale"]
    if frozen["weighted_posterior_threshold"] != 0.95 or frozen["weighted_minimum_support"] != 2:
        raise ValueError("Unexpected frozen two-stage gate")
    weights = [max(1.0, exp(scale * (value - stats["mean"]) / stats["std"])) for value in raw]
    for k in (3, 5):
        decision = weighted_check(answers[:k], weights[:k])
        rules[f"reasc-{k}to10-min"] = (outcome(candidates, k, answers.index(decision["leader"]), gold, route="weighted")
                                       if decision["early"] else rules["fixed10-min"])
    gate = frozen["single_response_gates"][pair]
    for k in range(3, 11):
        rules[f"reasc-1to{k}-min"] = rules["single"] if answers[0] and raw[0] >= gate else rules[f"fixed{k}-min"]
    direct_gate = historical["reasc_calibration"][pair]["calibration"]["gate"]
    if answers[0] and raw[0] >= direct_gate:
        rules["reasc"] = rules["single"]
    else:
        for k in range(1, 11):
            decision = weighted_check(answers[:k], weights[:k])
            if k == 10 or (decision["posterior"] is not None and decision["posterior"] >= historical["beta_threshold"]):
                selected = answers.index(decision["leader"]) if decision["leader"] is not None else None
                rules["reasc"] = outcome(candidates, k, selected, gold, route="reasc")
                break
    min_two = max(range(10), key=lambda i: (bool(answers[i]),
                  fmean(sorted(candidates[i]["step_scores"])[:2]) if candidates[i]["step_scores"] else -1))
    rules["stop5-lowest-two"] = (rules[HARD] if rules[HARD]["generator_calls"] == 5
                                 else outcome(candidates, 10, min_two, gold, score=True, route="lowest-two"))
    groups = defaultdict(list)
    means = [fmean(c["step_scores"]) if c["step_scores"] else 0.0 for c in candidates]
    for idx, answer in enumerate(answers):
        if answer:
            groups[answer].append(idx)
    group_ranks = [(fsum(means[i] for i in indices), max(means[i] for i in indices),
                    -max(indices, key=lambda i: means[i])) for indices in groups.values()]
    rules["stop5-answer-sum"] = (rules[HARD] if rules[HARD]["generator_calls"] == 5 else
        outcome(candidates, 10, -max(group_ranks)[2] if group_ranks and any(g[0] for g in group_ranks)
                else rules["fixed10-mean"]["selected"], gold, score=True, route="answer-sum"))
    return {"id": q["id"], "category": q["category"], "gold": gold, "outcomes": rules}


def match_cost(cases, *, target_method=MAIN, matched_method=MATCHED, seed="agieval-budget-v1"):
    def cost(row, method):
        return sum(row["outcomes"][method][field] for field in TOKENS)

    target = sum(cost(row, target_method) for row in cases)
    totals = {k: sum(cost(row, f"fixed{k}-min") for row in cases) for k in range(1, 11)}
    under = [k for k, tokens in totals.items() if tokens <= target]
    if not under:
        raise ValueError("Main policy budget is below fixed K=1")
    low = max(under)
    high = min(low + 1, 10)
    remaining = target - totals[low]
    for row in sorted(cases, key=lambda r: sha256(f"{seed}:{r['id']}".encode()).digest()):
        extra = cost(row, f"fixed{high}-min") - cost(row, f"fixed{low}-min")
        chosen = high if extra <= remaining else low
        if chosen == high:
            remaining -= extra
        row["outcomes"][matched_method] = row["outcomes"][f"fixed{chosen}-min"]
    return {"low": low, "high": high, "target_tokens": target, "unspent_tokens": remaining}


def summaries(pair, cases, *, extra_groups=()):
    groups = {"all": cases}
    for row in cases:
        groups.setdefault(row["category"], []).append(row)
        for key in extra_groups:
            groups.setdefault(row[key], []).append(row)
    for task, subset in groups.items():
        for method in cases[0]["outcomes"]:
            values = Counter()
            for row in subset:
                result = row["outcomes"][method]
                fixed = row["outcomes"]["fixed10-min"]
                values.update({key: int(result[key]) for key in ("correct", *COST)})
                values.update(recovered=int(result["correct"] and not fixed["correct"]),
                              lost=int(fixed["correct"] and not result["correct"]))
            yield {"pair": pair, "task": task, "method": method, "questions": len(subset), **values,
                   "accuracy": values["correct"] / len(subset),
                   "total_tokens": sum(values[key] for key in TOKENS)}


def sha_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(job, compact=None, output=None, *, replay_question=replay, cost_match=match_cost,
        summarizer=summaries, report_writer=None):
    config, questions = load_job(job)
    frozen, historical = (read(job / name) for name in ("reasc-frozen.json", "reasc-frozen-64.json"))
    report, matched = [], {}
    output = output or job / "results"
    if compact is not None and compact.resolve() == output.resolve():
        raise ValueError("Use a separate output directory for a compact-pool replay")
    if compact is not None:
        expected_hashes = {name: digest for digest, name in (
            line.split() for line in (compact / "SHA256SUMS").read_text().splitlines())}
        for name in ("qwen-replay-pool.jsonl.gz", "llama-replay-pool.jsonl.gz", "sources.json", "raw-archive.sha256"):
            if sha_file(compact / name) != expected_hashes[name]:
                raise ValueError(f"Compact archive checksum differs: {name}")
    output.mkdir(parents=True, exist_ok=True)
    for model in ("qwen", "llama"):
        filename = f"{model}-replay-pool.jsonl.gz"
        if compact is None:
            collected = pool(job, model, questions, config["k"])
        else:
            collected = list(read_rows(compact / filename))
            if [(row["id"], row["index"]) for row in collected] != [
                    (q["id"], i) for q in questions for i in range(config["k"])]:
                raise ValueError(f"Unexpected compact pool coverage: {model}")
        write_rows(output / filename, collected)
        for prm in ("dprm", "versa"):
            pair = f"{model}-{prm}"
            cases = []
            for idx, question in enumerate(questions):
                trace = collected[idx * 10:(idx + 1) * 10]
                candidates = [{**r, **r["scores"][prm]} for r in trace]
                cases.append(replay_question(question, candidates, pair, frozen, historical))
            matched[pair] = cost_match(cases)
            report.extend(summarizer(pair, cases))
            write_rows(output / f"{pair}-predictions.jsonl.gz", cases)
            print(pair, len(cases), len(cases[0]["outcomes"]), flush=True)
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, report[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
    shutil.copyfile(job / "manifest.json", output / "dataset.json")
    sources = read(compact / "sources.json") if compact is not None else {
                                    "run": config, "gate_reference_pr": 68,
                                    "confidence_reference_pr": 64, "questions": len(questions),
                                    "framework": {f.name: sha_file(f) for f in sorted((job / "framework").glob("*.py"))},
                                    "environment": [read(job / "generation" / model / "config.json") for model in config["generators"]],
                                    "scoring": {name: read(job / "scores" / name / "assets.json") for name in config["scorers"]},
                                    "scoring_profiles": {name: read(job / "scores" / name / "batch-profile.json")
                                                         for name in config["scorers"]
                                                         if (job / "scores" / name / "batch-profile.json").exists()}}
    if sources["run"] != config:
        raise ValueError("Compact replay generation configuration differs")
    write(output / "sources.json", {**sources, "matched": matched})
    if report_writer is None:
        write_agieval_report(output / "README.md", report, len(questions))
    else:
        report_writer(output / "README.md", report, len(questions))
    if compact is not None:
        shutil.copyfile(compact / "raw-archive.sha256", output / "raw-archive.sha256")
    else:
        raw_paths = sorted((job / "generation").glob("*/*/*.jsonl.gz"))
        raw_paths += sorted((job / "scores").glob("*/*/*.jsonl.gz"))
        (output / "raw-archive.sha256").write_bytes("".join(
            f"{sha_file(path)}  {path.relative_to(job).as_posix()}\n" for path in raw_paths).encode())
    names = [f for f in sorted(output.iterdir()) if f.is_file() and f.name != "SHA256SUMS"]
    (output / "SHA256SUMS").write_bytes("".join(f"{sha_file(f)}  {f.name}\n" for f in names).encode())


def write_agieval_report(path, report, num_questions):
    lines = ["# AGIEval v1.1 frozen-rule results", "",
             f"{num_questions:,} source-deduplicated English non-mathematics questions. ",
             "Two independently generated ten-candidate pools, each scored by both PRMs. The weighted 5→10 gate is frozen from PR #68.",
             "The fixed-K mixture matches the weighted 5→10 token budget using costs and a deterministic question order.",
             "Token usage includes generation input, generation output and PRM input. These are replay statistics.", "",
             "| Model pair | Fixed K=10 | Five-way agreement | ReASC 5→10 | Token-matched fixed K |",
             "|---|---:|---:|---:|---:|"]
    for pair in PAIRS:
        by_method = {r["method"]: r for r in report if r["pair"] == pair and r["task"] == "all"}
        entries = [by_method[m] for m in ("fixed10-min", HARD, MAIN, MATCHED)]
        lines.append(f"| {pair} | " + " | ".join(
            f"{r['accuracy']:.2%} / {r['total_tokens']:,} / {r['prm_calls']:,}" for r in entries) + " |")
    lines += ["", "Cells show accuracy, token count, and PRM calls.", "",
              "[Full task table](comparison.csv) · [Source revisions](sources.json) · [Dataset manifest](dataset.json)", "",
              "Compact pools and per-question predictions are included here. Raw trajectories and raw token logprobs are separately indexed by the server archive manifest.", ""]
    path.write_bytes("\n".join(lines).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--compact", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    run(options.job, options.compact, options.output)
