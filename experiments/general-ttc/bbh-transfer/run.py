"""Run or replay the pinned BBH experiment with the AGIEval candidate infrastructure."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path
import re
from statistics import fmean

import collect
from dataset import canonical_answer
import publish
import replay


FINAL = re.compile(
    r"(?:(?:line|step)\s+\d+\s*:\s*|[-*]\s+|\d+[.)]\s+)?\**"
    r"(?:FINAL(?:\s+ANSWER)?|ANSWER)\**\s*:\s*\**(.+?)\**", re.IGNORECASE,
)
STEP = re.compile(r"^step\s*(?:\d+)?\s*:\s*", re.IGNORECASE)
INSTRUCTIONS = {
    "option-letter": "an option letter such as A or B",
    "enumerated": "one of the answer choices stated for the task",
    "integer": "one signed or unsigned integer in digits",
    "brackets": "only the ordered string of closing brackets",
    "words": "only the original words in the requested order, separated by spaces",
}
FROZEN = {
    "reasc-frozen.json": "7634a46c80dd0d65cd787708ba8f8a5c7c75620df496805daa0e3f07d2ef18ff",
    "reasc-frozen-64.json": "09b85d21da1ebe9861e1bf2652563bf30f412e76be1d31b32716b3842e5ae6c7",
}
MATCHED_HARD = "fixed-k-token-matched-stop5"
MATCHED_REASC = "fixed-k-token-matched-reasc"


def prompt(row):
    return "Question: " + row["question"]


def messages(row):
    instruction = f"Write one reasoning step per line. End with a separate line FINAL: X, where X is {INSTRUCTIONS[row['answer_kind']]}."
    return [{"role": "system", "content": "You solve reasoning problems carefully."},
            {"role": "user", "content": f"{prompt(row)}\n\n{instruction}"}]


def parse_output(row, text):
    steps, answer = [], None
    for line in text.splitlines():
        line = line.strip().strip("*").strip()
        if not line:
            continue
        final = FINAL.fullmatch(line)
        if final:
            answer = canonical_answer(final[1], row)
        else:
            steps.append(STEP.sub("", line) or line)
    if answer is not None:
        suffix = f"({answer}) {row['choices'][answer]}" if row["choices"] else answer
        steps.append(f"The answer is {suffix}.")
    return tuple(steps), answer


def replay_question(row, candidates, pair, frozen, historical):
    result = replay.replay(row, candidates, pair, frozen, historical)
    answers = result["outcomes"]
    for k in range(3, 10):
        prefix = candidates[:k]
        index = max(range(k), key=lambda i: (bool(prefix[i]["answer"]),
            fmean(prefix[i]["step_scores"]) if prefix[i]["step_scores"] else -1.0))
        answers[f"fixed{k}-mean"] = replay.outcome(candidates, k, index, row["answer"], score=True, route="mean")
    return {**result, "format_group": row["format_group"], "gold_presented": not row["answer"].startswith("source-unmapped:")}


def match_cost(cases):
    return {
        method: replay.match_cost(cases, target_method=method, matched_method=name, seed="bbh-budget-v1")
        for method, name in ((replay.HARD, MATCHED_HARD), (replay.MAIN, MATCHED_REASC))
    }


def summaries(pair, cases):
    summary = list(replay.summaries(pair, cases, extra_groups=("format_group",)))
    by_method = defaultdict(list)
    for row in summary:
        if row["task"] not in ("all", "option-letter", "short-answer"):
            by_method[row["method"]].append(row)
    for method, task_rows in by_method.items():
        families = defaultdict(list)
        for row in task_rows:
            task = row["task"]
            for name in ("logical_deduction", "tracking_shuffled_objects"):
                if task.startswith(name + "_"):
                    task = name
                    break
            families[task].append(row["accuracy"])
        if len(task_rows) != 27 or len(families) != 23:
            raise ValueError("BBH macro-average grouping differs from the source release")
        overall = next(row for row in summary if row["task"] == "all" and row["method"] == method)
        overall["macro_23_accuracy"] = fmean(fmean(values) for values in families.values())
    for row in summary:
        row.setdefault("macro_23_accuracy", "")
    return summary


def write_report(path, report, questions):
    lines = [
        "# BBH full candidate replay", "",
        f"{questions:,} frozen questions across 27 files and 23 task families.",
        "Five-way exact answer agreement is the primary policy. It skips scoring when all five valid answers agree, and otherwise ranks ten trajectories by their lowest step score.",
        "The three ablations disable early stopping, substitute mean step score, or substitute majority vote.",
        "Equal-token fixed-K uses a deterministic mixture of two adjacent K values, selected by costs before reading correctness.",
        "The ReASC variants reuse the MMLU-Pro normalization and thresholds. The reported costs come from candidate replay.", "",
        "| Model pair | Fixed 10 + minimum | Five-way + minimum | Five-way + mean | Five-way + vote | Equal-token fixed K |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pair in replay.PAIRS:
        by_method = {row["method"]: row for row in report if row["pair"] == pair and row["task"] == "all"}
        cells = [by_method[m] for m in ("fixed10-min", replay.HARD, "stop5-mean", "stop5-vote", MATCHED_HARD)]
        lines.append(f"| {pair} | " + " | ".join(
            f"{row['accuracy']:.2%} / {row['total_tokens']:,} / {row['prm_calls']:,}" for row in cells) + " |")
    lines.extend([
        "", "Cells show micro accuracy, total tokens, and PRM calls. The CSV also includes the 23-task macro average, all task groups and both answer formats.",
        "Three source targets lack an exact displayed option. Their original targets and question IDs remain in the full denominator.",
        "", "[Full results](comparison.csv) · [Frozen question manifest](dataset.json) · [Run settings](sources.json)", "",
    ])
    path.write_bytes("\n".join(lines).encode())


def verify_smoke(job):
    _, questions = collect.load_job(job)
    coverage = {row["category"] for row in questions}
    if len(questions) != 54 or len(coverage) != 27:
        raise ValueError("Smoke run must include both sample questions from each task file")
    for model in ("qwen", "llama"):
        data = replay.pool(job, model, questions, 10)
        valid = Counter(row["id"].rsplit("-", 1)[0] for row in data if row["answer"] is not None)
        missing = [row["id"] for row in questions if row["id"].rsplit("-", 1)[0] not in valid]
        for row in data:
            for scores in row["scores"].values():
                if not all(math.isfinite(value) for value in scores["step_scores"]):
                    raise ValueError(f"Invalid smoke score: {row['id']}")
        for name in ("dprm", "versa"):
            if not any(row["scores"][name]["prm_calls"] for row in data):
                raise ValueError(f"No {name} calls for {model} smoke data")
        print(f"{model}: {len(data)} smoke candidates, {sum(valid.values())} parseable; tasks without a valid output {missing}",
              flush=True)
        if missing:
            raise ValueError("Model produced no valid candidate for at least one task")


def reparse_smoke(job):
    _, questions = collect.load_job(job)
    by_id = {row["id"]: row for row in questions}
    for path in sorted((job / "generation").glob("*/*/rows.jsonl.gz")):
        records = list(collect.read_rows(path))
        changed = False
        for row in records:
            steps, answer = parse_output(by_id[row["id"]], row["text"])
            if (list(steps), answer) != (row["steps"], row["answer"]):
                row.update(steps=steps, answer=answer)
                changed = True
        if changed:
            collect.write_rows(path, records)


def run(args):
    job = args.job
    if args.stage == "generate":
        collect.collect(job, args.name, messages=messages, parse_output=parse_output)
    elif args.stage == "score":
        if job.name == "smoke" and args.name == "dprm" and not (job / "scores" / "dprm").exists():
            reparse_smoke(job)
        collect.score(job, args.name, prompt=prompt)
    elif args.stage == "check":
        verify_smoke(job)
    elif args.stage == "replay":
        for filename, expected in FROZEN.items():
            if sha256((job / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Frozen ReASC parameters differ: {filename}")
        replay.run(job, args.compact, args.output, replay_question=replay_question, cost_match=match_cost,
                   summarizer=summaries, report_writer=write_report)
    elif args.stage == "publish":
        publish.run(job, result_path="experiments/general-ttc/results/bbh-full-transfer",
                    target_branch="codex/bbh-full-reasc-transfer",
                    commit_message="Add audited BBH full replay results and candidate pools")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "score", "check", "replay", "publish"))
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--name")
    parser.add_argument("--compact", type=Path)
    parser.add_argument("--output", type=Path)
    run(parser.parse_args())
