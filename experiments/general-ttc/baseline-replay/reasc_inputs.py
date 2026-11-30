"""Recover each PR #57 candidate's original chat prefix and displayed completion."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from replay_baselines import (GEN_COST, PAIR_LABELS, PRM_COST, RESULTS, SOURCES, current_candidates,
                              frozen_inputs, mmlu_baseline_inputs, mmlu_candidates, read_jsonl,
                              verified_index, write_json, write_jsonl)
from inference import Iteration, Task, parse


BASE_COMMIT = "f28b06098ef58138988303b2218e2c516ce70bd9"
BASE_REPORT = RESULTS / "e2-literature-baseline-replay"
BASE_MANIFEST = "a23b2a5662236634dbd79d9b437841ea7203600bd960c6c41e75242ed9a45d87"
AUTHOR_COMMIT = "8ee1c76ea0c04bb3cdb81d09bc2655dbc3a8cecb"
SYSTEM = "You solve multiple-choice reasoning problems carefully."
ARCHIVED_KEYS = ("cot_id", "answer", "step_scores", *GEN_COST, *PRM_COST)


def messages(question, task_id):
    task = Task(task_id, question["category"], question["question"], tuple(question["options"]))
    prompts = []

    def capture(prompt, *_):
        prompts.append(prompt)
        return "", {}

    Iteration(task, capture, None, 0, 1024, 2, None).finish()
    prompt, = prompts
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def mmlu_inputs():
    frozen = RESULTS / "mmlu-pro-1400/mmlu-pro-1400.json.gz"
    import gzip
    questions = {q["id"]: q for q in json.loads(gzip.decompress(frozen.read_bytes()))["questions"]}
    for pair, originals, _ in mmlu_baseline_inputs(RESULTS / SOURCES["mmlu-pro"][2]):
        for row in originals:
            events = [event for event in row["events"] if event["kind"] == "generation"]
            if any(event["purpose"] != "complete" for event in events):
                raise ValueError(f"Unexpected E2 generation purpose: {row['task_id']}")
            qid = row["task_id"]
            yield pair, qid, messages(questions[qid], qid), mmlu_candidates(row), [e["text"] for e in events]


def gpqa_inputs():
    baseline = RESULTS / "gpqa-diamond-e2-replay"
    repair = RESULTS / "gpqa-diamond-truncation-repair"
    extension = RESULTS / "gpqa-diamond-truncation-extension"
    originals, replacements, scores = frozen_inputs(baseline, repair, extension)
    for pair in PAIR_LABELS:
        model, prm = pair.split("-")
        generation = [row for row in originals if row["model"] == model]
        scored = read_jsonl(baseline / f"{pair}.jsonl.gz")
        if [r["task_id"] for r in generation] != [r["task_id"] for r in scored]:
            raise ValueError(f"Unexpected original GPQA score order: {pair}")
        for original, archived in zip(generation, scored):
            qid = original["task_id"]
            candidates = current_candidates(original, archived, replacements, scores[prm])
            texts = [replacements.get((model, qid, c["cot_id"]), c)["text"] for c in original["candidates"]]
            yield pair, qid, messages(original, qid), candidates, texts


def prepare(output):
    if verified_index(BASE_REPORT) != BASE_MANIFEST:
        raise ValueError("Use the original PR #57 archive")
    pools = {"qwen": {}, "llama": {}}
    output.mkdir(parents=True, exist_ok=True)
    for dataset, source in (("mmlu-pro", mmlu_inputs), ("gpqa-diamond", gpqa_inputs)):
        previous = {pair: {r["task_id"]: r for r in read_jsonl(BASE_REPORT / f"{dataset}-{pair}.jsonl.gz")}
                    for pair in PAIR_LABELS}
        rows = []
        for pair, qid, chat, candidates, texts in source():
            reference = previous[pair].pop(qid)
            archived = [{k: candidate[k] for k in ARCHIVED_KEYS} for candidate in candidates]
            if archived != reference["candidates"] or len(texts) != len(candidates) or len(texts) != 10:
                raise ValueError(f"Input differs from PR #57: {dataset} {pair} {qid}")
            option_count = 10 if dataset == "mmlu-pro" else 4
            if any(parse(text, option_count)[1] != c["answer"] for text, c in zip(texts, archived)):
                raise ValueError(f"Original completion and parsed selection differ: {dataset} {pair} {qid}")
            model = pair.split("-")[0]
            keys = []
            for candidate, text in zip(candidates, texts):
                key = sha256(json.dumps([chat, text], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
                pools[model][key] = {"id": key, "chat": chat, "text": text,
                                     **{k: candidate[k] for k in GEN_COST}}
                keys.append(key)
            rows.append({"combination": pair, "task_id": qid, "keys": keys})
        if any(previous.values()):
            raise ValueError(f"Incomplete confidence input: {dataset}")
        write_jsonl(output / f"alignment-{dataset}.jsonl.gz", rows)
    for model, rows in pools.items():
        write_jsonl(output / f"input-{model}.jsonl.gz", rows.values())
        print(f"{model}: {len(rows):,} unique completions, {sum(row[GEN_COST[1]] for row in rows.values()):,} archived output tokens")
    files = sorted(output.glob("*.jsonl.gz"))
    write_json(output / "inputs.json", {
        "source_commit": BASE_COMMIT, "source_sha256sums": BASE_MANIFEST,
        "candidate_counts": {model: len(rows) for model, rows in pools.items()},
        "sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in files},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    prepare(parser.parse_args().output_dir)
