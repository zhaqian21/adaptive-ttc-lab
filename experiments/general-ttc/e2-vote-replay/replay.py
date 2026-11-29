"""Replay early-stop majority voting on the archived E2 online candidates."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen


REPO = "zhaqian21/adaptive-ttc-lab"
RESULTS = "experiments/general-ttc/results"
ONLINE = "mmlu-pro-e2-online"
TRANSFER = "mmlu-pro-e2-transfer"
ARCHIVES = {
    ONLINE: (46, "275f76459db89fab7ceca84b46d8f0373d224513"),
    TRANSFER: (47, "2ab98836aef79ada63fdf6d327ac1622648205d8"),
}
PAIRS = (
    ("qwen-versa", TRANSFER, "runs/qwen-versa/stop5-min"),
    ("llama-versa", TRANSFER, "runs/llama-versa/stop5-min"),
    ("qwen-dprm", ONLINE, "runs/stop5-min"),
    ("llama-dprm", TRANSFER, "runs/llama-dprm/stop5-min"),
)
SETTINGS = {
    "method": "E2",
    "outer_k": 10,
    "seed": 0,
    "max_tokens": 1024,
    "prm_aggregation": "min",
    "agreement_stop": 5,
    "manifest_sha256": "9246bdbb6f285f89babb74cbefa6cd3f8e443f79bf798130c867ab2d4b509dd0",
}
COST_FIELDS = ("generator_calls", "input_tokens", "output_tokens", "prm_calls", "prm_input_tokens")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def download(url):
    with urlopen(url, timeout=90) as response:
        return response.read()


def read_archive(base_url, folder, checksums):
    used = {}

    def read(name):
        path = folder + "/" + name
        data = download(base_url + path)
        if digest(data) != checksums[path]:
            raise ValueError("SHA-256 mismatch: " + path)
        used[path] = checksums[path]
        return data

    config = json.loads(read("config.json"))
    summary = json.loads(read("summary.json"))
    predictions = sorted(
        path[len(folder) + 1 :]
        for path in checksums
        if path.startswith(folder + "/predictions") and path.endswith(".jsonl.gz")
    )
    expected_shards = 1 if folder == "runs/stop5-min" else 4
    if len(predictions) != expected_shards:
        raise ValueError("Unexpected prediction shard count: " + folder)

    rows = []
    for name in predictions:
        with gzip.GzipFile(fileobj=io.BytesIO(read(name))) as source:
            rows.extend(json.loads(line) for line in source)
    return config, summary, rows, used


def vote_for_answer(answers):
    """Count valid answers; equal totals favor the first tied answer seen."""
    votes = Counter(answer for answer in answers if answer)
    return max(votes, key=votes.get, default=None), dict(votes)


def replay_question(row):
    candidates = row["candidates"]
    answers = [candidate["answer"] for candidate in candidates]
    stopped = len(answers) >= 5 and bool(answers[0]) and all(a == answers[0] for a in answers[:5])
    expected_count = 5 if stopped else 10
    if stopped != row["early_stopped"] or len(answers) != expected_count:
        raise ValueError("Inconsistent early-stop state: " + row["task_id"])

    minima = [
        min(candidate["step_scores"], default=None)
        for candidate in candidates
    ]

    def rank(index):
        score = minima[index]
        return bool(answers[index]), score if score is not None else -1.0

    selected = 0 if stopped else max(range(expected_count), key=rank)
    prm_prediction = answers[selected]
    prm_correct = prm_prediction == row["gold"]
    if (selected, prm_prediction, prm_correct) != (row["selected"], row["prediction"], row["correct"]):
        raise ValueError("Could not reproduce archived PRM choice: " + row["task_id"])

    generation = [event for event in row["events"] if event["kind"] == "generation"]
    scoring = [event for event in row["events"] if event["kind"] == "prm"]
    costs = {
        "generator_calls": len(generation),
        "input_tokens": sum(event["usage"]["prompt_tokens"] for event in generation),
        "output_tokens": sum(event["usage"]["completion_tokens"] for event in generation),
        "prm_calls": len(scoring),
        "prm_input_tokens": sum(event["input_tokens"] for event in scoring),
    }
    if (
        costs["generator_calls"] != expected_count
        or (stopped and costs["prm_calls"])
        or any(costs[key] != row[key] for key in COST_FIELDS)
    ):
        raise ValueError("Inconsistent archived token or request counts: " + row["task_id"])

    majority_prediction, counts = vote_for_answer(answers)
    return {
        "task_id": row["task_id"],
        "category": row["category"],
        "gold": row["gold"],
        "early_stopped": stopped,
        "candidate_answers": answers,
        "candidate_minimum_step_scores": minima,
        "vote_counts": counts,
        "generator_calls": costs["generator_calls"],
        "generator_input_tokens": costs["input_tokens"],
        "generator_output_tokens": costs["output_tokens"],
        "minimum_step": {
            "selected_candidate_index": selected,
            "prediction": prm_prediction,
            "correct": prm_correct,
            "prm_calls": costs["prm_calls"],
            "prm_input_tokens": costs["prm_input_tokens"],
        },
        "majority": {
            "prediction": majority_prediction,
            "correct": majority_prediction == row["gold"],
            "prm_calls": 0,
            "prm_input_tokens": 0,
        },
    }


def replay_pair(pair, base_url, checksums):
    name, archive, folder = pair
    config, summary, source_rows, used = read_archive(base_url, folder, checksums)
    for field, expected in SETTINGS.items():
        if config[field] != expected:
            raise ValueError(name + " unexpected setting: " + field)

    rows = [replay_question(row) for row in source_rows]
    identities = [(row["task_id"], row["category"], row["gold"]) for row in rows]
    task_ids = [task_id for task_id, _, _ in identities]
    if len(task_ids) != 1400 or len(set(task_ids)) != 1400 or task_ids != config["questions"]:
        raise ValueError(name + " question list is incomplete or out of order")

    totals = {
        "questions": len(rows),
        "early_stopped": sum(row["early_stopped"] for row in rows),
        "correct": sum(row["minimum_step"]["correct"] for row in rows),
        "generator_calls": sum(row["generator_calls"] for row in rows),
        "input_tokens": sum(row["generator_input_tokens"] for row in rows),
        "output_tokens": sum(row["generator_output_tokens"] for row in rows),
        "prm_calls": sum(row["minimum_step"]["prm_calls"] for row in rows),
        "prm_input_tokens": sum(row["minimum_step"]["prm_input_tokens"] for row in rows),
    }
    if any(summary[key] != value for key, value in totals.items()):
        raise ValueError(name + " did not reproduce the archived summary")

    majority_correct = sum(row["majority"]["correct"] for row in rows)
    flips = Counter((row["minimum_step"]["correct"], row["majority"]["correct"]) for row in rows)
    gen_tokens = totals["input_tokens"] + totals["output_tokens"]
    comparison = {
        "pair": name,
        "questions": totals["questions"],
        "early_stopped": totals["early_stopped"],
        "generator_calls_both": totals["generator_calls"],
        "generator_input_tokens_both": totals["input_tokens"],
        "generator_output_tokens_both": totals["output_tokens"],
        "minimum_step_correct": totals["correct"],
        "minimum_step_accuracy_pct": format(100 * totals["correct"] / len(rows), ".4f"),
        "minimum_step_total_tokens": gen_tokens + totals["prm_input_tokens"],
        "minimum_step_prm_calls": totals["prm_calls"],
        "majority_correct": majority_correct,
        "majority_accuracy_pct": format(100 * majority_correct / len(rows), ".4f"),
        "majority_total_tokens": gen_tokens,
        "majority_prm_calls": 0,
        "majority_minus_minimum_step_correct": majority_correct - totals["correct"],
        "majority_flip_correct": flips[False, True],
        "majority_flip_incorrect": flips[True, False],
        "token_saving": totals["prm_input_tokens"],
    }
    return identities, rows, comparison, used


def write_rows(path, rows):
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as output:
        for row in rows:
            output.write((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))


def run(output_dir):
    archives = {}
    sources = {}
    for archive, (pr, commit) in ARCHIVES.items():
        base_url = f"https://raw.githubusercontent.com/{REPO}/{commit}/{RESULTS}/{archive}/"
        checksums = {}
        for line in download(base_url + "SHA256SUMS").decode("utf-8").splitlines():
            if line.strip():
                checksum, path = line.split(maxsplit=1)
                path = path[2:] if path.startswith("./") else path
                checksums[path] = checksum
        archives[archive] = (base_url, checksums)
        sources[archive] = {"pull_request": pr, "commit": commit, "archive_url": base_url, "files": {}}

    with ThreadPoolExecutor(max_workers=len(PAIRS)) as executor:
        jobs = [executor.submit(replay_pair, pair, *archives[pair[1]]) for pair in PAIRS]
        results = [job.result() for job in jobs]
    if any(result[0] != results[0][0] for result in results[1:]):
        raise ValueError("Question lists, categories or gold labels differ across combinations")

    output_dir.mkdir(parents=True, exist_ok=True)
    comparisons = []
    files = []
    for (name, archive, _), (_, rows, comparison, used) in zip(PAIRS, results):
        path = output_dir / f"{name}.jsonl.gz"
        write_rows(path, rows)
        files.append(path)
        comparisons.append(comparison)
        sources[archive]["files"].update(used)

    csv_path = output_dir / "comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparisons)
    files.append(csv_path)

    sources_path = output_dir / "sources.json"
    sources_path.write_bytes((json.dumps(sources, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    files.append(sources_path)

    checksums = "".join(f"{digest(path.read_bytes())}  {path.name}\n" for path in sorted(files))
    (output_dir / "SHA256SUMS").write_bytes(checksums.encode("utf-8"))
    print(csv_path.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)
