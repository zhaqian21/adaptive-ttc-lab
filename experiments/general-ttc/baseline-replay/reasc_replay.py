"""Run the author's unlabeled ReASC calibration and replay on the PR #57 prefix."""

import argparse
from hashlib import sha256
import json
from math import exp, isfinite
from pathlib import Path
import shutil

import numpy as np
from scipy.special import betaincc
from sklearn.mixture import GaussianMixture

from reasc_inputs import AUTHOR_COMMIT, BASE_COMMIT, BASE_MANIFEST, BASE_REPORT, read_jsonl, write_json, write_jsonl
from replay_baselines import (CAP, DATASETS, METHODS, PAIR_LABELS, candidate_outcome,
                              csv_rows, read_csv, summarize, verified_index, write_table)


REASC = {"reasc": "ReASC（2026 · Findings of ACL）"}
TARGET = 0.90
STOP = 0.95
WEIGHT = 0.7


def calibrate(first):
    scores = np.asarray(first, dtype=np.float64)
    if not np.isfinite(scores).all() or scores.std() <= 0:
        raise ValueError("ReASC requires varied, finite first-candidate confidence")
    distribution = GaussianMixture(n_components=2, covariance_type="full", random_state=0)
    distribution.fit(scores[:, None])
    high = int(np.argmax(distribution.means_[:, 0]))
    ordered = np.sort(scores)
    posterior = distribution.predict_proba(ordered[:, None])[:, high]
    passing = ordered[posterior >= TARGET]
    cutoff = float(passing[0]) if len(passing) else float(ordered[-1])
    gate = max(float(distribution.means_[high, 0]), cutoff)
    return {"mean": float(scores.mean()), "std": float(scores.std()), "gate": gate,
            "posterior_cutoff": cutoff, "posterior_target_met": bool(len(passing)),
            "gmm_means": distribution.means_.ravel().tolist(),
            "gmm_variances": distribution.covariances_.ravel().tolist(),
            "gmm_weights": distribution.weights_.tolist(), "calibration_questions": len(scores)}


def evaluate(row, confidence, stats):
    candidates = row["candidates"]
    answers = [c["answer"] for c in candidates]
    if len(confidence) != CAP or len(answers) != CAP:
        raise ValueError("ReASC needs the exact ten-candidate archive")
    if answers[0] and confidence[0] >= stats["gate"]:
        return candidate_outcome(row, candidates, 0, 1, "single-confidence")
    votes = {}
    posterior = None
    for count, (answer, certainty) in enumerate(zip(answers, confidence), start=1):
        if not answer:
            continue
        weight = max(1.0, exp(WEIGHT * (certainty - stats["mean"]) / stats["std"]))
        votes[answer] = votes.get(answer, 0.0) + weight
        leaders = sorted(votes, key=votes.get, reverse=True)
        leader = leaders[0]
        runner_up = votes[leaders[1]] if len(leaders) > 1 else 0.0
        posterior = float(betaincc(votes[leader] + 1.0, runner_up + 1.0, 0.5))
        if posterior >= STOP:
            result = candidate_outcome(row, candidates, answers.index(leader), count, "weighted-beta")
            return {**result, "posterior": posterior}
    winner = max(votes, key=votes.get, default=None)
    result = candidate_outcome(row, candidates, answers.index(winner) if winner else None, CAP, "weighted-at-cap")
    return {**result, "posterior": posterior}


def checked_file(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Confidence archive checksum mismatch: {path}")
    return path


def load_confidence(inputs, confidence):
    manifest = json.loads((inputs / "inputs.json").read_bytes())
    if (manifest["source_commit"], manifest["source_sha256sums"]) != (BASE_COMMIT, BASE_MANIFEST):
        raise ValueError("Use the frozen PR #57 confidence inputs")
    values = {}
    metadata = {}
    for model in ("qwen", "llama"):
        info = json.loads((confidence / f"confidence-{model}.json").read_bytes())
        source = f"input-{model}.jsonl.gz"
        if (info["model"], info["source_sha256"], info["author_commit"], info["limit"], info["candidates"]) != (
                model, manifest["sha256"][source], AUTHOR_COMMIT, None, manifest["candidate_counts"][model]):
            raise ValueError(f"Confidence was generated with an unexpected input or limit: {model}")
        path = checked_file(confidence / f"confidence-{model}.jsonl.gz", info["sha256"])
        rows = read_jsonl(path)
        reference = read_jsonl(checked_file(inputs / source, manifest["sha256"][source]))
        if [r["id"] for r in rows] != [r["id"] for r in reference]:
            raise ValueError(f"Confidence record order differs from the input: {model}")
        if not all(isfinite(r["confidence"]) and r["prompt_tokens"] == ref["generation_input_tokens"]
                   for r, ref in zip(rows, reference)):
            raise ValueError(f"Invalid confidence or prompt token count: {model}")
        values[model] = {r["id"]: r["confidence"] for r in rows}
        metadata[model] = info
    return manifest, values, metadata


def run(inputs, confidence, output):
    if verified_index(BASE_REPORT) != BASE_MANIFEST or output.resolve() == BASE_REPORT.resolve():
        raise ValueError("Use the original PR #57 archive and a separate output directory")
    manifest, values, metadata = load_confidence(inputs, confidence)
    table = []
    for row in read_csv(BASE_REPORT / "comparison.csv"):
        table.append({key: (float(value) if key == "accuracy" else int(value) if value.isdecimal() else value)
                      for key, value in row.items()})
    output.mkdir(parents=True, exist_ok=True)
    calibration = {}
    used = {model: set() for model in values}
    for dataset in DATASETS:
        name = f"alignment-{dataset}.jsonl.gz"
        alignment = read_jsonl(checked_file(inputs / name, manifest["sha256"][name]))
        calibration[dataset] = {}
        for pair in PAIR_LABELS:
            model = pair.split("-")[0]
            ordered = [r for r in alignment if r["combination"] == pair]
            candidates = read_jsonl(BASE_REPORT / f"{dataset}-{pair}.jsonl.gz")
            if [r["task_id"] for r in ordered] != [r["task_id"] for r in candidates]:
                raise ValueError(f"Question order differs from PR #57: {dataset} {pair}")
            scores = [[values[model][k] for k in item["keys"]] for item in ordered]
            stats = calibrate([s[0] for s in scores])
            calibration[dataset][pair] = stats
            rows = []
            for source, aligned, confidence_scores in zip(candidates, ordered, scores):
                used[model].update(aligned["keys"])
                decision = evaluate(source, confidence_scores, stats)
                rows.append({"task_id": source["task_id"], "category": source["category"], "gold": source["gold"],
                             "candidate_answers": [c["answer"] for c in source["candidates"]],
                             "confidence_ids": aligned["keys"], "confidences": confidence_scores,
                             "outcomes": {"reasc": decision}})
            write_jsonl(output / f"{dataset}-{pair}.jsonl.gz", rows)
            table.extend(summarize(dataset, pair, rows, REASC))
    if len(table) != 72 or any(used[model] != values[model].keys() for model in used):
        raise ValueError("Unexpected condition or confidence coverage")
    for model in metadata:
        for suffix in ("json", "jsonl.gz"):
            path = f"confidence-{model}.{suffix}"
            shutil.copyfile(confidence / path, output / path)
    csv_rows(output / "comparison.csv", table)
    write_table(output / "comparison.md", table, {**METHODS, **REASC})
    write_json(output / "calibration.json", {"paper": "2026.findings-acl.1085", "author_commit": AUTHOR_COMMIT,
               "base_commit": BASE_COMMIT, "inputs": manifest, "cap": CAP, "target_posterior": TARGET,
               "beta_threshold": STOP, "weight_scale": WEIGHT, "calibration": calibration,
               "actual_new_generation_calls": 0, "actual_new_prm_calls": 0})
    paths = sorted(p for p in output.iterdir() if p.is_file() and p.name not in ("SHA256SUMS", "README.md"))
    (output / "SHA256SUMS").write_bytes("".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in paths).encode())
    print("ReASC results for all eight dataset–combination pairs are ready.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--confidence", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.confidence, args.output_dir)
