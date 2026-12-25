"""Independently verify an extension archive against its 8,192-token predecessor."""
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

archive, previous = map(Path, sys.argv[1:])
fields = ("model", "task_id", "cot_id")


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return list(map(json.loads, source))


def key(item):
    return tuple(item[field] for field in fields)


for sha, name in map(str.split, (archive / "SHA256SUMS").read_text().splitlines()):
    assert sha256((archive / name).read_bytes()).hexdigest() == sha, name
old_attempts = {key(item): item["attempts"][-1]["candidate"]
                for item in read(previous / "replacement-attempts.jsonl.gz")
                if item["attempts"][-1]["candidate"]["finish_reason"] == "length"}
new_attempts = read(archive / "extension-attempts.jsonl.gz")
assert Counter(k[0] for k in old_attempts) == {"qwen": 1, "llama": 92}
assert len(new_attempts) == len(old_attempts) == 93
new = {key(item): item for item in new_attempts}
assert set(new) == set(old_attempts)
for k, record in new.items():
    old = old_attempts[k]
    candidate = record["candidate"]
    assert candidate["seed"] == record["seed"] == old["seed"]
    assert candidate["cot_id"] == old["cot_id"]
    assert record["max_tokens"] == 16384
    assert candidate["generation_output_tokens"] <= record["max_tokens"]
    assert candidate["finish_reason"] != "length" or candidate["generation_output_tokens"] == record["max_tokens"]
for scorer in ("versa", "dprm"):
    scores = read(archive / f"{scorer}-repair-scores.jsonl.gz")
    assert len(scores) == len(new_attempts) and {key(item) for item in scores} == set(new)
    for item in scores:
        c = new[key(item)]["candidate"]
        encoded = json.dumps(c, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        assert item["candidate_sha256"] == sha256(encoded).hexdigest()
        assert len(item["step_scores"]) == len(c["steps"]) + bool(c["answer"])
with (archive / "comparison.csv").open(encoding="utf-8", newline="") as handle:
    table = {(r["combination"], r["arm"]): r for r in csv.DictReader(handle)}
assert len(table) == 28
for pair in ("qwen-versa", "qwen-dprm", "llama-versa", "llama-dprm"):
    prev_rows, rows = read(previous / f"{pair}.jsonl.gz"), read(archive / f"{pair}.jsonl.gz")
    assert len(prev_rows) == len(rows) == 198
    totals = {}
    for old, row in zip(prev_rows, rows):
        assert row["task_id"] == old["task_id"] and row["gold"] == old["gold"]
        assert row["at_8192"] == old["after"] and row["at_1024"] == old["before"]
        touched = {c for model, tid, c in new if model == pair.split("-")[0] and tid == row["task_id"]}
        assert set(row["extended_cot_ids"]) == touched
        for arm, after in row["at_16384"].items():
            before = row["at_8192"][arm]
            assert after["correct"] == (after["prediction"] == row["gold"])
            if not touched:
                assert before == after
            bucket = totals.setdefault(arm, Counter())
            for stage, trial in (("at_1024", row["at_1024"][arm]), ("at_8192", before), ("at_16384", after)):
                for field in ("correct", "generation_calls", "generation_output_tokens",
                              "generation_input_tokens", "prm_calls", "prm_input_tokens"):
                    bucket[f"{stage}_{field}"] += trial[field]
                bucket[f"{stage}_total_tokens"] += sum(
                    trial[f] for f in ("generation_output_tokens", "generation_input_tokens", "prm_input_tokens"))
            bucket["wrong_to_correct"] += not before["correct"] and after["correct"]
            bucket["correct_to_wrong"] += before["correct"] and not after["correct"]
    for arm, bucket in totals.items():
        assert all(int(table[pair, arm][k]) == value for k, value in bucket.items())
print("Verified 93 slot identities, 186 replacement re-scores, 792 paired questions and all 28 metric rows.")
