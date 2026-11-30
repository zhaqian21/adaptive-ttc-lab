"""Independently aggregate the four paired archives reported for full MMLU-Pro E2."""
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
for expected, name in (line.split() for line in (root / "SHA256SUMS").read_text().splitlines()):
    assert sha256((root / name).read_bytes()).hexdigest() == expected, name
with (root / "comparison.csv").open(encoding="utf-8", newline="") as handle:
    table = {(r["pair"], r["cohort"], r["category"]): r for r in csv.DictReader(handle)}
assert len(table) == 120
keys = ("input_tokens", "output_tokens", "prm_input_tokens", "generator_calls", "prm_calls", "early_stopped")
previous = None
for pair in ("qwen-dprm", "llama-dprm", "qwen-versa", "llama-versa"):
    with gzip.open(root / "runs" / pair / "predictions.jsonl.gz", "rt", encoding="utf-8") as source:
        data = list(map(json.loads, source))
    ids = [(r["question_id"], r["gold"], r["category"], r["origin"]) for r in data]
    assert len(ids) == len({r[0] for r in ids}) == 12032 and (previous is None or previous == ids)
    previous = ids
    sums = {}
    for row in data:
        assert row["correct"] == (row["prediction"] == row["gold"])
        if row["origin"] == "new":
            candidates = row["candidates"]
            count = len(candidates)
            assert count == (5 if row["early_stopped"] else 10) == row["generator_calls"]
            assert all(c["index"] == i for i, c in enumerate(candidates))
            assert all(0 <= c["output_tokens"] <= 1024 for c in candidates)
            if row["early_stopped"]:
                assert row["prm_calls"] == row["prm_input_tokens"] == 0
                assert row["prediction"] and all(c["answer"] == row["prediction"] for c in candidates)
            assert all(sum(c[key] for c in candidates) == row[key] for key in keys[:3] + ("prm_calls",))
            cohorts = ("new-10632", "combined-12032")
        else:
            assert row["origin"] == "reused-online"
            cohorts = ("combined-12032",)
        for cohort in cohorts:
            for category in ("all", row["category"]):
                bucket = sums.setdefault((cohort, category), Counter())
                bucket["questions"] += 1
                bucket["correct"] += row["correct"]
                for key in keys:
                    bucket[key] += row[key]
    assert sums["new-10632", "all"]["questions"] == 10632
    assert len(sums) == 30
    for (cohort, category), observed in sums.items():
        e = table[pair, cohort, category]
        assert all(observed[k] == int(e[k]) for k in observed)
        assert float(e["accuracy"]) == observed["correct"] / observed["questions"]
        assert int(e["total_tokens"]) == sum(observed[k] for k in keys[:3])
print("Verified four aligned full E2 archives, 42,528 new predictions and all 120 report rows.")
