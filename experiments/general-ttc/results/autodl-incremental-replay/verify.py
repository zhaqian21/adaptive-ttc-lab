"""Verify 14B replay results and reconstruct GPQA without inference (Python 3.8+)."""
import argparse
import gzip
import hashlib
import json
import math
import urllib.request
from collections import defaultdict
from pathlib import Path

from pool_builder import select_gamma, is_valid

ROOT = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def check(ok, key):
    if not ok:
        raise ValueError(key)


def verify_14b(name, n):
    groups = defaultdict(dict)
    with gzip.open(ROOT / (name + "-qwen14b-replay-pool.jsonl.gz")) as f:
        for row in map(json.loads, f):
            group = groups[row["id"]]
            i = row["index"]
            check(i not in group and set(row["scores"]) == {"dprm", "versa"}, (row["id"], i))
            group[i] = row
            for s in row["scores"].values():
                check(s["prm_calls"] == 1 and s["step_scores"] and
                      all(map(math.isfinite, s["step_scores"])), (row["id"], i))
    check(len(groups) == n, name)
    for prm in ("dprm", "versa"):
        correct = tokens = calls = 0
        for qid, group in groups.items():
            check(set(group) == set(range(10)) and len({r["gold"] for r in group.values()}) == 1, qid)
            rows = [group[i] for i in range(10)]
            first = [r["answer"] for r in rows[:5]]
            stop = is_valid(first[0]) and len(set(first)) == 1
            tokens += sum(r["input_tokens"] + r["output_tokens"] for r in rows[:5 if stop else 10])
            if stop:
                answer = first[0]
            else:
                candidates = [dict(answer=r["answer"], **r["scores"][prm]) for r in rows]
                answer = select_gamma(candidates, 3)
                tokens += sum(c["prm_input_tokens"] for c in candidates)
                calls += sum(c["prm_calls"] for c in candidates)
            correct += answer == rows[0]["gold"]
        summary = ROOT.parent / "agieval-bbh-full-qwen14b" / ("summary_" + name + "_qwen14b.json")
        if summary.exists():
            ref = json.loads(summary.read_bytes())["prms"][prm]
            check((round(100 * correct / n, 2), tokens, calls) ==
                  (ref["policies"]["stop5-agpv-g3"], ref["stop5_tokens"], ref["stop5_prm_calls"]), prm)
        print(name, prm, correct, n, tokens, calls, "summary matched" if summary.exists() else "pool only")


def restore(src, out):
    index = json.loads((ROOT / "gpqa-index.json").read_bytes())
    data = {}
    for path, expected in index["inputs"].items():
        if src:
            raw = (src / path).read_bytes()
        else:
            url = "https://raw.githubusercontent.com/zhaqian21/adaptive-ttc-lab/" + index["commit"] + "/" + path
            with urllib.request.urlopen(url, timeout=90) as f:
                raw = f.read()
        check(digest(raw) == expected, path)
        data[path] = list(map(json.loads, gzip.decompress(raw).splitlines()))

    def read(suffix):
        found = [rows for p, rows in data.items() if p.endswith(suffix)]
        check(len(found) == 1, suffix)
        return found[0]

    def key(r):
        return r["model"], r["task_id"], r["cot_id"]

    pools = {m: read("/" + m + "-pool.jsonl.gz") for m in ("llama", "qwen")}
    for stage, filename, count in [("repair", "replacement", 442), ("extension", "extension", 93)]:
        attempts = read("/" + filename + "-attempts.jsonl.gz")
        updates = {key(r): r.get("attempts", [r])[-1]["candidate"] for r in attempts}
        check(len(updates) == len(attempts) == count, stage)
        for prm in ("dprm", "versa"):
            scores = read("-" + stage + "/" + prm + "-repair-scores.jsonl.gz")
            check(len(scores) == count and {key(r) for r in scores} == set(updates), prm)
            for r in scores:
                check(digest(canonical(updates[key(r)])) == r["candidate_sha256"] and
                      len(r["step_scores"]) == r["scored_step_count"] and
                      all(map(math.isfinite, r["step_scores"])), key(r))
        for model, rows in pools.items():
            rel = stage + "/" + model + "-pool.jsonl.gz"
            check(len({r["task_id"] for r in rows}) == len(rows) == 198, rel)
            for row in rows:
                for i, c in enumerate(row["candidates"]):
                    k = (model, row["task_id"], c["cot_id"])
                    row["candidates"][i] = updates.pop(k, c)
                check(len(row["candidates"]) == 10, row["task_id"])
            check([{"id": r["task_id"], "sha256": digest(canonical(r))} for r in rows]
                  == index["merged"][rel], rel)
            if out:
                dest = out / rel
                dest.parent.mkdir(exist_ok=True, parents=True)
                with gzip.open(dest, "xb") as f:
                    for row in rows:
                        f.write(canonical(row) + b"\n")
            print(rel, len(rows), "matched")
        check(not updates, stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, help="Root of the pinned PR 54 checkout instead of HTTP")
    parser.add_argument("--out", type=Path, help="New directory for reconstructed pools")
    args = parser.parse_args()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        check(digest((ROOT / name).read_bytes()) == expected, name)
    verify_14b("agieval", 1865)
    verify_14b("bbh", 6511)
    restore(args.inputs, args.out)
