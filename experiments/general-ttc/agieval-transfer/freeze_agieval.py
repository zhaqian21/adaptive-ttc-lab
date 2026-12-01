"""Freeze the original release's English non-mathematical AGIEval questions."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
from string import ascii_uppercase
from unicodedata import normalize


REVISION = "84ab72d94318290aad2e4ec820d535a95a1f7552"
DATA = {
    "sat-en": (206, "bdb241a8392a3fc5b74cdc1bdc8b26d1d9a8962f"),
    "lsat-ar": (230, "73fc038a82ac00add8fa04b682da198ca240d8e2"),
    "lsat-lr": (510, "53439675365d7c96d1422d77e591e4c9b3ec3ec6"),
    "lsat-rc": (269, "d915fcec66b332c9c669ec01f2144ab1e625fbdc"),
    "logiqa-en": (651, "899be252ddc80e9f2c3252d8f0667915fdb67bd8"),
}
MMLU_SHA = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"


def canonical(text):
    return tuple(re.findall(r"[^\W_]+", normalize("NFKC", text).casefold()))


def shingles(words, n=5):
    return {words[i:i + n] for i in range(len(words) - n + 1)}


def prepare(source, mmlu, output):
    import pyarrow.parquet as pq

    if sha256(mmlu.read_bytes()).hexdigest() != MMLU_SHA:
        raise ValueError("MMLU-Pro dataset revision differs")
    prior = pq.read_table(mmlu, columns=["question_id", "question", "options"]).to_pylist()
    stems, search = defaultdict(list), defaultdict(list)
    gramsets = {}
    for row in prior:
        words = canonical(row["question"])
        stems[words].append(row)
        grams = shingles(words)
        key = row["question_id"]
        gramsets[key] = grams
        for gram in grams:
            search[gram].append(key)

    frozen, excluded, seen, counts = [], [], set(), {}
    for task, (count, oid) in DATA.items():
        raw = (source / f"{task}.jsonl").read_bytes()
        if sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != oid:
            raise ValueError(f"Different AGIEval release file: {task}")
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(records) != count:
            raise ValueError(f"Unexpected task size: {task}")
        counts[task] = 0
        for i, row in enumerate(records):
            qid = f"agieval-{task}-{i:04d}"
            passage, question, options, gold = (row[key] for key in ("passage", "question", "options", "label"))
            labels = ascii_uppercase[:len(options)]
            choices = [re.sub(rf"^\s*\({label}\)\s*", "", text) for label, text in zip(labels, options)]
            if not passage or not question or len(choices) not in (4, 5) or gold not in labels:
                raise ValueError(f"Invalid single-choice question: {qid}")
            complete = f"{passage.strip()}\n\n{question.strip()}"
            words = canonical(complete)
            short = canonical(question)
            normalized_choices = {canonical(text) for text in choices}
            signature = (words, tuple(sorted(normalized_choices)))
            if signature in seen:
                excluded.append({"id": qid, "method": "duplicate-agieval"})
                continue
            seen.add(signature)
            exact = [r["question_id"] for r in stems.get(words, ())]
            exact.extend(r["question_id"] for r in stems.get(short, ())
                         if len(normalized_choices.intersection(map(canonical, r["options"]))) >= 2)
            grams = shingles(words)
            neighbors = {key for gram in grams for key in search.get(gram, ())}
            near = [key for key in neighbors if len(grams & gramsets[key]) >= 6
                    and len(grams & gramsets[key]) >= 0.80 * len(grams | gramsets[key])]
            if exact or near:
                excluded.append({"id": qid, "method": "exact" if exact else "near-five-gram",
                                 "mmlu_question_ids": sorted(set(exact or near))})
                continue
            counts[task] += 1
            frozen.append({"id": qid, "category": task, "question": complete, "options": choices, "answer": gold})
    info = {
        "dataset": "AGIEval v1.1", "revision": REVISION, "source_files": DATA,
        "mmlu_pro_parquet_sha256": MMLU_SHA, "original_count": sum(n for n, _ in DATA.values()),
        "counts": counts, "excluded": excluded, "questions": len(frozen),
        "deduplication": "normalized full text, exact stem with >=2 shared choices, full text word-5-gram Jaccard >=0.80",
    }
    output.mkdir(parents=True, exist_ok=True)
    data = (json.dumps({"metadata": info, "questions": frozen}, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    (output / "questions.json.gz").write_bytes(gzip.compress(data, mtime=0))
    info["manifest_sha256"] = sha256(data).hexdigest()
    (output / "manifest.json").write_bytes((json.dumps(info, indent=2) + "\n").encode())
    print(json.dumps({k: info[k] for k in ("original_count", "counts", "questions", "manifest_sha256")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "mmlu", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    options = parser.parse_args()
    prepare(options.source, options.mmlu, options.output)
