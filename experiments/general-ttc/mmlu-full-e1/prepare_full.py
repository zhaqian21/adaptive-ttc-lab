"""Pin the official MMLU-Pro test set and make the complement of PR #45."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from string import ascii_uppercase

import pyarrow.parquet as pq


SOURCE_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
SOURCE_URL = (
    "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/"
    f"{SOURCE_REVISION}/data/test-00000-of-00001.parquet"
)
PARQUET_SHA256 = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
FROZEN_SHA256 = "9246bdbb6f285f89babb74cbefa6cd3f8e443f79bf798130c867ab2d4b509dd0"
LEGACY_SHA256 = "b81c5fcf76501e1f7ad7624045380c745fa3c8f938777c3b91a43df39f2db4eb"
ARCHIVE_COMMIT = "7e3e36afd426de8f74a3e65edf787301e5f80529"


def read_pinned(path, expected, compressed=False):
    data = gzip.decompress(path.read_bytes()) if compressed else path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Pinned source checksum mismatch: {path}")
    return data


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes((json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    tmp.replace(path)


def read_datasets(parquet, legacy, frozen):
    read_pinned(parquet, PARQUET_SHA256)
    official = pq.read_table(parquet, columns=["question_id", "category", "question", "options",
                                                "answer", "answer_index"]).to_pylist()
    full = {r["question_id"]: r for r in official}
    assert len(full) == len(official) == 12032
    for row in official:
        answer, index = row["answer"], row["answer_index"]
        if not 2 <= len(row["options"]) <= 26 or not 0 <= index < len(row["options"]):
            raise ValueError(f"Invalid official option index in {row['question_id']}")
        if answer != ascii_uppercase[index]:
            raise ValueError(f"Official answer label disagrees with index in {row['question_id']}")
    prior_source = json.loads(read_pinned(legacy, LEGACY_SHA256))
    old = {r["id"]: r for r in prior_source}
    frozen = json.loads(read_pinned(frozen, FROZEN_SHA256, compressed=True))["questions"]
    reused = {}
    for question in frozen:
        original = old[question["id"]]
        fields = ("question", "options", "category", "answer")
        if any(original[k] != question[k] for k in fields):
            raise ValueError(f"Frozen question differs from its original source: {question['id']}")
        qid = original["huggingface_question_id"]
        if qid in reused or qid not in full:
            raise ValueError(f"Unexpected official ID for {question['id']}")
        reused[qid] = question
    assert len(reused) == len(frozen) == 1400
    assert set(Counter(r["category"] for r in reused.values()).values()) == {100}
    return full, reused


def task_id(question_id):
    return f"mmlu-pro-{question_id:05d}"


def prepare(parquet, legacy, frozen, output):
    full, reused = read_datasets(parquet, legacy, frozen)
    new = [{**{k: row[k] for k in ("category", "question", "options", "answer")},
            "id": task_id(qid)}
           for qid, row in sorted(full.items()) if qid not in reused]
    assert len(new) == len({r["id"] for r in new}) == 10632
    write_json(output, {
        "source_url": SOURCE_URL, "source_sha256": PARQUET_SHA256, "source_revision": SOURCE_REVISION,
        "excluded_frozen_sha256": FROZEN_SHA256, "excluded_questions": len(reused), "questions": new,
    })
    different = Counter(k for qid, old in reused.items()
                        for k in ("question", "options", "category", "answer") if full[qid][k] != old[k])
    print(f"Official {len(full)}, frozen reuse {len(reused)}, new {len(new)}, raw differences {dict(different)}",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parquet", "legacy", "frozen", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.parquet, args.legacy, args.frozen, args.output)
