"""Freeze the original GPQA Diamond questions with stable option order."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from urllib.request import urlopen


URL = "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"
SOURCE_SHA256 = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"
LETTERS = "ABCD"


def prepare(output, local=None):
    if local:
        raw = local.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected GPQA Diamond source file")
    rows = []
    for record in csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline="")):
        qid = record["Record ID"]
        answers = [record["Correct Answer"], *(record[f"Incorrect Answer {i}"] for i in range(1, 4))]
        order = sorted(range(4), key=lambda i: sha256(f"0:{qid}:{i}".encode()).digest())
        rows.append({
            "task_id": qid, "category": record["High-level domain"], "subcategory": record["Subdomain"],
            "question": record["Question"], "options": [answers[i] for i in order],
            "gold": LETTERS[order.index(0)],
        })
    if len(rows) != 198 or len({row["task_id"] for row in rows}) != 198:
        raise ValueError("Unexpected GPQA Diamond question count")
    if any(not row["question"].strip() or any(not answer.strip() for answer in row["options"]) for row in rows):
        raise ValueError("Empty question or answer option")
    manifest = {
        "dataset": "GPQA Diamond", "source_url": URL, "source_sha256": SOURCE_SHA256,
        "source_credit": "Rein et al., GPQA: A Graduate-Level Google-Proof Q&A Benchmark",
        "option_order_seed": 0, "questions": rows,
        "category_counts": dict(Counter(row["category"] for row in rows)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    print(f"Prepared {len(rows)} GPQA Diamond questions. SHA256 {sha256(output.read_bytes()).hexdigest()}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    prepare(args.output, args.csv)
