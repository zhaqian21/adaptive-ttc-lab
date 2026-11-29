"""Verify and load the two matched, freshly generated GPQA pools."""
import gzip
from hashlib import sha256
import json


def load_pools(directory):
    rows, provenance = [], {}
    shared = None
    for model in ("qwen", "llama"):
        source = directory / f"{model}-pool.jsonl.gz"
        config = json.loads((directory / f"{model}-generation.json").read_bytes())
        if config["pool_sha256"] != sha256(source.read_bytes()).hexdigest():
            raise ValueError(f"Generated pool checksum mismatch: {model}")
        with gzip.open(source, "rt", encoding="utf-8") as handle:
            pool = list(map(json.loads, handle))
        ids = [(r["task_id"], r["question"], r["options"], r["gold"]) for r in pool]
        if (
            len(ids) != 198 or len({item[0] for item in ids}) != 198
            or any(r["model"] != model or [x["cot_id"] for x in r["candidates"]] != list(range(10)) for r in pool)
            or (shared is not None and ids != shared)
        ):
            raise ValueError(f"Generated pools use different question or candidate order: {model}")
        shared = ids
        rows.extend(pool)
        provenance[model] = config["pool_sha256"]
    return rows, provenance
