"""Regenerate only the GPQA candidates still truncated after the 8,192-token repair."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from compare_repair import KEY_FIELDS, load_replacements, write_jsonl
from repair import (BASELINE_COMMIT, GENERATORS, Task, chat_generator, checkpoint, dispatch,
                    read_attempt, request, sample_candidate, write_json)


CAP = 16384
EXPECTED = {"qwen": 1, "llama": 92}


def extension_targets(baseline, previous):
    rows, previous_candidates, _, _ = load_replacements(baseline, previous)
    targets = {model: [] for model in EXPECTED}
    for row in rows:
        for original in row["candidates"]:
            key = row["model"], row["task_id"], original["cot_id"]
            candidate = previous_candidates.get(key)
            if candidate is not None:
                row["candidates"][original["cot_id"]] = candidate
                if candidate["finish_reason"] == "length":
                    targets[row["model"]].append((row, candidate))
    if {model: len(group) for model, group in targets.items()} != EXPECTED:
        raise ValueError("Expected exactly the 93 candidates still truncated after 8,192 tokens")
    return rows, targets


def generate(model, targets, checkpoints, url, engine_log, max_seqs):
    alias = GENERATORS[model]["alias"]
    if alias not in {entry["id"] for entry in request(url + "/models")["data"]}:
        raise ValueError(f"Generator {alias} is unavailable")
    sizes = re.findall(r"GPU KV cache size: ([\d,]+) tokens", engine_log.read_text(encoding="utf-8"))
    if not sizes:
        raise ValueError("vLLM did not report its KV cache capacity")
    capacity = int(sizes[-1].replace(",", ""))
    max_prompt = max(c["generation_input_tokens"] for _, c in targets)
    # Reserve capacity for all concurrent requests to reach the token ceiling together.
    workers = min(max_seqs, len(targets), int(capacity * 0.92) // (CAP + max_prompt))
    if workers < 1:
        raise ValueError("The KV cache cannot admit one request with this output limit")
    pending = [item for item in targets if not checkpoint(checkpoints, *item, CAP).exists()]
    completion = chat_generator(url, alias, timeout=3600)

    def regenerate(item):
        row, prior = item
        path = checkpoint(checkpoints, row, prior, CAP)
        task = Task(row["task_id"], row["category"], row["question"], tuple(row["options"]))
        candidate = sample_candidate(task, prior["cot_id"], prior["seed"], CAP, completion)
        if candidate["generation_input_tokens"] != prior["generation_input_tokens"]:
            raise ValueError("Generation prompt token count changed")
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, candidate)

    print(f"{model}: {len(pending)}/{len(targets)} pending, concurrency {workers}, "
          f"KV capacity {capacity:,} tokens", flush=True)
    metrics = url.rsplit("/v1", 1)[0] + "/metrics"
    stats = dispatch(pending, regenerate, metrics, workers, workers)
    candidates = [read_attempt(checkpoints, *item, CAP) for item in targets]
    truncated = sum(c["finish_reason"] == "length" for c in candidates)
    write_json(checkpoints / f"{model}-profile.json", {
        "model": model, "max_tokens": CAP, "max_num_seqs": max_seqs, "kv_capacity_tokens": capacity,
        "maximum_prompt_tokens": max_prompt, "worker_limit": workers, "truncated": truncated, **stats,
    })
    print(f"{model}: {len(candidates)} complete, {truncated} still truncated", flush=True)


def merge(rows, targets, baseline, checkpoints, output):
    output.mkdir(parents=True, exist_ok=True)
    selection, attempts = [], []
    for model, group in targets.items():
        for row, prior in group:
            candidate = read_attempt(checkpoints, row, prior, CAP)
            row["candidates"][prior["cot_id"]] = candidate
            identity = dict(zip(KEY_FIELDS, (model, row["task_id"], prior["cot_id"])))
            selection.append(identity)
            attempts.append({**identity, "seed": prior["seed"], "max_tokens": CAP, "candidate": candidate})
        path = output / f"{model}-pool.jsonl.gz"
        write_jsonl(path, (r for r in rows if r["model"] == model))
        meta = json.loads((baseline / f"{model}-generation.json").read_bytes())
        meta["replacement_source"] = BASELINE_COMMIT
        meta["replacement_output_caps"] = [4096, 8192, CAP]
        meta["pool_sha256"] = sha256(path.read_bytes()).hexdigest()
        write_json(output / f"{model}-generation.json", meta)
    write_json(output / "selection.json", selection)
    write_jsonl(output / "extension-attempts.jsonl.gz", attempts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--model", choices=EXPECTED, required=True)
    gen.add_argument("--generator-url", default="http://127.0.0.1:19520/v1")
    gen.add_argument("--engine-log", type=Path, required=True)
    gen.add_argument("--max-num-seqs", type=int, required=True)
    combine = sub.add_parser("merge")
    combine.add_argument("--output", type=Path, required=True)
    for command in (gen, combine):
        command.add_argument("--baseline", type=Path, required=True)
        command.add_argument("--previous", type=Path, required=True)
        command.add_argument("--checkpoints", type=Path, required=True)
    args = parser.parse_args()
    rows, targets = extension_targets(args.baseline, args.previous)
    if args.command == "generate":
        generate(args.model, targets[args.model], args.checkpoints,
                 args.generator_url.rstrip("/"), args.engine_log, args.max_num_seqs)
    else:
        merge(rows, targets, args.baseline, args.checkpoints, args.output)
