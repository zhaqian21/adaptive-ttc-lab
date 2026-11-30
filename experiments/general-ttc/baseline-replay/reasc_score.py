"""Teacher-force archived completions and reconstruct the author's ReASC confidence."""

import argparse
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import sqlite3
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from reasc_inputs import AUTHOR_COMMIT, BASE_COMMIT, read_jsonl, write_json, write_jsonl


TOP_LOGPROBS = 20
WINDOW = 128
REVISIONS = {"qwen": "a09a35458c702b33eeacc393d103063234e8bc28",
             "llama": "359efdbb8af05b788a4ad4185215c6b8caa9052c"}


def lower_window_confidence(values):
    if not values:
        return 0.0
    prefix = [0.0]
    for value in values:
        prefix.append(prefix[-1] + value)
    means = []
    for start in range(len(values)):
        end = min(start + WINDOW, len(values))
        means.append((prefix[end] - prefix[start]) / (end - start))
    count = max(1, len(means) // 10)
    return fsum(sorted(means)[:count]) / count


def token_confidences(logits, selected):
    """The archived generator token is included alongside the 20 highest logprobs."""
    logits = logits.float()
    top, indices = logits.topk(TOP_LOGPROBS, dim=-1)
    absent = ~indices.eq(selected[:, None]).any(dim=-1)
    chosen = logits.gather(1, selected[:, None]).squeeze(1)
    count = TOP_LOGPROBS + absent.float()
    mean_logit = (top.sum(dim=-1) + torch.where(absent, chosen, 0.0)) / count
    return torch.logsumexp(logits, dim=-1) - mean_logit - count.log()


@torch.inference_mode()
def score_batch(model, batch, pad, device, logit_chunk):
    width = max(len(prefix) + len(response) - 1 for _, prefix, response in batch)
    # Right padding cannot be attended to from a real position under causal attention.
    sequences = [prefix + response[:-1] + [pad] * (width - len(prefix) - len(response) + 1)
                 for _, prefix, response in batch]
    hidden = model.model(input_ids=torch.tensor(sequences, device=device), use_cache=False).last_hidden_state
    states = torch.cat([hidden[i, len(prefix) - 1:len(prefix) - 1 + len(response)]
                        for i, (_, prefix, response) in enumerate(batch)])
    labels = torch.tensor([token for _, _, response in batch for token in response], device=device)
    confidence = torch.cat([
        token_confidences(model.lm_head(states[start:start + logit_chunk]), labels[start:start + logit_chunk])
        for start in range(0, len(labels), logit_chunk)
    ]).tolist()
    cursor = 0
    for row, prefix, response in batch:
        size = len(response)
        yield row["id"], lower_window_confidence(confidence[cursor:cursor + size]), len(prefix), size
        cursor += size


def batches(encoded, token_budget, sequence_budget):
    current = []
    for entry in sorted(encoded, key=lambda x: len(x[1]) + len(x[2])):
        width = len(entry[1]) + len(entry[2]) - 1
        if current and (len(current) >= sequence_budget or (len(current) + 1) * width > token_budget):
            yield current
            current = []
        current.append(entry)
    if current:
        yield current


def tokenize_records(tokenizer, records):
    prompt_cache = {}
    for row in records:
        question = row["chat"][1]["content"]
        if question not in prompt_cache:
            prompt_cache[question] = tokenizer.apply_chat_template(row["chat"], tokenize=True,
                                                                    add_generation_prompt=True,
                                                                    return_dict=False)
        prefix = prompt_cache[question]
        if len(prefix) != row["generation_input_tokens"]:
            raise ValueError(f"Prompt token count mismatch for {row['id']}: {len(prefix)} != {row['generation_input_tokens']}")
        yield row, prefix, tokenizer.encode(row["text"], add_special_tokens=False)


def run(args):
    source = args.inputs / f"input-{args.model}.jsonl.gz"
    manifest = json.loads((args.inputs / "inputs.json").read_bytes())
    digest = sha256(source.read_bytes()).hexdigest()
    if manifest["source_commit"] != BASE_COMMIT or digest != manifest["sha256"][source.name]:
        raise ValueError(f"Unexpected input archive {source}")
    records = read_jsonl(source)
    if len({row["id"] for row in records}) != len(records) or len(records) != manifest["candidate_counts"][args.model]:
        raise ValueError("Input candidates are incomplete or have duplicate identities")
    if args.limit is not None:
        records = records[:args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if args.check_tokenization:
        encoded = list(tokenize_records(tokenizer, records))
        mismatches = sum(len(response) != row["generation_output_tokens"] for row, _, response in encoded)
        print(f"{args.model} checked {len(encoded)} prefixes, {mismatches} output lengths differ after retokenization.")
        return
    metadata = {
        "model": args.model, "revision": REVISIONS[args.model], "source_sha256": digest,
        "source_commit": BASE_COMMIT, "author_commit": AUTHOR_COMMIT, "limit": args.limit,
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(), "dtype": "bfloat16", "attention": "sdpa",
        "confidence_window": WINDOW, "top_logprobs": TOP_LOGPROBS,
        "padded_batch_tokens": args.batch_tokens, "max_batch_sequences": args.batch_sequences,
        "logit_chunk": args.logit_chunk,
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(output / f"{args.model}.sqlite3")
    params = output / f"{args.model}-params.json"
    if params.exists() and json.loads(params.read_bytes()) != metadata:
        raise ValueError("Checkpoint was created with different confidence settings")
    write_json(params, metadata)
    database.execute("CREATE TABLE IF NOT EXISTS scores (id TEXT PRIMARY KEY, confidence REAL, prompt INT, output INT)")
    saved = dict((row[0], row[1:]) for row in database.execute("SELECT * FROM scores"))
    encoded = list(tokenize_records(tokenizer, (row for row in records if row["id"] not in saved)))
    pending = [entry for entry in encoded if entry[2]]
    empty = [(row["id"], 0.0, len(prefix), 0) for row, prefix, response in encoded if not response]
    with database:
        database.executemany("INSERT INTO scores VALUES (?, ?, ?, ?)", empty)
    print(f"{args.model} {len(saved) + len(empty)}/{len(records)} done, loading {len(pending)} pending", flush=True)
    started = time.monotonic()
    if pending:
        model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True,
                                                     dtype=torch.bfloat16, attn_implementation="sdpa")
        expected_type = "qwen2" if args.model == "qwen" else "llama"
        if model.config.model_type != expected_type:
            raise ValueError(f"Wrong architecture: {model.config.model_type}")
        model = model.eval().cuda()
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        total = len(saved) + len(empty)
        next_log = total + 200
        for batch in batches(pending, args.batch_tokens, args.batch_sequences):
            scored = list(score_batch(model, batch, pad, "cuda", args.logit_chunk))
            if not all(isfinite(confidence) for _, confidence, _, _ in scored):
                raise ValueError("Non-finite confidence")
            with database:
                database.executemany("INSERT INTO scores VALUES (?, ?, ?, ?)", scored)
            total += len(scored)
            if total >= next_log or total == len(records):
                print(f"{args.model} {total}/{len(records)} unique completions in {time.monotonic()-started:.1f}s", flush=True)
                next_log = total + 200
    saved = dict((row[0], row[1:]) for row in database.execute("SELECT * FROM scores"))
    database.close()
    if set(saved) != {row["id"] for row in records}:
        raise ValueError("Confidence checkpoint coverage differs from input")
    result = output / f"confidence-{args.model}.jsonl.gz"
    write_jsonl(result, ({"id": row["id"], "confidence": saved[row["id"]][0],
                          "prompt_tokens": saved[row["id"]][1], "completion_tokens": saved[row["id"]][2]}
                         for row in records))
    write_json(output / f"confidence-{args.model}.json", {
        **metadata, "candidates": len(records), "raw_prompt_tokens": sum(x[1] for x in saved.values()),
        "retokenized_completion_tokens": sum(x[2] for x in saved.values()),
        "completion_token_count_mismatches": sum(saved[row["id"]][2] != row["generation_output_tokens"] for row in records),
        "sha256": sha256(result.read_bytes()).hexdigest(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=REVISIONS, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-tokens", type=int, default=8192)
    parser.add_argument("--batch-sequences", type=int, default=16)
    parser.add_argument("--logit-chunk", type=int, default=384)
    parser.add_argument("--check-tokenization", action="store_true", help="Audit local tokenization without GPU work")
    run(parser.parse_args())
