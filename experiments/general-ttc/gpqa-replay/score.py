"""Batch-score each newly generated GPQA trajectory once using the pinned PRMs."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

from pools import load_pools

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import Task
from serve_dprm import DPRMQwen
from serve_prm import STEP_MARKER, STEP_TOKEN, LABEL_TOKENS, VersaPRM


SCORERS = {"versa": VersaPRM, "dprm": DPRMQwen}


def encode(prm, kind, question, steps):
    if kind == "versa":
        question = "\n".join(line.strip() for line in question.splitlines() if line.strip())
        steps = [" ".join(step.split()) for step in steps]
        marker = STEP_TOKEN
    else:
        question = question.strip().replace(STEP_MARKER, "")
        steps = [step.strip().replace(STEP_MARKER, "") for step in steps]
        marker = prm.marker
    text = question + " \n\n" + "".join(step + STEP_MARKER for step in steps)
    ids = prm.tokenizer.encode(text)
    positions = [index for index, token in enumerate(ids) if token == marker]
    if len(ids) > prm.max_context or len(positions) != len(steps):
        raise ValueError(f"Invalid PRM prompt length or markers: {len(ids)} tokens, {len(positions)} markers")
    return ids, positions


@torch.inference_mode()
def run_batch(prm, kind, examples):
    if kind == "versa":
        decoder, weight, bias = prm.decoder, prm.classifier, None
    else:
        base = prm.model.get_base_model()
        decoder = base.model
        head = base.get_output_embeddings()
        weight = head.weight[prm.labels]
        bias = head.bias[prm.labels] if head.bias is not None else None
    longest = max(len(ids) for ids, _ in examples)
    pad = prm.tokenizer.pad_token_id
    if pad is None:
        pad = prm.tokenizer.eos_token_id
    inputs = torch.tensor([ids + [pad] * (longest - len(ids)) for ids, _ in examples], device=prm.device)
    mask = None
    if kind == "versa":
        mask = torch.tensor([[1] * len(ids) + [0] * (longest - len(ids)) for ids, _ in examples], device=prm.device)
    # The causal dPRM decoder cannot see right padding from any scored position.
    hidden = decoder(input_ids=inputs, attention_mask=mask, use_cache=False).last_hidden_state
    indices = torch.tensor([i for i, (_, positions) in enumerate(examples) for _ in positions], device=prm.device)
    offsets = torch.tensor([offset for _, positions in examples for offset in positions], device=prm.device)
    logits = torch.nn.functional.linear(hidden[indices, offsets], weight, bias)
    return [chunk.tolist() for chunk in
            logits.float().softmax(-1)[:, 1].cpu().split([len(pos) for _, pos in examples])]


def score_batch(prm, kind, batch):
    try:
        return run_batch(prm, kind, [encoded for _, encoded in batch])
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(batch) // 2
    print(f"Batch of {len(batch)} exceeded available memory; splitting in two.", flush=True)
    return score_batch(prm, kind, batch[:half]) + score_batch(prm, kind, batch[half:])


def check_prm(prm, kind):
    examples = [
        ("Question: What is 2 + 3?", ["Add 2 and 3.", "The answer is 5."]),
        ("Question: Name the largest planet.", ["Compare the planets of the solar system.", "Jupiter is largest."]),
    ]
    actual = run_batch(prm, kind, [encode(prm, kind, question, steps) for question, steps in examples])
    for (question, steps), batched in zip(examples, actual):
        expected = prm.score(question, steps)["step_scores"]
        torch.testing.assert_close(torch.tensor(batched), torch.tensor(expected), rtol=0, atol=0.006)


def score(args):
    from collections import deque
    rows, provenance = load_pools(args.pool_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{args.scorer}.jsonl"
    manifest = args.output_dir / f"{args.scorer}-metadata.json"
    parameters = {
        "pools_sha256": provenance, "scorer": args.scorer, "max_context": args.max_context,
        "dtype": "bfloat16", "batch_token_budget": args.batch_tokens, "max_batch": args.max_batch,
        "scoring": "right-padded decoder batch, two label logits at each original step marker",
    }
    if args.scorer == "dprm":
        parameters["scoring"] += "; causal attention ignores right padding"
    selected = None
    if args.candidate_selection is not None:
        raw = args.candidate_selection.read_bytes()
        entries = json.loads(raw)
        selected = {tuple(item[k] for k in ("model", "task_id", "cot_id")) for item in entries}
        if not selected or len(selected) != len(entries):
            raise ValueError("Empty or duplicate selection")
        parameters["candidate_selection_sha256"] = sha256(raw).hexdigest()
    existing = set()
    prior = None
    if output.exists():
        prior = json.loads(manifest.read_bytes())
        if any(prior[key] != value for key, value in parameters.items()):
            raise ValueError("Existing scores use different sources or scoring options")
        with output.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                key = tuple(row[k] for k in ("model", "task_id", "cot_id"))
                if key in existing:
                    raise ValueError(f"Duplicate score checkpoint: {key}")
                existing.add(key)

    started = time.monotonic()
    prm = SCORERS[args.scorer](args.models, args.device, args.max_context)
    if prior is not None and prm.manifest != prior["assets"]:
        raise ValueError("Scorer assets changed since the previous run")
    parameters["assets"] = prm.manifest
    check_prm(prm, args.scorer)
    manifest.write_bytes((json.dumps(parameters, indent=2, sort_keys=True) + "\n").encode())
    matched, remaining, blank = set(), [], []
    for row in rows:
        task = Task(row["task_id"], row["category"], row["question"], tuple(row["options"]))
        question = task.prompt()
        for candidate in row["candidates"]:
            cot_id, answer = candidate["cot_id"], candidate["answer"]
            key = (row["model"], row["task_id"], cot_id)
            if selected is not None and key not in selected:
                continue
            matched.add(key)
            if key in existing:
                continue
            steps = list(candidate["steps"])
            if answer:
                steps.append(f"The answer is ({answer}) {task.options[ord(answer) - ord('A')]}.")
            record = {"model": row["model"], "task_id": row["task_id"], "cot_id": cot_id,
                      "scored_step_count": len(steps)}
            if selected is not None:
                data = json.dumps(candidate, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
                record["candidate_sha256"] = sha256(data).hexdigest()
            if steps:
                remaining.append((record, encode(prm, args.scorer, question, steps)))
            else:
                blank.append(record)
    if selected is not None and selected != matched:
        raise ValueError("Selection contains a candidate outside the pool")
    if not existing <= matched:
        raise ValueError("Score checkpoint contains candidates outside the frozen pools")
    queue = deque(sorted(remaining, key=lambda item: len(item[1][0]), reverse=True))
    total = len(queue)
    done = 0
    print(f"{args.scorer} ready, scoring {total} trajectories in batches; {len(blank)} empty.", flush=True)
    with output.open("a", encoding="utf-8", newline="\n") as handle:
        for record in blank:
            handle.write(json.dumps({**record, "step_scores": [], "prm_input_tokens": 0, "prm_calls": 0}) + "\n")
        while queue:
            longest = len(queue[0][1][0])
            count = max(1, min(args.max_batch, args.batch_tokens // longest, len(queue)))
            batch = [queue.popleft() for _ in range(count)]
            for (record, (ids, _)), scores in zip(batch, score_batch(prm, args.scorer, batch)):
                if len(scores) != record["scored_step_count"] or not all(math.isfinite(x) and 0 <= x <= 1 for x in scores):
                    raise ValueError(f"Invalid step scores: {record}")
                handle.write(json.dumps({**record, "step_scores": scores,
                                         "prm_input_tokens": len(ids), "prm_calls": 1},
                                        separators=(",", ":")) + "\n")
            handle.flush()
            done += count
            if done % 250 < count or done == total:
                os.fsync(handle.fileno())
                print(f"{args.scorer} {done}/{total} after {time.monotonic() - started:.1f}s", flush=True)
        os.fsync(handle.fileno())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool-dir", "output-dir", "models"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--candidate-selection", type=Path)
    parser.add_argument("--scorer", choices=SCORERS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-context", type=int, default=12288)
    parser.add_argument("--batch-tokens", type=int, default=32768)
    parser.add_argument("--max-batch", type=int, default=128)
    score(parser.parse_args())
