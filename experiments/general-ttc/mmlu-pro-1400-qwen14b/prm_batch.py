"""Batch the historical PRM decoder and verify it against individual requests."""

from statistics import fmean
from time import perf_counter

import torch

from serve_prm import STEP_MARKER, STEP_TOKEN


PROFILES = ((8192, 16), (16384, 32), (32768, 64))
MAX_SCORE_ERROR = 0.025
MEAN_SCORE_ERROR = 0.0025
MIN_SPEEDUP = 1.15


def encode_steps(scorer, kind, question, steps):
    if kind == "versa":
        question = "\n".join(line.strip() for line in question.splitlines() if line.strip())
        steps = [" ".join(step.split()) for step in steps]
        marker = STEP_TOKEN
    else:
        question = question.strip().replace(STEP_MARKER, "")
        steps = [step.strip().replace(STEP_MARKER, "") for step in steps]
        marker = scorer.marker
    text = question + " \n\n" + "".join(step + STEP_MARKER for step in steps)
    ids = scorer.tokenizer.encode(text)
    positions = [index for index, token in enumerate(ids) if token == marker]
    if len(ids) > scorer.max_context or len(positions) != len(steps):
        raise ValueError(f"Invalid PRM context: {len(ids)} tokens, {len(positions)} markers for {len(steps)} steps")
    return ids, positions


@torch.inference_mode()
def forward_batch(scorer, kind, examples):
    if kind == "versa":
        decoder, weight, bias = scorer.decoder, scorer.classifier, None
    else:
        base = scorer.model.get_base_model()
        decoder = base.model
        head = base.get_output_embeddings()
        weight = head.weight[scorer.labels]
        bias = head.bias[scorer.labels] if head.bias is not None else None
    width = max(len(ids) for ids, _ in examples)
    pad = scorer.tokenizer.pad_token_id
    if pad is None:
        pad = scorer.tokenizer.eos_token_id
    device = scorer.device
    inputs = torch.tensor([ids + [pad] * (width - len(ids)) for ids, _ in examples], device=device)
    mask = None
    if kind == "versa":
        mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in examples], device=device)
    # Valid dPRM positions cannot attend to right padding under causal attention.
    hidden = decoder(input_ids=inputs, attention_mask=mask, use_cache=False).last_hidden_state
    indices = torch.tensor([i for i, (_, positions) in enumerate(examples) for _ in positions], device=device)
    offsets = torch.tensor([offset for _, positions in examples for offset in positions], device=device)
    logits = torch.nn.functional.linear(hidden[indices, offsets], weight, bias)
    return [chunk.tolist() for chunk in
            logits.float().softmax(-1)[:, 1].cpu().split([len(pos) for _, pos in examples])]


def safe_forward(scorer, kind, examples):
    try:
        return forward_batch(scorer, kind, examples)
    except torch.cuda.OutOfMemoryError:
        if len(examples) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(examples) // 2
    return safe_forward(scorer, kind, examples[:half]) + safe_forward(scorer, kind, examples[half:])


def batch_scores(scorer, kind, examples, budget, max_sequences, *, allow_split=True):
    """Score length-sorted chunks and restore the canonical candidate order."""
    pending = sorted(((index, item) for index, item in enumerate(examples) if item), key=lambda pair: -len(pair[1][0]))
    scores = [{"step_scores": [], "input_tokens": 0} for _ in examples]
    forward = safe_forward if allow_split else forward_batch
    start = 0
    while start < len(pending):
        longest = len(pending[start][1][0])
        count = max(1, min(max_sequences, budget // longest))
        batch = pending[start:start + count]
        values = forward(scorer, kind, [item for _, item in batch])
        for (index, (ids, _)), steps in zip(batch, values):
            scores[index] = {"step_scores": steps, "input_tokens": len(ids)}
        start += len(batch)
    return scores


def tune(scorer, kind, samples):
    encoded = [encode_steps(scorer, kind, question, steps) for question, steps in samples]
    # Warm both paths with the same representative input before timing.
    scorer.score(*samples[0])
    forward_batch(scorer, kind, encoded[:2])
    start = perf_counter()
    reference = [scorer.score(question, steps) for question, steps in samples]
    sequential = len(samples) / (perf_counter() - start)
    measurements = []
    for budget, max_sequences in PROFILES:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            batch_scores(scorer, kind, encoded[:8], budget, max_sequences, allow_split=False)
            start = perf_counter()
            results = batch_scores(scorer, kind, encoded, budget, max_sequences, allow_split=False)
            throughput = len(samples) / (perf_counter() - start)
        except torch.cuda.OutOfMemoryError:
            measurements.append({"budget": budget, "max_sequences": max_sequences, "oom": True})
            continue
        if any(a["input_tokens"] != b["input_tokens"] or len(a["step_scores"]) != len(b["step_scores"])
               for a, b in zip(reference, results)):
            measurements.append({"budget": budget, "max_sequences": max_sequences, "accepted": False,
                                 "reason": "tokenization or step count differs"})
            continue
        errors = [abs(a - b) for left, right in zip(reference, results)
                  for a, b in zip(left["step_scores"], right["step_scores"])]
        max_error, mean_error = max(errors), fmean(errors)
        measurements.append({
            "budget": budget, "max_sequences": max_sequences, "candidates_per_second": throughput,
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
            "max_abs_score_error": max_error, "mean_abs_score_error": mean_error,
            "accepted": max_error <= MAX_SCORE_ERROR and mean_error <= MEAN_SCORE_ERROR
                         and throughput >= MIN_SPEEDUP * sequential,
        })
    torch.cuda.empty_cache()
    chosen = max((r for r in measurements if r.get("accepted")),
                 key=lambda r: r["candidates_per_second"], default=None)
    return {"samples": len(samples), "sequential_per_second": sequential, "profiles": measurements, "chosen": chosen}
