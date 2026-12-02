"""Benchmark ReASC batch shapes with the existing confidence kernel."""

from hashlib import sha256
from math import ceil, isfinite
from statistics import median
from time import perf_counter


STOCK = (8192, 16)
PROFILES = (STOCK, (12288, 24), (16384, 32), (24576, 48), (32768, 64), (49152, 96), (65536, 128))
SAMPLE = 384
TAIL = 96
P99_DRIFT = 0.02
MAX_DRIFT = 0.05


def quantiles(ordered, size):
    """Sample throughout the observed completion-length distribution."""
    size = min(size, len(ordered))
    return [ordered[(2*i+1)*len(ordered)//(2*size)] for i in range(size)]


def parity(reference, trial):
    if reference.keys() != trial.keys() or not reference:
        raise ValueError("Benchmark score coverage differs")
    errors = []
    for key, (before, in_tokens, out_tokens) in reference.items():
        after, other_in, other_out = trial[key]
        if (in_tokens, out_tokens) != (other_in, other_out):
            raise ValueError(f"Benchmark position count differs: {key}")
        errors.append(abs(after - before))
    errors.sort()
    return {"max_abs_drift": errors[-1], "p99_abs_drift": errors[ceil(.99*len(errors))-1]}


def is_equivalent(difference):
    return difference["p99_abs_drift"] <= P99_DRIFT and difference["max_abs_drift"] <= MAX_DRIFT


def trial(stock, model, encoded, pad, profile, logit_chunk, *, warmup=False):
    """Use the same padded batches and stock PR #58 score function as production."""
    cuda = stock.torch.cuda
    groups = list(stock.batches(encoded, *profile))
    if not groups:
        raise ValueError("Benchmark needs nonempty archived completions")
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    if warmup:
        list(stock.score_batch(model, groups[len(groups)//2], pad, "cuda", logit_chunk))
    cuda.synchronize()
    start = perf_counter()
    scored = {}
    for group in groups:
        for key, value, input_count, output_count in stock.score_batch(model, group, pad, "cuda", logit_chunk):
            if key in scored or not isfinite(value):
                raise ValueError("Non-finite or duplicate confidence in benchmark")
            scored[key] = (value, input_count, output_count)
    cuda.synchronize()
    seconds = max(perf_counter() - start, 1e-12)
    if len(scored) != len(encoded):
        raise ValueError("Incomplete timing batch")
    tokens = sum(len(prefix) + len(output) - 1 for _, prefix, output in encoded)
    return scored, {
        "seconds": seconds, "tokens_per_second": tokens/seconds, "trajectories_per_second": len(scored)/seconds,
        "forward_tokens": tokens, "trajectories": len(scored), "batches": len(groups),
        "peak_allocated_gib": cuda.max_memory_allocated()/2**30,
        "peak_reserved_gib": cuda.max_memory_reserved()/2**30,
    }


def try_trial(stock, *args, **kwargs):
    try:
        return trial(stock, *args, **kwargs)
    except stock.torch.cuda.OutOfMemoryError:
        pass
    stock.torch.cuda.empty_cache()
    return None


def benchmark(stock, model, pad, representative, stress, logit_chunk):
    start = perf_counter()
    trials = {}
    stock_scores = None
    for profile in PROFILES:
        output = try_trial(stock, model, representative, pad, profile, logit_chunk, warmup=True)
        if output is None:
            if profile == STOCK:
                raise RuntimeError("Original ReASC profile could not score the representative sample")
            trials[profile] = {"screen": "oom"}
            print(f"ReASC profile {profile}: screen OOM", flush=True)
            continue
        scores, measure = output
        if profile == STOCK:
            stock_scores = scores
        stats = parity(stock_scores, scores)
        status = "ok" if is_equivalent(stats) else "score-drift"
        trials[profile] = {"screen": status, "first": measure, "first_score_delta": stats}
        print(f"ReASC profile {profile}: {measure['tokens_per_second']:.0f} token/s, {status}", flush=True)
    eligible = [p for p, value in trials.items() if value["screen"] == "ok"]
    eligible.sort(key=lambda p: trials[p]["first"]["tokens_per_second"], reverse=True)
    stable = []
    stock_tail_result = try_trial(stock, model, stress, pad, STOCK, logit_chunk)
    if stock_tail_result is None:
        raise RuntimeError("Original ReASC profile failed the long-trajectory test")
    stock_tail, stock_tail_measure = stock_tail_result
    for profile in eligible:
        entry = trials[profile]
        repeat = try_trial(stock, model, representative, pad, profile, logit_chunk)
        tail = ((stock_tail, stock_tail_measure) if profile == STOCK
                else try_trial(stock, model, stress, pad, profile, logit_chunk))
        if repeat is None or tail is None:
            entry["verified"] = "oom"
            print(f"ReASC profile {profile}: verification OOM", flush=True)
            continue
        scores, entry["repeat"] = repeat
        stress_scores, entry["long_trajectory"] = tail
        entry["repeat_score_delta"] = parity(stock_scores, scores)
        entry["long_score_delta"] = parity(stock_tail, stress_scores)
        if not is_equivalent(entry["repeat_score_delta"]) or not is_equivalent(entry["long_score_delta"]):
            entry["verified"] = "score-drift"
            print(f"ReASC profile {profile}: verification score drift", flush=True)
            continue
        entry["verified"] = "stable"
        entry["selection_tokens_per_second"] = median(
            [entry["first"]["tokens_per_second"], entry["repeat"]["tokens_per_second"]])
        stable.append(profile)
        print(f"ReASC profile {profile}: stable at {entry['selection_tokens_per_second']:.0f} token/s", flush=True)
    if not stable:
        raise RuntimeError("No tested ReASC profile passed")
    winner = max(stable, key=lambda p: trials[p]["selection_tokens_per_second"])
    selected = {"batch_tokens": winner[0], "batch_sequences": winner[1]}
    return {
        "selected": selected,
        "trials": [{"batch_tokens": p[0], "batch_sequences": p[1], **record} for p, record in trials.items()],
        "representative_sha256": sample_id(representative), "long_trajectories_sha256": sample_id(stress),
        "reference": {"batch_tokens": STOCK[0], "batch_sequences": STOCK[1], "logit_chunk": logit_chunk},
        "tolerance": {"p99_absolute": P99_DRIFT, "max_absolute": MAX_DRIFT},
        "elapsed_seconds": round(perf_counter() - start, 2),
    }


def sample_id(encoded):
    return sha256("\n".join(row["id"] for row, _, _ in encoded).encode()).hexdigest()
