"""Regenerate only truncated GPQA candidates and merge their final attempts."""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from urllib.request import build_opener, ProxyHandler

from generate import GENERATORS, chat_generator, sample_candidate, write_json
from pools import load_pools

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import Task
from run import request


BASELINE_COMMIT = "2bb68c7ea3fb3529edca7472d50ba6c567100b90"
BASELINE_POOLS = {
    "qwen": "effa033ece520010252333c271f6d1b3d06fc59e079a3ed58e06623959b883a1",
    "llama": "9ea1ef8e11b8b9846ddffb0670f1aab952394e657b11e9029deaefdcd02ebd31",
}
TARGET_COUNTS = {"qwen": 20, "llama": 422}
CAPS = (4096, 8192)
METRICS = ("num_requests_running", "kv_cache_usage_perc", "num_preemptions_total")
opener = build_opener(ProxyHandler({}))


def repair_targets(baseline):
    rows, hashes = load_pools(baseline)
    if hashes != BASELINE_POOLS:
        raise ValueError("Use the original GPQA candidate pools from PR #52")
    targets = {model: [] for model in TARGET_COUNTS}
    for row in rows:
        for candidate in row["candidates"]:
            if candidate["finish_reason"] == "length":
                if candidate["generation_output_tokens"] != 1024:
                    raise ValueError("Unexpected original output budget")
                targets[row["model"]].append((row, candidate))
    if {m: len(rows) for m, rows in targets.items()} != TARGET_COUNTS:
        raise ValueError("Unexpected set of truncated candidates")
    return rows, targets


def checkpoint(output, row, original, cap):
    digest = sha256(row["task_id"].encode()).hexdigest()[:24]
    return output / row["model"] / digest / f"{original['cot_id']:02d}-{cap}.json"


def get_metrics(endpoint):
    try:
        with opener.open(endpoint, timeout=3) as source:
            lines = source.read().decode().splitlines()
    except OSError:
        return {}
    stats = {}
    for line in lines:
        for name in METRICS:
            metric = f"vllm:{name}"
            if line.startswith((metric + "{", metric + " ")):
                stats[name] = float(line.rsplit(" ", 1)[-1])
    return stats


def dispatch(jobs, work, endpoint, initial, maximum):
    queue = deque(jobs)
    if not queue:
        return {"requests": 0}
    started = time.monotonic()
    state = get_metrics(endpoint)
    previous = int(state.get("num_preemptions_total", 0))
    first_preemptions = previous
    peak_running, peak_inflight, peak_kv = 0, 0, 0.0
    active = {}
    target, finished, last_raise = min(initial, len(queue)), 0, 0
    history = [target]
    next_probe = 0.0
    kv = 0.0
    with ThreadPoolExecutor(max_workers=maximum) as pool:
        while queue or active:
            now = time.monotonic()
            if now >= next_probe:
                state = get_metrics(endpoint)
                next_probe = now + 3
                if state:
                    kv = state.get("kv_cache_usage_perc", 0)
                    peak_kv = max(peak_kv, kv)
                    peak_running = max(peak_running, int(state.get("num_requests_running", 0)))
                    preemptions = int(state.get("num_preemptions_total", previous))
                    if preemptions > previous or kv >= 0.88:
                        target = max(min(initial, 32), int(target * 0.75))
                        last_raise = finished
                    elif kv <= 0.65 and finished >= last_raise + 16 and queue:
                        target = min(maximum, target + 32, len(queue) + len(active))
                        last_raise = finished
                    previous = preemptions
                    if history[-1] != target:
                        history.append(target)

            if kv < 0.78 or not active:
                while queue and len(active) < target:
                    item = queue.popleft()
                    active[pool.submit(work, item)] = item
                peak_inflight = max(peak_inflight, len(active))
            completed, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
            for future in completed:
                future.result()
                del active[future]
                finished += 1
                if finished % 25 == 0 or finished == len(jobs):
                    print(f"{finished}/{len(jobs)} requests, active {len(active)}, target {target}, "
                          f"KV {kv:.1%}, after {time.monotonic() - started:.1f}s", flush=True)
    state = get_metrics(endpoint)
    return {
        "requests": len(jobs), "peak_inflight": peak_inflight, "peak_running_sampled": peak_running,
        "peak_kv_sampled": peak_kv, "targets": history,
        "preemptions": int(state.get("num_preemptions_total", previous)) - first_preemptions,
        "seconds": round(time.monotonic() - started, 2),
    }


def generate_replacements(model, baseline, output, url, initial, maximum):
    _, targets = repair_targets(baseline)
    alias = GENERATORS[model]["alias"]
    if alias not in {entry["id"] for entry in request(url + "/models")["data"]}:
        raise ValueError(f"Generator {alias} is unavailable")
    generator = chat_generator(url, alias, timeout=1800)
    metrics = url.rsplit("/v1", 1)[0] + "/metrics"

    def regenerate(item):
        row, original = item
        path = checkpoint(output, row, original, cap)
        task = Task(row["task_id"], row["category"], row["question"], tuple(row["options"]))
        candidate = sample_candidate(task, original["cot_id"], original["seed"], cap, generator)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, candidate)

    remaining = targets[model]
    profiles = []
    for cap in CAPS:
        print(f"{model}: {len(remaining)} candidates at max_tokens={cap}", flush=True)
        pending = [item for item in remaining if not checkpoint(output, *item, cap).exists()]
        stats = dispatch(pending, regenerate, metrics, initial, maximum)
        profiles.append({"max_tokens": cap, "candidate_count": len(remaining), **stats})
        remaining = [item for item in remaining if read_attempt(output, *item, cap)["finish_reason"] == "length"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"{model}-profile.json", profiles)
    print(f"{model}: {len(remaining)} candidates still truncated after both attempts", flush=True)


def read_attempt(output, row, original, cap):
    attempt = json.loads(checkpoint(output, row, original, cap).read_bytes())
    if any(attempt[key] != original[key] for key in ("cot_id", "seed")) or not 0 <= attempt["generation_output_tokens"] <= cap:
        raise ValueError(f"Unexpected regenerated candidate for {row['model']} {row['task_id']}")
    return attempt


def merge(baseline, checkpoints, output):
    rows, _ = repair_targets(baseline)
    output.mkdir(parents=True, exist_ok=True)
    selection = []
    changes = []
    for model in TARGET_COUNTS:
        path = output / f"{model}-pool.jsonl.gz"
        with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as handle:
            for row in (r for r in rows if r["model"] == model):
                for index, original in enumerate(row["candidates"]):
                    if original["finish_reason"] != "length":
                        continue
                    attempts = []
                    for cap in CAPS:
                        result = read_attempt(checkpoints, row, original, cap)
                        attempts.append({"max_tokens": cap, "candidate": result})
                        if result["finish_reason"] != "length":
                            break
                    row["candidates"][index] = attempts[-1]["candidate"]
                    identity = {"model": model, "task_id": row["task_id"], "cot_id": original["cot_id"]}
                    selection.append(identity)
                    changes.append({**identity, "seed": original["seed"], "attempts": attempts})
                handle.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        config = json.loads((baseline / f"{model}-generation.json").read_bytes())
        config["pool_sha256"] = sha256(path.read_bytes()).hexdigest()
        config["replacement_source"] = BASELINE_COMMIT
        config["replacement_output_caps"] = list(CAPS)
        write_json(output / f"{model}-generation.json", config)
    write_json(output / "selection.json", selection)
    with (output / "replacement-attempts.jsonl.gz").open("wb") as raw, \
         gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as handle:
        for row in changes:
            handle.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--model", choices=GENERATORS, required=True)
    gen.add_argument("--generator-url", default="http://127.0.0.1:19520/v1")
    gen.add_argument("--initial-workers", type=int, default=128)
    gen.add_argument("--max-workers", type=int, default=384)
    join = sub.add_parser("merge")
    join.add_argument("--checkpoints", type=Path, required=True)
    for command in (gen, join):
        command.add_argument("--baseline", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        if not 1 <= args.initial_workers <= args.max_workers:
            parser.error("Require 1 <= initial workers <= max workers")
        generate_replacements(args.model, args.baseline, args.output,
                              args.generator_url.rstrip("/"), args.initial_workers, args.max_workers)
    else:
        merge(args.baseline, args.checkpoints, args.output)
