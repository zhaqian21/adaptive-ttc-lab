"""Run an E1–E4 experiment against a Qwen vLLM endpoint and a step scorer."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from statistics import fmean
from time import perf_counter, time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from inference import STRATEGIES, Task, solve
from prepare import write_json


opener = build_opener(ProxyHandler({}))


def request(url, body=None, *, timeout=240):
    req = Request(url) if body is None else Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"{url} HTTP {error.code}: {error.read(600).decode(errors='replace')}") from error


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["category"], []).append(row)

    def metrics(items):
        return {
            "questions": len(items), "correct": sum(row["correct"] for row in items),
            "accuracy": fmean(row["correct"] for row in items),
            "invalid_answers": sum(row["prediction"] is None for row in items),
            **{key: sum(row[key] for row in items) for key in (
                "generator_calls", "input_tokens", "output_tokens", "prm_calls", "prm_input_tokens")}}
    return {
        **metrics(rows), "by_category": {name: metrics(items) for name, items in groups.items()},
        "macro_accuracy": fmean(fmean(row["correct"] for row in items) for items in groups.values()),
    }


@contextmanager
def lock_run(output):
    with (output / ".run.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(args):
    data = args.manifest.read_bytes()
    manifest = json.loads(data)
    selection = [row for row in manifest["questions"] if not args.category or row["category"] in args.category]
    questions = selection[:args.limit]
    if not questions or len({row["id"] for row in questions}) != len(questions):
        raise ValueError("Expected questions with unique IDs")
    gen_url = args.generator_url.rstrip("/")
    prm_url = args.prm_url.rstrip("/")
    models = request(gen_url + "/models")["data"]
    model_id = args.generator_model or models[0]["id"]
    if model_id not in {model["id"] for model in models}:
        raise ValueError(f"Requested generator model is unavailable: {model_id}")
    scorer = request(prm_url + "/health") if args.method != "E1" else None
    if scorer and scorer.get("status") != "ready":
        raise ValueError("Process reward model is unavailable")

    def generate(prompt, seed, max_tokens, temperature):
        response = request(gen_url + "/chat/completions", {
            "model": model_id,
            "messages": [
                {"role": "system", "content": "You solve multiple-choice reasoning problems carefully."},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature, "seed": seed, "top_p": 0.9 if temperature else 1.0,
            "max_tokens": max_tokens,
        })
        return response["choices"][0]["message"]["content"], response["usage"]

    def score(question, steps):
        response = request(prm_url + "/score", {"question": question, "steps": steps})
        return response["step_scores"], response["input_tokens"]

    config = {
        "method": args.method, "outer_k": args.k if args.method in {"E2", "E4"} else 1,
        "seed": args.seed, "max_tokens": args.max_tokens, "search_steps": args.search_steps,
        "fixed_strategy": args.fixed_strategy, "generator": model_id, "scorer": scorer,
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
        "source_url": manifest["source_url"], "source_sha256": manifest["source_sha256"],
        "questions": [row["id"] for row in questions], "code_revision": args.code_revision,
        "workers": args.workers,
    }
    if args.method == "E2":
        config.update(prm_aggregation=args.prm_aggregation, agreement_stop=args.agreement_stop)
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
    with lock_run(args.output):
        run_questions(args, config, questions, generate, score)


def run_questions(args, config, questions, generate, score):
    config_file = args.output / "config.json"
    if args.resume:
        previous = json.loads(config_file.read_text(encoding="utf-8"))
        if args.method == "E2":
            previous.setdefault("prm_aggregation", "mean")
            previous.setdefault("agreement_stop", None)
        for key, value in config.items():
            if key not in {"workers", "code_revision"} and previous.get(key) != value:
                raise ValueError(f"Cannot resume with different {key}")
    else:
        previous = config
        write_json(config_file, config)

    def path_for(task_id):
        name = hashlib.sha256(task_id.encode()).hexdigest()[:20] + ".json"
        return args.output / "questions" / name

    completed = {}
    pending = []
    for item in questions:
        path = path_for(item["id"])
        if args.resume and path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            if (row["task_id"], row["category"], row["gold"]) != (item["id"], item["category"], item["answer"]):
                raise ValueError(f"Invalid checkpoint for {item['id']}")
            completed[item["id"]] = row
        else:
            pending.append(item)

    segments_file = args.output / "runtime-segments.json"
    if segments_file.is_file():
        segments = json.loads(segments_file.read_text(encoding="utf-8"))
    elif args.resume:
        segments = [{"workers": previous.get("workers", 1), "code_revision": previous["code_revision"]}]
    else:
        segments = []
    segments.append({
        "workers": args.workers, "code_revision": args.code_revision,
        "already_complete": len(completed), "started_at_unix": time(),
    })
    write_json(segments_file, segments)
    started = perf_counter()

    def evaluate(item):
        task = Task(item["id"], item["category"], item["question"], tuple(item["options"]),
                    tuple(item.get("evidence", ())))
        began = perf_counter()
        row = solve(task, args.method, args.k, args.seed, args.max_tokens, args.search_steps,
                    generate, score, args.fixed_strategy,
                    prm_aggregation=args.prm_aggregation, agreement_stop=args.agreement_stop)
        calls = [event["usage"] for event in row["events"] if event["kind"] == "generation"]
        scores = [event for event in row["events"] if event["kind"] == "prm"]
        row.update({
            "task_id": task.id, "category": task.category, "gold": item["answer"],
            "correct": row["prediction"] == item["answer"], "seconds": perf_counter() - began,
            "generator_calls": len(calls), "input_tokens": sum(c["prompt_tokens"] for c in calls),
            "output_tokens": sum(c["completion_tokens"] for c in calls),
            "prm_calls": len(scores), "prm_input_tokens": sum(e["input_tokens"] for e in scores),
        })
        return row

    failures = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(evaluate, item): item["id"] for item in pending}
        for future in as_completed(tasks):
            task_id = tasks[future]
            try:
                row = future.result()
            except Exception as error:
                failures[task_id] = str(error)
                print(f"{args.method} {task_id} failed: {error}", flush=True)
                continue
            write_json(path_for(task_id), row)
            completed[task_id] = row
            print(f"{args.method} {task_id} {row['prediction']} {row['correct']} {row['seconds']:.1f}s", flush=True)

    segment_seconds = perf_counter() - started
    segments[-1]["seconds"] = segment_seconds
    segments[-1]["further_completed"] = len(pending) - len(failures)
    write_json(segments_file, segments)
    if failures:
        write_json(args.output / "errors.json", failures)
        raise RuntimeError(f"{len(failures)} questions failed; use --resume to continue")
    (args.output / "errors.json").unlink(missing_ok=True)
    rows = [completed[item["id"]] for item in questions]
    e2_summary = {}
    if args.method == "E2":
        e2_summary = {
            "prm_aggregation": config["prm_aggregation"],
            "agreement_stop": config["agreement_stop"],
            "early_stopped": sum(row.get("early_stopped", False) for row in rows),
        }
    write_json(args.output / "summary.json", {
        **e2_summary,
        **summarize(rows), "method": args.method, "outer_k": config["outer_k"],
        "manifest_sha256": config["manifest_sha256"],
        "elapsed_seconds": time() - config_file.stat().st_mtime if args.resume else segment_seconds,
        "timing_basis": "wall clock since initial run config" if args.resume else "evaluation wall clock",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("E1", "E2", "E3", "E4"), required=True)
    parser.add_argument("--generator-url", default="http://127.0.0.1:18420/v1")
    parser.add_argument("--generator-model")
    parser.add_argument("--prm-url", default="http://127.0.0.1:18423")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--search-steps", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent questions")
    parser.add_argument("--resume", action="store_true", help="Reuse completed questions in the output directory")
    parser.add_argument("--category", action="append")
    parser.add_argument("--fixed-strategy", choices=STRATEGIES)
    parser.add_argument("--prm-aggregation", choices=("mean", "min"), default="mean",
                        help="E2 final trajectory scoring rule")
    parser.add_argument("--agreement-stop", type=int,
                        help="E2 first-round candidate count for unanimous valid-answer early stopping")
    parser.add_argument("--code-revision", help="Record the Git commit of this run")
    args = parser.parse_args()
    if min(args.k, args.max_tokens, args.search_steps, args.workers, args.limit or 1) < 1 or args.limit == 0:
        parser.error("Budgets and question limits must be positive")
    if args.fixed_strategy and args.method not in {"E3", "E4"}:
        parser.error("--fixed-strategy requires E3 or E4")
    if args.method != "E2" and (args.prm_aggregation != "mean" or args.agreement_stop is not None):
        parser.error("--prm-aggregation min and --agreement-stop require E2")
    if args.agreement_stop is not None and not 2 <= args.agreement_stop < args.k:
        parser.error("--agreement-stop must be at least 2 and smaller than --k")
    run(args)


if __name__ == "__main__":
    main()
