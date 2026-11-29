"""Generate ten E2 direct candidates with the original prompt and request settings."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import Iteration, Task
from run import request


GENERATORS = {
    "qwen": {"alias": "published-qwen25", "model": "Qwen2.5-7B-Instruct",
             "revision": "a09a35458c702b33eeacc393d103063234e8bc28"},
    "llama": {"alias": "published-llama31", "model": "Llama-3.1-8B-Instruct",
              "revision": "359efdbb8af05b788a4ad4185215c6b8caa9052c"},
}
K = 10
SEED = 0
MAX_TOKENS = 1024
WORKERS = 384


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes((json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n").encode())
    temporary.replace(path)


def chat_generator(url, alias, timeout=240):
    def generate(prompt, seed, max_tokens, temperature):
        result = request(url + "/chat/completions", {
            "model": alias,
            "messages": [
                {"role": "system", "content": "You solve multiple-choice reasoning problems carefully."},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature, "seed": seed, "top_p": 0.9 if temperature else 1.0,
            "max_tokens": max_tokens,
        }, timeout=timeout)
        choice = result["choices"][0]
        return choice["message"]["content"] or "", {**result["usage"], "finish_reason": choice["finish_reason"]}

    return generate


def sample_candidate(task, index, seed, max_tokens, generate):
    iteration = Iteration(task, generate, None, seed, max_tokens, 2, None)
    trajectory = iteration.finish()
    event, = iteration.events
    usage = event["usage"]
    return {
        "cot_id": index, "seed": seed, "answer": trajectory.answer, "steps": list(trajectory.steps),
        "text": event["text"], "finish_reason": usage["finish_reason"],
        "generation_input_tokens": usage["prompt_tokens"],
        "generation_output_tokens": usage["completion_tokens"],
    }


def run(model, manifest_path, output, url, workers):
    manifest_bytes = manifest_path.read_bytes()
    questions = json.loads(manifest_bytes)["questions"]
    if len(questions) != 198 or len({row["task_id"] for row in questions}) != 198:
        raise ValueError("Expected the frozen 198-question GPQA manifest")
    generator = GENERATORS[model]
    config = {
        "model": model, **generator, "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "k": K, "seed": SEED, "max_tokens": MAX_TOKENS,
        "temperature": 0.7, "top_p": 0.9,
    }
    checkpoint = output / model
    checkpoint.mkdir(parents=True, exist_ok=True)
    config_path = checkpoint / "config.json"
    if config_path.exists() and json.loads(config_path.read_bytes()) != config:
        raise ValueError("Existing candidates use different generator settings")
    batch_history_path = checkpoint / "client-workers.json"
    history = json.loads(batch_history_path.read_bytes()) if batch_history_path.exists() else []
    if not history or history[-1] != workers:
        history.append(workers)
        write_json(batch_history_path, history)
    if generator["alias"] not in {entry["id"] for entry in request(url + "/models")["data"]}:
        raise ValueError(f"Generator {generator['alias']} is unavailable")
    write_json(config_path, config)

    generate = chat_generator(url, generator["alias"])

    def generate_candidate(row, index):
        task_id = row["task_id"]
        directory = checkpoint / sha256(task_id.encode()).hexdigest()[:24]
        directory.mkdir(exist_ok=True)
        archive = directory / f"{index:02d}.json"
        seed_text = f"{SEED}:{task_id}:direct:{index}".encode()
        seed = int.from_bytes(sha256(seed_text).digest()[:4], "big") % (2**31)
        if archive.exists():
            candidate = json.loads(archive.read_bytes())
            if (candidate["cot_id"], candidate["seed"]) != (index, seed):
                raise ValueError(f"Unexpected candidate checkpoint: {task_id} {index}")
        else:
            task = Task(task_id, row["category"], row["question"], tuple(row["options"]))
            candidate = sample_candidate(task, index, seed, MAX_TOKENS, generate)
            write_json(archive, candidate)
        return task_id, index, candidate

    started = time.monotonic()
    complete = {row["task_id"]: [None] * K for row in questions}
    amount = len(questions) * K
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [executor.submit(generate_candidate, row, index)
                for row in questions for index in range(K)]
        for done, job in enumerate(as_completed(jobs), start=1):
            task_id, index, candidate = job.result()
            complete[task_id][index] = candidate
            if done % 100 == 0 or done == amount:
                print(f"{model} {done}/{amount} candidates after {time.monotonic() - started:.1f}s", flush=True)
    pool = output / f"{model}-pool.jsonl.gz"
    temporary = pool.with_suffix(".tmp")
    with temporary.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as writer:
        for row in questions:
            replay_row = {"model": model, **row, "candidates": complete[row["task_id"]]}
            writer.write((json.dumps(replay_row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    temporary.replace(pool)
    write_json(output / f"{model}-generation.json", {
        **config, "client_workers_history": history, "pool_sha256": sha256(pool.read_bytes()).hexdigest(),
        "generation_requests": len(questions) * K,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=GENERATORS, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generator-url", default="http://127.0.0.1:19520/v1")
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    run(args.model, args.manifest, args.output_dir, args.generator_url.rstrip("/"), args.workers)
