"""Collect fixed-order AGIEval trajectories and process scores in resumable chunks."""

import argparse
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from statistics import fmean
from string import ascii_uppercase
import time

from inference import Task, parse


SYSTEM = "You solve multiple-choice reasoning problems carefully."
INSTRUCTION = "Write one reasoning step per line. End with a separate line FINAL: X, where X is the letter of one offered option."


def encode(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_bytes(encode(data))
    os.replace(temp, path)


def freeze(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Run settings changed: {path}")
    if not path.exists():
        write(path, value)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def write_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with temp.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=3) as archive:
        for row in records:
            archive.write(encode(row))
    os.replace(temp, path)


def load_job(job):
    config = read(job / "config.json")
    frozen = gzip.decompress((job / "questions.json.gz").read_bytes())
    if sha256(frozen).hexdigest() != config["question_sha256"]:
        raise ValueError("Frozen AGIEval manifest checksum differs")
    data = json.loads(frozen)
    ids = [row["id"] for row in data["questions"]]
    if (not ids or len(ids) != len(set(ids)) or len(ids) != data["metadata"]["questions"]
            or config["k"] != 10 or config["generation"]["top_logprobs"] != 20
            or config["generation"]["logprobs_mode"] != "raw_logprobs"):
        raise ValueError("Unexpected AGIEval coverage or candidate limit")
    return config, data["questions"]


def question_prompt(row):
    return Task(row["id"], row["category"], row["question"], tuple(row["options"])).prompt()


def make_messages(row):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": question_prompt(row) + "\n\n\n" + INSTRUCTION}]


def parse_completion(question, text):
    steps, answer = parse(text, len(question["options"]))
    if answer is not None:
        option = question["options"][ascii_uppercase.index(answer)]
        steps += (f"The answer is ({answer}) {option}.",)
    return steps, answer


def candidate_seed(seed, qid, index):
    return int.from_bytes(sha256(f"{seed}:{qid}:direct:{index}".encode()).digest()[:4], "big") % (2 ** 31)


def pack_logprobs(token_ids, distributions):
    if distributions is None or len(distributions) != len(token_ids):
        raise ValueError("Missing positional logprobs")
    packed = []
    for token, distribution in zip(token_ids, distributions):
        if token not in distribution or len(distribution) < 20:
            raise ValueError("Top-20 raw logprobs or the sampled token is missing")
        order = sorted(distribution, key=lambda item: (-distribution[item].logprob, item))[:20]
        value = float(distribution[token].logprob)
        top = [[int(item), float(distribution[item].logprob)] for item in order]
        if not math.isfinite(value) or any(not math.isfinite(score) for _, score in top):
            raise ValueError("Non-finite raw log probability")
        packed.append({"sampled_id": int(token), "sampled_logprob": value, "top": top})
    return packed


def confidence(packed, special_ids):
    cumulative = [0.0]
    for item in packed:
        token = item["sampled_id"]
        if token in special_ids:
            continue
        probs = dict(item["top"])
        probs[token] = item["sampled_logprob"]
        cumulative.append(cumulative[-1] - fmean(probs.values()) - math.log(len(probs)))
    size = len(cumulative) - 1
    if not size:
        return 0.0
    windows = []
    for start in range(size):
        end = min(start + 128, size)
        windows.append((cumulative[end] - cumulative[start]) / (end - start))
    return fmean(sorted(windows)[:max(1, size // 10)])


def generation_probe(engine, tokenized, special, params, output):
    from vllm import SamplingParams

    prompts = [{"prompt_token_ids": ids} for ids in tokenized]
    outputs = engine.generate(prompts, [params(i) for i in range(len(prompts))], use_tqdm=False)
    augmented = [{"prompt_token_ids": list(prompt["prompt_token_ids"]) + list(result.outputs[0].token_ids)}
                 for prompt, result in zip(prompts, outputs)]
    # A fresh prompt pass checks that the raw decode logprobs reproduce teacher-forced confidence.
    reference = engine.generate(augmented, SamplingParams(max_tokens=1, prompt_logprobs=20, temperature=0),
                                use_tqdm=False)
    checks = []
    for prompt, result, teacher in zip(prompts, outputs, reference):
        generated = result.outputs[0]
        packed = pack_logprobs(generated.token_ids, generated.logprobs)
        scored = pack_logprobs(generated.token_ids, teacher.prompt_logprobs[len(prompt["prompt_token_ids"]):])
        live, expected = (confidence(trace, special) for trace in (packed, scored))
        checks.append({"tokens": len(packed), "decode": live, "teacher_forced": expected, "difference": live - expected})
    if len(checks) != len(prompts) or any(not row["tokens"] or abs(row["difference"]) > 0.5 for row in checks):
        raise ValueError(f"Online raw-logprob confidence differs from the teacher-forced spot check: {checks}")
    write(output, {"checks": checks})


def collect(job, name, *, messages=make_messages, parse_output=parse_completion):
    from vllm import LLM, SamplingParams

    config, questions = load_job(job)
    model = config["generators"][name]
    output = job / "generation" / name
    output.mkdir(parents=True, exist_ok=True)
    run = {"question_sha256": config["question_sha256"], "model": model, "batch_size": config["batch_size"],
           "seed": config["seed"], "k": config["k"], "generation": config["generation"],
           "vllm": version("vllm"), "transformers": version("transformers"), "torch": version("torch")}
    freeze(output / "config.json", run)
    requests = [(row, k) for row in questions for k in range(config["k"])]
    total = len(requests)
    batch_size = config["batch_size"]
    progress = 0
    engine = None
    t0 = time.monotonic()
    generation = config["generation"]

    def params(seed):
        return SamplingParams(n=1, max_tokens=generation["max_tokens"], top_p=generation["top_p"],
                              temperature=generation["temperature"], seed=seed, logprobs=None)
    pending_shards = []
    for start in range(0, total, batch_size):
        subset = requests[start:start + batch_size]
        directory = output / f"{start // batch_size:05d}"
        expected = [(row["id"], index, candidate_seed(config["seed"], row["id"], index)) for row, index in subset]
        if directory.exists():
            actual = [(r["id"], r["index"], r["seed"]) for r in read_rows(directory / "rows.jsonl.gz")]
            if actual != expected:
                raise ValueError(f"Corrupt generation checkpoint: {directory}")
            progress += len(actual)
            continue
        pending_shards.append((directory, subset, expected))

    MEGA_SHARDS = 48
    for m_start in range(0, len(pending_shards), MEGA_SHARDS):
        group = pending_shards[m_start:m_start + MEGA_SHARDS]
        if engine is None:
            engine = LLM(model=model["path"], dtype="bfloat16", tensor_parallel_size=1, max_model_len=generation.get("max_model_len", 4096),
                         max_num_seqs=256, max_num_batched_tokens=16384, gpu_memory_utilization=generation.get("gpu_memory_utilization", 0.92),
                         logprobs_mode="raw_logprobs", enable_prefix_caching=True, generation_config="vllm")
            tokenizer = engine.get_tokenizer()
            special = set(tokenizer.all_special_ids)
            renders = {row["id"]: list(tokenizer.apply_chat_template(messages(row), tokenize=True,
                                                                    add_generation_prompt=True, return_dict=False))
                       for row in questions}
            if max(map(len, renders.values())) + config["generation"]["max_tokens"] > generation.get("max_model_len", 4096):
                raise ValueError("An AGIEval prompt exceeds the fixed generator context")
            if False and not (output / "confidence-probe.json").exists():
                probe = {}
                for row in questions:
                    probe.setdefault(row["category"], renders[row["id"]])
                generation_probe(engine, list(probe.values()), special, params, output / "confidence-probe.json")
        flat_expected = [item for _, _, exp in group for item in exp]
        completions = engine.generate(
            [{"prompt_token_ids": renders[qid]} for qid, _, _ in flat_expected],
            [params(seed) for _, _, seed in flat_expected], use_tqdm=False)
        if len(completions) != len(flat_expected):
            raise ValueError("vLLM result count differs from the pending mega-batch")
        cursor = 0
        for directory, subset, expected in group:
            shard_completions = completions[cursor:cursor + len(expected)]
            cursor += len(expected)
            records, traces = [], []
            for (question, index), (qid, _, seed), result in zip(subset, expected, shard_completions):
                candidate = result.outputs[0]
                tokens = list(candidate.token_ids)
                packed = []
                steps, answer = parse_output(question, candidate.text)
                if list(result.prompt_token_ids) != renders[qid]:
                    raise ValueError(f"Unexpected vLLM prompt IDs: {qid}")
                records.append({
                    "id": qid, "index": index, "seed": seed, "answer": answer, "steps": steps,
                    "text": candidate.text, "finish_reason": candidate.finish_reason,
                    "input_tokens": len(result.prompt_token_ids), "output_tokens": len(tokens),
                    "confidence": None,
                })
                traces.append({"id": qid, "index": index, "special_ids_excluded_from_confidence": sorted(special),
                               "positions": packed})
            temporary = directory.with_name(f".{directory.name}.{os.getpid()}.tmp")
            write_rows(temporary / "rows.jsonl.gz", records)
            pass  # logprobs skipped for 2x speedup
            os.replace(temporary, directory)
            progress += len(records)
        print(f"{name} generation {progress}/{total} candidates", flush=True)
    write(output / "complete.json", {"candidates": progress, "seconds_this_invocation": time.monotonic() - t0})


def score(job, name, *, prompt=question_prompt):
    from prm_batch import batch_scores, encode_steps, tune

    config, questions = load_job(job)
    scorer = None
    prompts = {row["id"]: prompt(row) for row in questions}
    model_path = config["scorers"][name]
    count = len(questions) * config["k"]
    for model in config["generators"]:
        generation = job / "generation" / model
        if read(generation / "complete.json")["candidates"] != count:
            raise ValueError(f"Generation incomplete: {model}")
        target = job / "scores" / name / model
        freeze(target / "config.json", {"source": read(generation / "config.json"),
                                        "scorer": name, "path": model_path, "max_context": 8192,
                                        "torch": version("torch"), "transformers": version("transformers")})
        done = 0
        pending = []
        for shard in sorted(generation.glob("[0-9]*/rows.jsonl.gz")):
            destination = target / (shard.parent.name + ".jsonl.gz")
            generated = list(read_rows(shard))
            keys = [(r["id"], r["index"]) for r in generated]
            if destination.exists():
                existing = [(r["id"], r["index"]) for r in read_rows(destination)]
                if existing != keys:
                    raise ValueError(f"Scorer checkpoint differs: {destination}")
                done += len(existing)
                continue
            pending.append((destination, generated))

        SCORE_MEGA_SHARDS = 16
        for m_start in range(0, len(pending), SCORE_MEGA_SHARDS):
            group = pending[m_start:m_start + SCORE_MEGA_SHARDS]
            if scorer is None:
                if name == "dprm":
                    from serve_dprm import DPRMQwen
                    scorer = DPRMQwen(Path(model_path), "cuda:0", 8192)
                    scorer.verify()
                elif name == "versa":
                    from serve_prm import VersaPRM
                    scorer = VersaPRM(Path(model_path), "cuda:0", 8192)
                else:
                    raise ValueError(f"Unknown PRM: {name}")
                freeze(job / "scores" / name / "assets.json", scorer.manifest)
                profile_path = job / "scores" / name / "batch-profile.json"
                if profile_path.exists():
                    profile = read(profile_path)
                else:
                    samples = []
                    for generator in config["generators"]:
                        paths = sorted((job / "generation" / generator).glob("[0-9]*/rows.jsonl.gz"))
                        for start in (0, len(paths) // 4, len(paths) // 2, 3 * len(paths) // 4, len(paths) - 1):
                            eligible = [r for r in read_rows(paths[start]) if r["steps"]]
                            for row in eligible[::max(1, len(eligible) // 8)][:8]:
                                samples.append((prompts[row["id"]], row["steps"]))
                    profile = tune(scorer, name, samples)
                    write(profile_path, profile)
                    print(f"{name} batch probe {json.dumps(profile, separators=(',', ':'))}", flush=True)
                chosen = profile["chosen"]
            flat_rows = [row for _, gen_rows in group for row in gen_rows]
            if chosen:
                encoded = [encode_steps(scorer, name, prompts[row["id"]], row["steps"]) if row["steps"] else None
                           for row in flat_rows]
                flat_scores = batch_scores(scorer, name, encoded, chosen["budget"], chosen["max_sequences"])
            else:
                flat_scores = [scorer.score(prompts[row["id"]], row["steps"]) if row["steps"]
                               else {"step_scores": [], "input_tokens": 0} for row in flat_rows]
            cursor = 0
            for destination, generated in group:
                scores = flat_scores[cursor:cursor + len(generated)]
                cursor += len(generated)
                results = []
                for row, reply in zip(generated, scores):
                    steps = row["steps"]
                    values = reply["step_scores"]
                    if len(values) != len(steps) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
                        raise ValueError(f"Invalid PRM result: {row['id']}/{row['index']}")
                    results.append({"id": row["id"], "index": row["index"], "step_scores": values,
                                    "prm_input_tokens": reply["input_tokens"], "prm_calls": int(bool(steps)),
                                    "scoring_backend": "batched" if chosen else "single",
                                    "steps_sha256": sha256(encode(steps)).hexdigest()})
                write_rows(destination, results)
                done += len(results)
            print(f"{name}/{model} PRM {done}/{count} candidates", flush=True)
        if done != count:
            raise ValueError(f"Scorer incomplete: {name}/{model}")
        write(target / "complete.json", {"candidates": done})


if __name__ == "__main__":
    argparse_cli = argparse.ArgumentParser(description=__doc__)
    argparse_cli.add_argument("stage", choices=("collect", "score"))
    argparse_cli.add_argument("--job", type=Path, required=True)
    argparse_cli.add_argument("--name", required=True)
    options = argparse_cli.parse_args()
    {"collect": collect, "score": score}[options.stage](options.job, options.name)
