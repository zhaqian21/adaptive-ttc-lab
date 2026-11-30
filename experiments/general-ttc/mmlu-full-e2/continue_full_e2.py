"""Complete the fixed-K=10, minimum-step E2 ablation using existing prefixes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict
import fcntl
import gzip
import json
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from string import ascii_uppercase
from time import perf_counter, sleep


BASELINE = "573e3dfe0687162fb190138f9134eecb00a48494"
BASELINE_INDEX = "c2601ffdc743c78e9c5c0631cecc1d8dcf66e37486cd070833c84fd5cca838a3"
COUNTS = {"qwen-dprm": 5102, "llama-dprm": 3212, "qwen-versa": 5143, "llama-versa": 3243}
COST = ("generator_calls", "input_tokens", "output_tokens", "prm_calls", "prm_input_tokens")
TOKENS = ("input_tokens", "output_tokens", "prm_input_tokens")
WORKERS = 96


def checkpoint(directory, qid):
    return directory / (sha256(qid.encode()).hexdigest()[:20] + ".json")


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Pinned input checksum mismatch: {path}")
    return data


def write_json(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_bytes())


def rng(qid, index):
    return int.from_bytes(sha256(f"0:{qid}:direct:{index}".encode()).digest()[:4], "big") % (2**31)


def raw_folder(project, prior, pair, historical):
    if not historical:
        return prior / "runs" / pair
    if pair == "qwen-dprm":
        return project / "e2-online-ablation/full/stop5-min"
    return project / "e2-transfer/full" / pair / "stop5-min"


def prepare(base):
    project, e1, prior = (base / path for path in (
        "general-ttc", "mmlu-pro-full-e1-20261129", "mmlu-pro-full-e2-20261130"))
    framework = project / "e2-online-publication/experiments/general-ttc"
    sys.path[:0] = [str(framework), str(prior), str(e1)]
    from run_full_e2 import BUDGET, FRAMEWORK_FILES, HISTORICAL_SHA, PAIRS
    from combine_full import align_legacy
    from prepare_full import PARQUET_SHA256, pq

    for name, digest in FRAMEWORK_FILES.items():
        checked(framework / name, digest)
    paths = {True: project / "mmlu-pro-1400.json", False: e1 / "inputs/mmlu-pro-new.json"}
    settings = {True: HISTORICAL_SHA, False: "b45d8a90ffff1f0842dc69a4a1a2755b97f12adeca899f51ce96883b5e39043d"}
    manifests = {key: {row["id"]: row for row in json.loads(checked(path, settings[key]))["questions"]}
                 for key, path in paths.items()}
    assert [len(manifests[key]) for key in (True, False)] == [1400, 10632]
    parquet = e1 / "inputs/mmlu-pro-test.parquet"
    checked(parquet, PARQUET_SHA256)
    official = {r["question_id"]: r for r in pq.read_table(parquet).to_pylist()}
    assert len(official) == 12032
    archive = prior / "results"
    index = {name: digest for digest, name in (
        line.split() for line in checked(archive / "SHA256SUMS", BASELINE_INDEX).decode().splitlines())}
    summary = json.loads(checked(archive / "summary.json", index["summary.json"]))
    expected = {row["pair"]: row for row in summary["overall"] if row["cohort"] == "combined-12032"}
    plans = {}
    for pair, generator, scorer in PAIRS:
        path = f"runs/{pair}/predictions.jsonl.gz"
        rows = [json.loads(line) for line in gzip.decompress(checked(archive / path, index[path])).splitlines()]
        if [r["question_id"] for r in rows] != sorted(official):
            raise ValueError(f"Unexpected coverage: {pair}")
        configs = {old: read_json(raw_folder(project, prior, pair, old) / "config.json") for old in (True, False)}
        for old, config in configs.items():
            valid = all(config[k] == v for k, v in BUDGET.items())
            if not valid or config["manifest_sha256"] != settings[old] or config["questions"] != list(manifests[old]):
                raise ValueError(f"Original settings differ for {pair}, historical={old}")
        if any(configs[True][k] != configs[False][k] for k in ("generator", "scorer")):
            raise ValueError(f"Model configuration differs between cohorts for {pair}")
        pending, reused = [], []
        for row in rows:
            old = row["origin"] == "reused-online"
            task = manifests[old][row["task_id"]]
            question = official[row["question_id"]]
            mapping = align_legacy(task, question) if old else dict(zip(ascii_uppercase, ascii_uppercase))
            assert row["gold"] == question["answer"]
            assert task["answer"] == (row["legacy_gold"] if old else row["gold"])
            assert row["category"] == task["category"]
            if row["early_stopped"]:
                pending.append((row, task, mapping, checkpoint(raw_folder(project, prior, pair, old) / "questions",
                                                                row["task_id"])))
            else:
                reused.append(row)
        assert len(pending) == expected[pair]["early_stopped"] == COUNTS[pair]
        assert len(reused) + len(pending) == 12032
        assert sum(r["correct"] for r in rows) == expected[pair]["correct"]
        assert all(sum(r[k] for r in rows) == expected[pair][k] for k in COST)
        for row, _, _, source in pending:
            if not source.is_file():
                raise ValueError(f"Missing saved prefix for {pair} {row['task_id']}")
        print(f"{pair}: {len(pending)} early-stop prefixes, {len(reused)} existing disagreements", flush=True)
        plans[pair] = (generator, scorer, configs[False], pending, reused, expected[pair])
    return project, prior, framework, plans


def replay_prefix(context):
    from archive_full_e2 import compact
    from inference import Task, parse

    baseline, item, labels, source = context
    data = source.read_bytes()
    raw = json.loads(data)
    original = compact(raw)
    assert raw["early_stopped"] and raw["prm_calls"] == 0
    assert raw["task_id"] == item["id"] == baseline["task_id"]
    assert raw["gold"] == item["answer"] and labels[raw["prediction"]] == baseline["prediction"]
    assert all(raw[k] == baseline[k] for k in COST)
    assert all(c["answer"] == raw["prediction"] and not c["step_scores"] for c in raw["candidates"])
    for candidate, event in zip(raw["candidates"], raw["events"]):
        steps, answer = parse(event["text"], len(item["options"]))
        assert tuple(candidate["steps"]) == steps and candidate["answer"] == answer
    if baseline["origin"] == "new":
        assert original["candidates"] == baseline["candidates"]
    task = Task(item["id"], item["category"], item["question"], tuple(item["options"]), tuple(item.get("evidence", ())))
    return task, raw, sha256(data).hexdigest()


def continue_question(context, generated_dir, completed_dir, generate, score_steps):
    from inference import Iteration, Trajectory

    baseline, item, labels, _ = context
    qid = item["id"]
    final = checkpoint(completed_dir, qid)
    state_path = checkpoint(generated_dir, qid)
    task, raw, source_digest = replay_prefix(context)
    if final.is_file():
        existing = read_json(final)
        assert existing["source_sha256"] == source_digest and existing["task_id"] == qid
        return existing
    began = perf_counter()
    state = read_json(state_path) if state_path.exists() else {
        "task_id": qid, "source_sha256": source_digest, "generated": [], "scored": [],
    }
    assert state["source_sha256"] == source_digest and state["task_id"] == qid

    def iteration(index):
        return Iteration(task, generate, score_steps, rng(qid, index), 1024, 2, None)

    for index in range(5 + len(state["generated"]), 10):
        run = iteration(index)
        candidate = run.finish()
        event, = run.events
        assert event["seed"] == rng(qid, index) and 0 <= event["usage"]["completion_tokens"] <= 1024
        state["generated"].append({"candidate": asdict(candidate), "event": event})
        write_json(state_path, state)

    source_candidates = raw["candidates"] + [entry["candidate"] for entry in state["generated"]]
    source_events = raw["events"] + [entry["event"] for entry in state["generated"]]
    assert len(source_candidates) == len(source_events) == 10
    for index in range(len(state["scored"]), 10):
        candidate = source_candidates[index]
        run = iteration(index)
        graded = run.score(Trajectory(tuple(candidate["steps"]), candidate["answer"]), "final")
        state["scored"].append({"scores": graded.step_scores, "called": bool(run.events),
                                "tokens": run.events[0]["input_tokens"] if run.events else 0})
        write_json(state_path, state)

    compact_candidates = []
    for index, (candidate, event, grading) in enumerate(zip(source_candidates, source_events, state["scored"])):
        usage = event["usage"]
        scores = grading["scores"]
        compact_candidates.append({
            "index": index, "seed": event["seed"], "answer": labels.get(candidate["answer"]),
            "step_scores": scores, "score": min(scores) if scores else None,
            "input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
            "prm_calls": int(grading["called"]), "prm_input_tokens": grading["tokens"],
        })
    selected = max(range(10), key=lambda i: (
        bool(compact_candidates[i]["answer"]),
        compact_candidates[i]["score"] if compact_candidates[i]["score"] is not None else -1.0,
    ))
    prediction = compact_candidates[selected]["answer"]
    result = {
        "task_id": qid, "question_id": baseline["question_id"], "category": baseline["category"],
        "origin": baseline["origin"], "gold": baseline["gold"], "prediction": prediction,
        "correct": prediction == baseline["gold"], "baseline_prediction": baseline["prediction"],
        "baseline_correct": baseline["correct"], "baseline_early_stopped": True,
        "selected": selected, "candidates": compact_candidates, "generator_calls": 10,
        **{k: sum(c[k] for c in compact_candidates) for k in COST[1:]},
        "source_sha256": source_digest, "seconds_this_segment": perf_counter() - began,
    }
    write_json(final, result)
    return result


def reuse(row):
    keys = ("task_id", "question_id", "category", "origin", "gold", "prediction", "correct", "selected", *COST)
    return {**{k: row[k] for k in keys}, "baseline_prediction": row["prediction"],
            "baseline_correct": row["correct"], "baseline_early_stopped": False}


def run_pair(job, pair, plan, services, workers):
    from run import request

    generator, scorer, expected, early, reused, baseline = plan
    output = job / "runs" / pair
    archive = job / "results"
    archive.mkdir(exist_ok=True)
    generated_dir, checkpoints = output / "partial", output / "completed"
    for directory in (generated_dir, checkpoints):
        directory.mkdir(parents=True, exist_ok=True)
    summary_path = archive / f"{pair}-summary.json"
    if summary_path.is_file():
        result = read_json(summary_path)
        assert result["questions"] == 12032 and result["continued_questions"] == len(early)
        return result
    segments_path = output / "segments.json"
    segments = read_json(segments_path) if segments_path.is_file() else []
    for attempt in range(1, 4):
        services.stage(f"Loading {pair}, attempt {attempt}")
        services.scorer(scorer)
        model_id = services.generator(generator)
        live = services.ready_scorer(scorer)
        if live != expected["scorer"] or model_id != expected["generator"]:
            raise ValueError(f"Live generator or scorer is different for {pair}")
        version = request(services.generator_url.rsplit("/v1", 1)[0] + "/version")
        if version["version"] != "0.33.0":
            raise ValueError(f"Different vLLM version for {pair}: {version}")
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,pci.bus_id,memory.total,driver_version",
                                       "--format=csv,noheader"], text=True).strip()
        write_json(archive / f"{pair}-environment.json", {
            "generator": model_id, "generator_flags": services.cmdline(services.pid_of(job / "generator.pid"))[2:],
            "scorer": live, "version": version, "gpu": gpu, "workers": workers,
            "seed": 0, "temperature": 0.7, "top_p": 0.9, "max_tokens": 1024, "aggregation": "min",
        })

        def generate(prompt, seed, max_tokens, temperature):
            response = request(services.generator_url + "/chat/completions", {
                "model": model_id, "messages": [
                    {"role": "system", "content": "You solve multiple-choice reasoning problems carefully."},
                    {"role": "user", "content": prompt}],
                "temperature": temperature, "seed": seed, "top_p": 0.9 if temperature else 1.0,
                "max_tokens": max_tokens,
            })
            return response["choices"][0]["message"]["content"], response["usage"]

        def score_steps(question, steps):
            response = request(services.scorer_url + "/score", {"question": question, "steps": steps})
            return response["step_scores"], response["input_tokens"]

        done = len(list(checkpoints.glob("*.json")))
        pending = [context for context in early if not checkpoint(checkpoints, context[1]["id"]).is_file()]
        services.stage(f"Running {pair}: {done}/{len(early)} prefixes completed at concurrency {workers}")
        began = perf_counter()
        failures = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            active = {pool.submit(continue_question, context, generated_dir, checkpoints, generate, score_steps):
                      context[1]["id"] for context in pending}
            for future in as_completed(active):
                qid = active[future]
                try:
                    future.result()
                except (OSError, RuntimeError) as error:
                    failures[qid] = str(error)
                    if len(failures) <= 3:
                        services.log(f"{pair} {qid}: {error}")
                else:
                    done += 1
                    if done % 50 == 0 or done <= 5 or done == len(early):
                        services.log(f"{pair} completed {done}/{len(early)} prefixes")
        segments.append({"seconds": perf_counter() - began, "attempt": attempt, "pending": len(pending),
                         "failed": len(failures), "completed": done})
        write_json(segments_path, segments)
        if not failures:
            break
        write_json(output / "errors.json", failures)
        services.log(f"{pair}: {len(failures)} failed; retrying from candidate checkpoints")
        sleep(5)
    else:
        raise RuntimeError(f"{pair}: unfinished after three attempts; see {output / 'errors.json'}")
    (output / "errors.json").unlink(missing_ok=True)
    repaired = []
    for context in early:
        _, original, digest = replay_prefix(context)
        row = read_json(checkpoint(checkpoints, original["task_id"]))
        assert row["source_sha256"] == digest and row["task_id"] == original["task_id"]
        assert [c["seed"] for c in row["candidates"]] == [rng(row["task_id"], i) for i in range(10)]
        assert row["prm_calls"] == sum(c["prm_calls"] for c in row["candidates"])
        assert all(c["prm_calls"] for c in row["candidates"][:5])
        repaired.append(row)
    rows = sorted(repaired + [reuse(r) for r in reused], key=lambda r: r["question_id"])
    assert len({r["question_id"] for r in rows}) == len(rows) == 12032
    totals = {k: sum(r[k] for r in rows) for k in (*COST, "correct")}
    assert totals["generator_calls"] == 120320
    assert totals["generator_calls"] - baseline["generator_calls"] == 5 * len(early)
    assert totals["prm_calls"] - baseline["prm_calls"] == sum(r["prm_calls"] for r in repaired)
    flips = Counter((r["baseline_correct"], r["correct"]) for r in rows)
    result = {
        "pair": pair, "questions": len(rows), "continued_questions": len(early), "reused_disagreements": len(reused),
        "baseline_correct": baseline["correct"], "fixed_correct": totals["correct"],
        "baseline_total_tokens": baseline["total_tokens"], "fixed_total_tokens": sum(totals[k] for k in TOKENS),
        "baseline_prm_calls": baseline["prm_calls"], "fixed_prm_calls": totals["prm_calls"],
        "new_generation_calls": 5 * len(early), "new_prm_calls": totals["prm_calls"] - baseline["prm_calls"],
        "empty_unscored_candidates": 10 * len(early) - sum(r["prm_calls"] for r in repaired),
        "wrong_to_correct": flips[False, True], "correct_to_wrong": flips[True, False],
        "continuation_seconds": round(sum(s["seconds"] for s in segments), 2),
        **{f"additional_{k}": totals[k] - baseline[k] for k in TOKENS},
    }
    path = archive / f"{pair}.jsonl.gz"
    with path.with_suffix(".tmp").open("wb") as handle:
        with gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as stream:
            for row in rows:
                stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    path.with_suffix(".tmp").replace(path)
    write_json(summary_path, result)
    services.log(f"{pair} verified: {result['fixed_correct']}/12032, baseline {baseline['correct']}/12032")
    return result


def finalize(job, summaries):
    output = job / "results"
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summaries[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    lines = [
        "# MMLU-Pro 全量 E2 五条一致早停消融", "",
        "对照 [PR #59](https://github.com/zhaqian21/adaptive-ttc-lab/pull/59) 的四组 12,032 题结果。"
        "每题保留原始候选和种子。分歧题直接复用十条候选的原选优和统计。",
        "原早停题保留前五条文本，以原题号和候选索引生成第 6–10 条，给完整候选池补打最低步分。"
        "原始评分器只对有步骤或有效答案的轨迹发送请求。旧题保持原选项顺序生成和评分，落表映射到官方选项。",
        "补跑耗时只统计本次新增计算的墙钟时间。固定十条的总 token 和 PRM 次数合并历史记录与增量统计。", "",
        "| 模型组合 | 五条早停正确率 | 固定十条正确率 | 变化（百分点） | 总 token | PRM 调用 | 补跑题数 | 补跑秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        n = row["questions"]
        lines.append(f"| {row['pair']} | {row['baseline_correct']/n:.2%} | {row['fixed_correct']/n:.2%} | "
                     f"{100*(row['fixed_correct']-row['baseline_correct'])/n:+.2f} | {row['fixed_total_tokens']:,} | "
                     f"{row['fixed_prm_calls']:,} | {row['continued_questions']:,} | {row['continuation_seconds']:.1f} |")
    lines.extend(["", "逐题文件保存官方题号、选答、正确性和开销。补跑题另存十条候选的种子和步分，"
                  "沿用的原分歧候选见 PR #59 与 PR #46、#47。", "",
                  "复现需要原冻结题单与原始检查点。沿用 AutoDL 已部署环境，执行本目录的补跑脚本，"
                  "传入项目根目录和专用输出目录。重复执行会读取已完成的候选和逐题检查点。", ""])
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    names = sorted(p for p in output.iterdir() if p.name != "SHA256SUMS")
    (output / "SHA256SUMS").write_text(
        "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in names), encoding="utf-8")


def run(args):
    job = args.output.resolve()
    job.mkdir(parents=True, exist_ok=True)
    with (job / "queue.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        project, prior, framework, plans = prepare(args.base.resolve())
        if args.plan:
            for _, _, _, early, _, _ in plans.values():
                replay_prefix(early[0])
                replay_prefix(next(c for c in early if c[0]["origin"] == "reused-online"))
            return
        from run_full_e2 import module
        services = module(project / "extension-mmlu-pro/run_matrix.py", "continuation_services")
        services.queue, services.source = job, framework
        for name, source in (("serve_dprm.py", framework / "serve_dprm.py"),
                             ("dprm-deps", project / "e2-transfer/dprm-deps")):
            link = job / name
            if not link.exists():
                link.symlink_to(source)
            assert link.resolve() == source.resolve()
        shutil.copyfile(project / "e2-transfer/dprm-deps.exit", job / "dprm-deps.exit")
        for name in ("generator.pid", "scorer.pid"):
            if not (job / name).exists():
                services.write(job / name, "0\n")

        def stop_generator():
            services.stop(job / "generator.pid", 18420, lambda command: "serve" in command and "18420" in command
                          and any(str(path) in command for _, path in services.models.values()), group=True)

        def stop_scorer():
            allowed = {str(job / "serve_dprm.py"), str(framework / "serve_prm.py")}
            services.stop(job / "scorer.pid", 18423, lambda command: bool(allowed.intersection(command)))

        try:
            summaries = [run_pair(job, pair, plan, services, args.workers) for pair, plan in plans.items()]
            finalize(job, summaries)
            services.stage("Four model pairs verified; results ready for publication")
        finally:
            try:
                stop_generator()
            finally:
                stop_scorer()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--plan", action="store_true")
    run(parser.parse_args())
