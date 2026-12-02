"""Score saved trajectories with PR #58's ReASC implementation and replay on full MMLU-Pro."""

import argparse
from collections import Counter
from contextlib import closing
import csv
import gzip
import json
from math import isfinite
from pathlib import Path
import subprocess
from time import perf_counter

from bench_full_reasc import SAMPLE, TAIL, benchmark, quantiles
from full_reasc_inputs import (AUTHOR_COMMIT, N, PAIRS, REF_COMMIT, REVISIONS, check, checksum,
                               json_text, model_path, open_database, paths, prepare, read,
                               reference_code, write)


LOGIT_CHUNK = 384
ENCODE_CHUNK = 2048
COST = ("generation_calls", "generation_input_tokens", "generation_output_tokens",
        "prm_calls", "prm_input_tokens")
LABELS = {
    "fixed10-vote": "固定十条＋多数票", "fixed10-mean": "固定十条＋平均步分",
    "fixed10-min": "固定十条＋最低步分", "stop5-vote": "五条早停＋多数票",
    "stop5-mean": "五条早停＋平均步分", "stop5-min": "五条早停＋最低步分",
    "adaptive": "按需加样（0.20）", "reasc": "ReASC",
}


def stock_implementation(base):
    reference_code(base)
    import reasc_score as stock

    return stock


def gpu_identity():
    return subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                    "--format=csv,noheader"], text=True).strip()


def score_settings(stock, name):
    return {
        "model": name, "revision": REVISIONS[name], "reference_commit": REF_COMMIT, "author_commit": AUTHOR_COMMIT,
        "torch": str(stock.torch.__version__), "transformers": stock.transformers.__version__,
        "dtype": "bfloat16", "attention": "sdpa", "top_logprobs": stock.TOP_LOGPROBS, "window": stock.WINDOW,
        "logit_chunk": LOGIT_CHUNK,
    }


def load_model(stock, base, name):
    path = model_path(base, name)
    tokenizer = stock.AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = stock.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=stock.torch.bfloat16, attn_implementation="sdpa")
    if model.config.model_type != {"qwen": "qwen2", "llama": "llama"}[name]:
        raise ValueError(f"Unexpected architecture for {name}")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return tokenizer, model.eval().cuda(), pad


def encoded_records(stock, db, name, identifiers, tokenizer):
    slots = ",".join("?" * len(identifiers))
    by_id = {key: {"id": key, "chat": json.loads(chat), "text": completion, "generation_input_tokens": tokens}
             for key, chat, completion, tokens in db.execute(
                 f"SELECT id,chat,completion,prompt_tokens FROM trajectories WHERE model=? AND id IN ({slots})",
                 (name, *identifiers))}
    return list(stock.tokenize_records(tokenizer, (by_id[key] for key in identifiers)))


def tune_model(base, job, name):
    stock = stock_implementation(base)
    source = read(job / "inputs.json")
    existing_conf = job / f"{name}-batch-profile.json"
    identity = {"settings": score_settings(stock, name), "gpu": gpu_identity(),
                "input_manifest_sha256": checksum(job / "inputs.json")}
    previous = read(existing_conf)["identity"] if existing_conf.exists() else None
    if previous == identity:
        print(f"{name}: reusing verified benchmark for the same GPU and input pool", flush=True)
        return
    with closing(open_database(job / "confidence.sqlite3")) as db:
        if db.execute("SELECT COUNT(*) FROM scores WHERE model=?", (name,)).fetchone()[0]:
            if previous and all(previous[k] == identity[k] for k in ("settings", "input_manifest_sha256")):
                print(f"{name}: resuming completed confidence checkpoints with their measured profile", flush=True)
                return
            raise ValueError(f"Existing scores for {name}; keep the original measured profile")
        ids = [r[0] for r in db.execute(
            "SELECT id FROM trajectories WHERE model=? ORDER BY length(completion),id", (name,))]
        if len(ids) != source["unique"][name]:
            raise ValueError(f"Incomplete benchmark pool for {name}")
        representatives = quantiles(ids, SAMPLE)
        long_prompts = [r[0] for r in db.execute(
            "SELECT id FROM trajectories WHERE model=? ORDER BY prompt_tokens DESC,id LIMIT ?", (name, TAIL//2))]
        long_ids = list(dict.fromkeys([*ids[-(TAIL//2):], *long_prompts]))
        tokenizer, model, pad = load_model(stock, base, name)
        encoded = [r for r in encoded_records(stock, db, name, representatives, tokenizer) if r[2]]
        stress = [r for r in encoded_records(stock, db, name, long_ids, tokenizer) if r[2]]
        result = benchmark(stock, model, pad, encoded, stress, LOGIT_CHUNK)
    write(existing_conf, {"identity": identity, **result})
    chosen = result["selected"]
    print(f"{name}: selected {chosen['batch_sequences']} sequences / {chosen['batch_tokens']} padded tokens", flush=True)


def score_model(base, job, name):
    stock = stock_implementation(base)
    torch = stock.torch
    probe = gpu_identity()
    settings = score_settings(stock, name)
    measured = read(job / f"{name}-batch-profile.json")
    if (measured["identity"]["settings"] != settings
            or measured["identity"]["input_manifest_sha256"] != checksum(job / "inputs.json")):
        raise ValueError(f"Benchmark inputs or scoring settings differ for {name}")
    limits = measured["selected"]
    batch_tokens, batch_sequences = (limits[field] for field in ("batch_tokens", "batch_sequences"))
    metadata = {**settings, **limits, "batch_benchmark": measured}
    config = job / f"{name}-confidence-config.json"
    if config.exists() and metadata != read(config):
        raise ValueError(f"Different confidence configuration for {name}")
    write(config, metadata)
    source = read(job / "inputs.json")
    with closing(open_database(job / "confidence.sqlite3")) as db:
        count = db.execute("SELECT COUNT(*) FROM trajectories WHERE model=?", (name,)).fetchone()[0]
        if count != source["unique"][name]:
            raise ValueError(f"Incomplete trajectory input: {name}")
        pending = [row[0] for row in db.execute("""
            SELECT t.id FROM trajectories t LEFT JOIN scores s ON (t.model=s.model AND t.id=s.id)
            WHERE t.model=? AND s.id IS NULL ORDER BY length(t.completion),t.id
        """, (name,))]
        done = count - len(pending)
        print(f"{name}: {done:,}/{count:,} saved confidence scores; {len(pending):,} pending", flush=True)
        if not pending:
            if not (job / f"{name}-scoring.json").exists():
                score_report(db, job, name, metadata)
            return
        tokenizer, model, pad = load_model(stock, base, name)
        runs = job / f"{name}-scoring-segments.json"
        segments = read(runs) if runs.exists() else []
        segment = {"gpu": probe, "start_count": done, "end_count": done, "seconds": 0.0, "oom_splits": 0}
        segments.append(segment)
        write(runs, segments)
        started = perf_counter()

        def confidence_for(batch):
            try:
                return list(stock.score_batch(model, batch, pad, "cuda", LOGIT_CHUNK))
            except torch.cuda.OutOfMemoryError:
                if len(batch) == 1:
                    raise
            segment["oom_splits"] += 1
            torch.cuda.empty_cache()
            mid = len(batch) // 2
            return confidence_for(batch[:mid]) + confidence_for(batch[mid:])

        for start in range(0, len(pending), ENCODE_CHUNK):
            identifiers = pending[start:start+ENCODE_CHUNK]
            encoded = encoded_records(stock, db, name, identifiers, tokenizer)
            live = [entry for entry in encoded if entry[2]]
            empty_scores = [(name, row["id"], 0.0, len(prefix), 0) for row, prefix, response in encoded if not response]
            with db:
                db.executemany("INSERT INTO scores VALUES (?,?,?,?,?)", empty_scores)
            done += len(empty_scores)
            next_log = done + 256
            for batch in stock.batches(live, batch_tokens, batch_sequences):
                scored = confidence_for(batch)
                if not all(isfinite(value) for _, value, _, _ in scored):
                    raise ValueError(f"Non-finite confidence for {name}")
                with db:
                    db.executemany("INSERT INTO scores VALUES (?,?,?,?,?)", ((name, *r) for r in scored))
                done += len(scored)
                if done >= next_log or done == count:
                    print(f"{name}: {done:,}/{count:,} unique trajectories scored", flush=True)
                    next_log = done + 256
            segment["seconds"] = round(perf_counter() - started, 2)
            segment["end_count"] = done
            write(runs, segments)
        if done != count:
            raise ValueError(f"Unscored trajectories for {name}")
        score_report(db, job, name, metadata)


def score_report(db, job, model, metadata):
    totals = db.execute("""
        SELECT COUNT(*), SUM(s.prompt_tokens), SUM(s.completion_tokens),
               SUM(CASE WHEN s.prompt_tokens<>t.prompt_tokens THEN 1 ELSE 0 END)
        FROM scores s INNER JOIN trajectories t ON t.model=s.model AND t.id=s.id WHERE s.model=?
    """, (model,)).fetchone()
    expected = read(job / "inputs.json")["unique"][model]
    if totals[0] != expected or totals[3]:
        raise ValueError(f"Unevaluated or mis-tokenized prompts for {model}")
    path = job / f"{model}-scoring-segments.json"
    write(job / f"{model}-scoring.json", {
        **metadata, "unique_confidences": totals[0], "prompt_tokens": totals[1],
        "retokenized_completion_tokens": totals[2], "segments": read(path) if path.is_file() else [],
    })


def read_pair(db, pair, model):
    scores = {key: (confidence, inp, out) for key, confidence, inp, out in db.execute(
        "SELECT id,confidence,prompt_tokens,completion_tokens FROM scores WHERE model=?", (model,))}
    by_qid = []
    for qid, task, cat, gold, origin, raw in db.execute(
            "SELECT qid,task,category,gold,origin,candidates FROM questions WHERE pair=? ORDER BY qid", (pair,)):
        candidates = json.loads(raw)
        if [c["cot_id"] for c in candidates] != list(range(10)):
            raise ValueError(f"Missing candidate slots: {pair}/{qid}")
        values, lengths = [], []
        for candidate in candidates:
            value, inp, out = scores[candidate["id"]]
            if inp != candidate["generation_input_tokens"] or not isfinite(value):
                raise ValueError(f"Invalid confidence: {pair}/{qid}")
            values.append(value)
            lengths.append(out)
        by_qid.append((qid, task, cat, gold, origin, candidates, values, lengths))
    if len(by_qid) != N:
        raise ValueError(f"Incomplete ReASC question coverage: {pair}")
    return by_qid


def replay(base, job):
    reference_code(base)
    from reasc_replay import STOP, TARGET, WEIGHT, calibrate, evaluate

    _, preceding, _ = paths(base)
    input_meta = read(job / "inputs.json")
    if checksum(preceding / "results/SHA256SUMS") != input_meta["ablation"]["manifest_sha256"]:
        raise ValueError("Baseline comparison changed")
    comparison = preceding / "results/comparison.csv"
    check = {name: digest for digest, name in (
        line.split() for line in (preceding / "results/SHA256SUMS").read_text().splitlines())}
    if checksum(comparison) != check["comparison.csv"]:
        raise ValueError("Prior CSV checksum differs")
    with comparison.open(newline="", encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    if (len(table) != 28 or {(r["pair"], r["method"]) for r in table} !=
            {(pair, method) for pair in PAIRS for method in LABELS if method != "reasc"}):
        raise ValueError("Expected the seven methods on each of the four pairs")
    out = job / "results"
    out.mkdir(exist_ok=True)
    report = {}
    scoring = {model: read(job / f"{model}-scoring.json") for model in REVISIONS}
    with closing(open_database(job / "confidence.sqlite3")) as db:
        for pair in PAIRS:
            model = pair.split("-")[0]
            cases = read_pair(db, pair, model)
            fitted = calibrate([scores[0] for _, _, _, _, _, _, scores, _ in cases])
            summary = Counter()
            routes = Counter()
            retokenization = 0
            with (out / f"{pair}.jsonl.gz").open("wb") as handle:
                with gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as stream:
                    for qid, task, cat, gold, origin, candidates, values, lengths in cases:
                        result = evaluate({"gold": gold, "candidates": candidates}, values, fitted)
                        size = result["generation_calls"]
                        if (not 1 <= size <= 10 or result["prm_calls"] or result["prm_input_tokens"]
                                or (result["selected_cot_id"] is not None and not 0 <= result["selected_cot_id"] < size)):
                            raise ValueError(f"Invalid ReASC outcome: {pair}/{qid}")
                        summary.update({k: int(result[k]) for k in ("correct", *COST)})
                        routes[result["route"]] += 1
                        retokenization += sum(c["generation_output_tokens"] != length for c, length in zip(candidates, lengths))
                        row = {"question_id": qid, "task_id": task, "category": cat, "gold": gold, "origin": origin,
                               "candidate_answers": [c["answer"] for c in candidates],
                               "candidate_ids": [c["id"] for c in candidates],
                               "confidences": values, "retokenized_completion_lengths": lengths, "outcome": result}
                        stream.write((json_text(row) + "\n").encode())
            assert sum(routes.values()) == N
            table.append({
                "pair": pair, "method": "reasc", "questions": N, "correct": summary["correct"],
                "generator_calls": summary["generation_calls"], "prm_calls": 0,
                "input_tokens": summary["generation_input_tokens"], "output_tokens": summary["generation_output_tokens"],
                "prm_input_tokens": 0, "accuracy": summary["correct"] / N,
                "mean_candidates": summary["generation_calls"] / N,
                "total_tokens": summary["generation_input_tokens"] + summary["generation_output_tokens"],
                "extended_to_ten": 0,
            })
            report[pair] = {"calibration": fitted, "routes": dict(routes),
                            "archived_completion_length_differences": retokenization}
            print(f"{pair}: scored ReASC {summary['correct']:,}/{N:,}, zero PRM calls", flush=True)
    assert len(table) == 32
    order = {(pair, policy): i * len(LABELS) + j for i, pair in enumerate(PAIRS) for j, policy in enumerate(LABELS)}
    table.sort(key=lambda row: order[row["pair"], row["method"]])
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    write(out / "sources.json", {**input_meta, "confidence_scoring": scoring, "reasc_calibration": report,
                                 "calibration_labels": False, "target_posterior": TARGET,
                                 "beta_threshold": STOP, "confidence_weight": WEIGHT,
                                 "new_generation_calls": 0, "new_prm_calls": 0})
    write_report(out / "README.md", table, scoring, input_meta)
    files = [f"{pair}.jsonl.gz" for pair in PAIRS] + ["sources.json", "comparison.csv", "README.md"]
    (out / "SHA256SUMS").write_text("".join(f"{checksum(out/name)}  {name}\n" for name in sorted(files)), encoding="utf-8")
    print(f"Validated {len(table)} paired conditions and {len(PAIRS)*N:,} ReASC outcomes.", flush=True)


def write_report(path, table, scoring, metadata):
    def cell(row):
        return f"{float(row['accuracy']):.2%}（{int(row['correct']):,}） / {int(row['total_tokens']):,} / {int(row['prm_calls']):,}"

    lines = [
        "# 全量 MMLU-Pro 的 ReASC 同池回放", "",
        f"沿用 [七组消融 PR](https://github.com/zhaqian21/adaptive-ttc-lab/pull/{metadata['ablation']['pr']}) "
        "的十条候选和题单，四个组合均覆盖 12,032 题。每格为正确率（题数）、总 token 和 PRM 调用数。", "",
        "| 组合 | " + " | ".join(LABELS.values()) + " |", "|---|" + "---:|" * len(LABELS),
    ]
    for pair, label in PAIRS.items():
        lines.append("| " + " | ".join([label, *(cell(row) for row in table if row["pair"] == pair)]) + " |")
    lines += [
        "", "## 置信度与开销", "",
        "使用生成模型对已存文本做 teacher forcing，并沿用 PR #58 固定的作者置信度和无标签校准。"
        "独立校准四个组合，最多十条，通过单样本门槛或加权 Beta 后验门槛时停止。[PR #58](https://github.com/zhaqian21/adaptive-ttc-lab/pull/58)",
        "总 token 按各方法实际读取的原始候选前缀计算。下面的置信度补算单列开销。"
        "归档文本重新分词，逐条核对原始提示 token，输出长度差异保存在 sources.json。", "",
        "每个生成模型先用实际轨迹压测批大小。重测代表性样本并额外覆盖长轨迹，"
        "按吞吐选择通过显存与置信度偏差检查的最快配置。压测参数、吞吐和误差统计保存在 sources.json。", "",
        "| 生成模型 | 唯一文本轨迹 | 补算输入 token | 重新分词的输出 token | 选用最大序列数 / token | 补算秒数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, row in scoring.items():
        elapsed = round(sum(seg["seconds"] for seg in row["segments"]))
        lines.append(f"| {model} | {row['unique_confidences']:,} | {row['prompt_tokens']:,} | "
                     f"{row['retokenized_completion_tokens']:,} | {row['batch_sequences']} / {row['batch_tokens']:,} | {elapsed:,} |")
    lines += [
        "", "[汇总 CSV](comparison.csv) · [版本、校准与补算开销](sources.json) · "
        + " · ".join(f"[{label}]({pair}.jsonl.gz)" for pair, label in PAIRS.items()),
        "", "## 复现", "",
        "使用固定 PR #58 参考代码、原始 E2 检查点及续跑的 partial 轨迹。"
        "AutoDL 上依次运行准备、两种模型的批次压测、评分和回放阶段。"
        "每个评分批次写入 SQLite 检查点，任务重启后接续已保存分数。", "",
        "~~~sh",
        "python -B full_reasc_run.py --base \"$PROJECT\" --job \"$OUTPUT\" prepare",
        "python -B full_reasc_run.py --base \"$PROJECT\" --job \"$OUTPUT\" tune --model qwen",
        "python -B full_reasc_run.py --base \"$PROJECT\" --job \"$OUTPUT\" tune --model llama",
        "python -B full_reasc_run.py --base \"$PROJECT\" --job \"$OUTPUT\" score --model qwen",
        "python -B full_reasc_run.py --base \"$PROJECT\" --job \"$OUTPUT\" score --model llama",
        "python -B full_reasc_run.py --base \"$PROJECT\" --job \"$OUTPUT\" replay",
        "~~~", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--job", type=Path, required=True)
    cli.add_argument("step", choices=("check", "prepare", "tune", "score", "replay"))
    cli.add_argument("--model", choices=REVISIONS)
    args = cli.parse_args()
    if args.step == "check":
        reference_code(args.base)
        check(args.base)
    elif args.step == "prepare":
        prepare(args.base, args.job)
    elif args.step in ("tune", "score"):
        if not args.model:
            cli.error("--model is required for tuning and scoring")
        action = tune_model if args.step == "tune" else score_model
        action(args.base, args.job, args.model)
    else:
        replay(args.base, args.job)
