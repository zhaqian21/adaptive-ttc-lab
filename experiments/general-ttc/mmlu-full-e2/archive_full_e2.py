"""Audit and archive E2 stop5-min on the 10,632 new MMLU-Pro questions."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

from run_full_e2 import BUDGET, FRAMEWORK_COMMIT, PAIRS, digest, plan, prior_run, read


TOKENS = ("input_tokens", "output_tokens", "prm_input_tokens")
FIELDS = ("correct", "early_stopped", "generator_calls", "prm_calls", *TOKENS)
E2_ARCHIVES = {
    "mmlu-pro-e2-online": "705dd2798c924d8edf2c9693b3b800ce2e5993348d388c9149e842487e9db258",
    "mmlu-pro-e2-transfer": "2f0dc7bb2c83510426f9c42e4812e4df0d9c187a413fdec7aeb4b76f1a6636f6",
}
HISTORY_DONE = {"qwen-dprm": 904, "llama-dprm": 891, "qwen-versa": 872, "llama-versa": 861}


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def history_rows(directory):
    root = next(p for p in directory.parents if p.name in E2_ARCHIVES)
    index = (root / "SHA256SUMS").read_bytes().replace(b"\r\n", b"\n")
    if sha256(index).hexdigest() != E2_ARCHIVES[root.name]:
        raise ValueError(f"Unpinned history archive: {root}")
    expected = {name.lstrip("./"): value for value, name in (line.split() for line in index.decode().splitlines())}
    paths = sorted(directory.glob("predictions*.jsonl.gz"))
    if not paths:
        raise ValueError("Missing historical E2 predictions")
    for path in [*paths, directory / "config.json", directory / "summary.json"]:
        raw = path.read_bytes()
        if path.suffix != ".gz":
            raw = raw.replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != expected[path.relative_to(root).as_posix()]:
            raise ValueError(f"Unexpected archived bytes: {path}")
    for path in paths:
        yield from read_jsonl(path)


def compact(row):
    qid = row["task_id"]
    candidates = row["candidates"]
    first = candidates[0]["answer"]
    early = bool(first and all(c["answer"] == first for c in candidates[:5]))
    count = 5 if early else 10
    if len(candidates) != count or row["generator_calls"] != count or row["early_stopped"] != early:
        raise ValueError(f"Unexpected candidate budget in {qid}")
    gen = [e for e in row["events"] if e["kind"] == "generation"]
    prm = [e for e in row["events"] if e["kind"] == "prm"]
    expected_prm = [] if early else [i for i, c in enumerate(candidates) if c["steps"] or c["answer"]]
    if ([e["iteration"] for e in gen] != list(range(count))
            or [e["iteration"] for e in prm] != expected_prm or len(prm) != row["prm_calls"]):
        raise ValueError(f"Unexpected request trace in {qid}")
    scored = {e["iteration"]: e for e in prm}
    trace = []
    for index, (candidate, event) in enumerate(zip(candidates, gen)):
        step_scores = candidate["step_scores"]
        score = min(step_scores) if step_scores else None
        rng = int.from_bytes(sha256(f"0:{qid}:direct:{index}".encode()).digest()[:4], "big") % (2**31)
        pm = scored.get(index)
        usage = event["usage"]
        if (event["seed"] != rng or not 0 <= usage["completion_tokens"] <= 1024
                or candidate["score"] != score or (pm and pm["scores"] != step_scores)):
            raise ValueError(f"Unexpected seed, token count or step scores in {qid}")
        trace.append({
            "index": index, "seed": rng, "answer": candidate["answer"], "step_scores": step_scores, "score": score,
            "input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
            "prm_input_tokens": pm["input_tokens"] if pm else 0, "prm_calls": int(bool(pm)),
        })

    def rank(index):
        c = trace[index]
        return bool(c["answer"]), c["score"] if c["score"] is not None else -1.0

    choice = 0 if early else max(range(len(trace)), key=rank)
    if (row["selected"] != choice or row["prediction"] != trace[choice]["answer"]
            or row["correct"] != (row["prediction"] == row["gold"])
            or any(sum(c[k] for c in trace) != row[k] for k in (*TOKENS, "prm_calls"))):
        raise ValueError(f"Unexpected selected answer or usage in {qid}")
    return {**{k: row[k] for k in ("task_id", "category", "gold", "prediction", "selected", "seconds", *FIELDS)},
            "candidates": trace}


def collect(source, expected, summary):
    rows = {}
    totals = Counter()
    for row in source:
        qid = row["task_id"]
        if qid in rows or (row["category"], row["gold"]) != expected.get(qid):
            raise ValueError(f"Duplicate or unexpected E2 question: {qid}")
        rows[qid] = compact(row)
        totals.update({k: row[k] for k in FIELDS})
    if list(rows) != list(expected) or summary["questions"] != len(expected):
        raise ValueError("E2 prediction coverage differs from the manifest")
    if any(summary[k] != totals[k] for k in FIELDS):
        raise ValueError("E2 totals differ from the summary")
    return rows


def result_rows(rows, pair, cohort):
    grouped = {"all": rows}
    for r in rows:
        grouped.setdefault(r["category"], []).append(r)
    reports = []
    for cat, section in grouped.items():
        sums = {k: sum(r[k] for r in section) for k in FIELDS}
        reports.append({"pair": pair, "cohort": cohort, "category": cat, "questions": len(section),
                        **sums, "accuracy": sums["correct"] / len(section),
                        "total_tokens": sum(sums[k] for k in TOKENS)})
    return reports


def export_pair(project, e1, runtime, pair, source, transfer, manifest, historical, full, reused, output):
    from combine_full import align_legacy

    previous = prior_run(source, transfer, pair)
    old_summary = read(previous / "summary.json")
    old_expected = {old["id"]: (old["category"], old["answer"]) for old in reused.values()}
    old = collect(history_rows(previous), old_expected, old_summary)
    if old_summary["correct"] != HISTORY_DONE[pair]:
        raise ValueError(f"Unexpected PR #46/#47 historical score for {pair}")
    run = runtime / "runs" / pair
    fresh = read(manifest)["questions"]
    expected = {r["id"]: (r["category"], r["answer"]) for r in fresh}
    settings = read(run / "config.json")
    if (any(settings[k] != v for k, v in BUDGET.items()) or settings["code_revision"] != FRAMEWORK_COMMIT
            or settings["manifest_sha256"] != digest(manifest) or settings["questions"] != list(expected)
            or settings["generator"] != historical[pair]["generator"]
            or settings["scorer"] != historical[pair]["scorer"]):
        raise ValueError(f"Unexpected settings for {pair}")
    new_summary = read(run / "summary.json")
    raw_hash = sha256()

    def completed_checkpoints():
        for qid in expected:
            name = sha256(qid.encode()).hexdigest()[:20] + ".json"
            row = read(run / "questions" / name)
            raw_hash.update((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
            yield row

    new = collect(completed_checkpoints(), expected, new_summary)
    complement = {f"mmlu-pro-{qid:05d}": qid for qid in full if qid not in reused}
    merged = []
    for old_id, item in reused.items():
        orig = old[item["id"]]
        official = full[old_id]
        mapping = align_legacy(item, official)
        prediction = mapping.get(orig["prediction"])
        merged.append({**{k: v for k, v in orig.items() if k != "candidates"}, "question_id": old_id,
                       "origin": "reused-online", "legacy_gold": orig["gold"], "legacy_prediction": orig["prediction"],
                       "legacy_correct": orig["correct"], "gold": official["answer"], "prediction": prediction,
                       "correct": prediction == official["answer"]})
    older = list(merged)
    for item, row in new.items():
        merged.append({**row, "origin": "new", "question_id": complement[item]})
    merged.sort(key=lambda r: r["question_id"])
    if [r["question_id"] for r in merged] != sorted(full):
        raise ValueError(f"Wrong merged coverage for {pair}")

    target = output / "runs" / pair
    target.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "summary.json", "runtime-segments.json"):
        shutil.copyfile(run / name, target / name)
    shutil.copyfile(runtime / "records" / pair / "environment.json", target / "environment.json")
    with (target / "predictions.jsonl.gz").open("wb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as out:
            for row in merged:
                out.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    report = {"new_inference_wall_seconds": new_summary["elapsed_seconds"],
              "new_checkpoint_rows_sha256": raw_hash.hexdigest(),
              "legacy_correct": old_summary["correct"], "legacy_rescored_correct": sum(r["correct"] for r in older)}
    return (result_rows(list(new.values()), pair, "new-10632")
            + result_rows(merged, pair, "combined-12032")), report


def archive(project, e1, runtime, output):
    sys.path.insert(0, str(e1))
    from prepare_full import read_datasets

    source, transfer, manifest, historical = plan(project, e1)
    frozen = project / "mmlu-pro-publication/experiments/general-ttc/results/mmlu-pro-1400/mmlu-pro-1400.json.gz"
    full, reused = read_datasets(e1 / "inputs/mmlu-pro-test.parquet", project / "mmlu-eval.json", frozen)
    output.mkdir(parents=True, exist_ok=True)
    comparison, meta = [], {}
    for pair, _, _ in PAIRS:
        rows, meta[pair] = export_pair(project, e1, runtime, pair, source, transfer, manifest, historical,
                                       full, reused, output)
        comparison.extend(rows)
    if len(comparison) != 120:
        raise ValueError("Missing category totals")
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, comparison[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparison)
    summary = {
        "new_manifest_sha256": digest(manifest), "historical_framework_commit": FRAMEWORK_COMMIT,
        "settings": BUDGET, "run_metadata": meta,
        "overall": [r for r in comparison if r["category"] == "all"],
    }
    (output / "summary.json").write_bytes((json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode())
    lines = [
        "# MMLU-Pro E2 五条一致早停＋最低步分", "",
        "四个组合补跑 E1 的同一批 10,632 个官方题号。每条最多 1,024 输出 token，"
        "种子 0 和 96 并发，前五条有效答案一致时直接返回，否则补到 10 条并以最低步分选优。"
        "走完四组需要分别启用对应的生成和评分模型。每组实测时间按新增题统计。", "",
        "全量栏合并 PR #46/#47 的 1,400 道旧题，按官方选项文本和答案键对齐。"
        "[逐领域表](comparison.csv) 另列新增题和合并全量的正确率与开销。"
        "四份压缩逐题记录含新增候选的答案、逐步分数、请求数、token、种子和最终选择。"
        "原始生成文本保存在 AutoDL 实验目录，旧题原始轨迹见 PR #46/#47。", "",
        "| 组合 | 新增正确率 | 合并全量正确率 | 新增总 token | 新增 PRM 调用 | 新增耗时（秒） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pair in meta:
        new, full = [r for r in summary["overall"] if r["pair"] == pair]
        lines.append(f"| {pair} | {new['accuracy']:.2%} | {full['accuracy']:.2%} | "
                     f"{new['total_tokens']:,} | {new['prm_calls']:,} | {meta[pair]['new_inference_wall_seconds']:.1f} |")
    lines += [
        "", "复现使用同一固定补集与 PR #46 的框架。按 PR #47 各组的 pinned vLLM 和 PRM 配置启动服务，"
        "先按原流程预热冻结旧题单的前 8 题。正式参数如下。", "",
        "```sh",
        'python experiments/general-ttc/run.py --manifest mmlu-pro-new.json --output result --method E2 --generator-url http://127.0.0.1:18420/v1 \x5c',
        '  --generator-model "$alias" --prm-url http://127.0.0.1:18423 --seed 0 --k 10 --max-tokens 1024 --workers 96 \x5c',
        f"  --prm-aggregation min --agreement-stop 5 --code-revision {FRAMEWORK_COMMIT}",
        "```", "",
    ]
    (output / "README.md").write_bytes("\n".join(lines).encode())
    names = sorted(p for p in output.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (output / "SHA256SUMS").write_bytes("".join(f"{digest(p)}  {p.relative_to(output).as_posix()}\n" for p in names).encode())
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "e1", "runtime", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    archive(args.project, args.e1, args.runtime, args.output)
