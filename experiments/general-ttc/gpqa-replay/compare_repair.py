"""Replay the frozen GPQA policies after replacing only truncated trajectories."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil

from repair import BASELINE_COMMIT, CAPS, TARGET_COUNTS, repair_targets, write_json
from inference import parse
from replay import ARMS, GATES, PAIR_LABELS, load_scores, replay_question, summarize


BASELINE_INDEX = "1a86f7fc8e899040a4e1018e81ae7a2256afb7d95a1ca9d9d571de05829b426e"
KEY_FIELDS = ("model", "task_id", "cot_id")
FIELDS = ("correct", "accuracy", "total_tokens", "prm_calls", "prm_input_tokens",
          "generation_calls", "generation_input_tokens", "generation_output_tokens")
GEN_FIELDS = ("cot_id", "answer", "seed", "generation_input_tokens", "generation_output_tokens", "finish_reason")


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return list(map(json.loads, source))


def write_jsonl(path, rows):
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as target:
        for row in rows:
            target.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())


def verify_baseline(path):
    raw = (path / "SHA256SUMS").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != BASELINE_INDEX:
        raise ValueError("Expected the frozen PR #52 checksum index")
    for expected, name in (line.split() for line in raw.decode().splitlines()):
        data = (path / name).read_bytes()
        if not name.endswith(".gz"):
            data = data.replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Baseline checksum mismatch: {name}")


def load_replacements(baseline, merged):
    rows, targets = repair_targets(baseline)
    expected = {(model, row["task_id"], c["cot_id"]): (row, c)
                for model, group in targets.items() for row, c in group}
    stored = read_jsonl(merged / "replacement-attempts.jsonl.gz")
    replacements = {tuple(item[k] for k in KEY_FIELDS): item for item in stored}
    selection = (merged / "selection.json").read_bytes()
    selected = [tuple(i[k] for k in KEY_FIELDS) for i in json.loads(selection)]
    if (len(stored) != len(replacements) or replacements.keys() != expected.keys()
            or len(selected) != len(expected) or set(selected) != expected.keys()):
        raise ValueError("Replacement records must cover exactly the baseline truncated IDs")
    final = {}
    counts = {m: Counter(original_truncated=n, truncated_4096=0, truncated_8192=0,
                         original_missing_answer=0, final_missing_answer=0,
                         baseline_text_prefix_matches=0, attempt_generation_tokens=0)
              for m, n in TARGET_COUNTS.items()}
    for key, record in replacements.items():
        row, old = expected[key]
        attempts = record["attempts"]
        use_second = attempts[0]["candidate"]["finish_reason"] == "length"
        if tuple(a["max_tokens"] for a in attempts) != CAPS[:1 + use_second]:
            raise ValueError(f"Unexpected cap escalation: {key}")
        total = counts[key[0]]
        for attempt in attempts:
            c, cap = attempt["candidate"], attempt["max_tokens"]
            if (c["cot_id"] != old["cot_id"] or c["seed"] != record["seed"] or c["seed"] != old["seed"]
                    or not 0 <= c["generation_output_tokens"] <= cap
                    or (c["finish_reason"] == "length" and c["generation_output_tokens"] != cap)):
                raise ValueError(f"Unexpected regenerated candidate identity or token count: {key}")
            steps, answer = parse(c["text"], len(row["options"]))
            if list(steps) != c["steps"] or answer != c["answer"]:
                raise ValueError(f"Regenerated parse differs from raw output: {key}")
            total["attempt_generation_tokens"] += c["generation_input_tokens"] + c["generation_output_tokens"]
        c = attempts[-1]["candidate"]
        final[key] = c
        total["truncated_4096"] += use_second
        total["truncated_8192"] += use_second and c["finish_reason"] == "length"
        total["original_missing_answer"] += old["answer"] is None
        total["final_missing_answer"] += c["answer"] is None
        total["baseline_text_prefix_matches"] += bool(old["text"] and c["text"].startswith(old["text"]))
    return rows, final, selection, counts


def load_replacement_scores(baseline, run, archive, final, selection):
    scorers = {}
    expected = json.loads((baseline / "scorers.json").read_bytes())["scorers"]
    if archive is None:
        metadata = {name: json.loads((run / f"scores/{name}-metadata.json").read_bytes()) for name in expected}
        pools = {m: json.loads((run / f"merged/{m}-generation.json").read_bytes())["pool_sha256"] for m in TARGET_COUNTS}
    else:
        metadata, pools = archive["prm_metadata"], archive["merged_pools_sha256"]
    for name, meta in metadata.items():
        if any(meta[k] != expected[name][k] for k in ("scorer", "assets", "dtype")):
            raise ValueError(f"Scorer weights or dtype differ from PR #52: {name}")
        if meta["pools_sha256"] != pools or meta["candidate_selection_sha256"] != sha256(selection).hexdigest():
            raise ValueError(f"Scorer used different replacements: {name}")
        if archive is None:
            records = load_scores(run / f"scores/{name}.jsonl")
        else:
            rows = read_jsonl(run / f"{name}-repair-scores.jsonl.gz")
            records = {tuple(row[k] for k in KEY_FIELDS): {k: v for k, v in row.items() if k not in KEY_FIELDS}
                       for row in rows}
            if len(rows) != len(records):
                raise ValueError(f"Duplicate archived re-scores: {name}")
        if records.keys() != final.keys():
            raise ValueError(f"Unexpected number of re-scores: {name}")
        for key, c in final.items():
            record = records[key]
            digest = sha256(json.dumps(c, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            values = record["step_scores"]
            count = len(c["steps"]) + bool(c["answer"])
            if (digest != record["candidate_sha256"] or record["scored_step_count"] != count
                    or len(values) != count or record["prm_calls"] != bool(count)
                    or not all(math.isfinite(x) and 0 <= x <= 1 for x in values)):
                raise ValueError(f"Invalid re-score: {name} {key}")
        scorers[name] = records
    return scorers, metadata, pools


def replay_pair(pair, originals, old_rows, replacements, scores, old_metrics):
    model, _ = pair.split("-")
    source = [r for r in originals if r["model"] == model]
    if len(source) != len(old_rows):
        raise ValueError(f"Unexpected baseline coverage: {pair}")
    before, after, decisions = [], [], []
    for raw, old in zip(source, old_rows):
        if any(raw[k] != old[k] for k in ("task_id", "gold", "category")):
            raise ValueError(f"Different baseline question order: {pair}")
        combined, changed = [], []
        for original, cached in zip(raw["candidates"], old["candidates"]):
            if any(original[k] != cached[k] for k in GEN_FIELDS):
                raise ValueError("PR #52 candidate and score archives disagree")
            key = model, raw["task_id"], original["cot_id"]
            if key in replacements:
                changed.append(original["cot_id"])
                combined.append({**{k: replacements[key][k] for k in GEN_FIELDS}, **scores[key]})
            else:
                combined.append(cached)
        old_again = replay_question(raw, old["candidates"], GATES[pair])
        if old_again["outcomes"] != old["outcomes"]:
            raise ValueError(f"Original outcomes differ from the PR #52 archive: {pair}")
        repaired = replay_question(raw, combined, GATES[pair])
        before.append(old_again)
        after.append(repaired)
        decisions.append({
            "task_id": raw["task_id"], "category": raw["category"], "gold": raw["gold"],
            "replaced_cot_ids": changed, "before": old_again["outcomes"], "after": repaired["outcomes"],
        })
    table = []
    for old, new in zip(summarize(pair, before), summarize(pair, after)):
        arm = old["arm"]
        reference = old_metrics[pair, arm]
        if any(float(reference[field]) != old[field] for field in (*FIELDS, "questions")):
            raise ValueError(f"Archived baseline table mismatch: {pair} {arm}")
        left = [r["outcomes"][arm]["correct"] for r in before]
        right = [r["outcomes"][arm]["correct"] for r in after]
        table.append({
            "combination": pair, "arm": arm, "questions": 198,
            **{f"before_{k}": old[k] for k in FIELDS}, **{f"after_{k}": new[k] for k in FIELDS},
            "wrong_to_correct": sum(not x and y for x, y in zip(left, right)),
            "correct_to_wrong": sum(x and not y for x, y in zip(left, right)),
        })
    return decisions, table


def write_report(path, table, summary):
    lines = [
        "# GPQA Diamond 截断候选补跑", "",
        "锁定 PR #52 的 442 条触顶候选。保留题号、候选编号和种子，先按 4,096 重新生成，"
        "只将仍触顶的候选升到 8,192。每个位置采用最后一次生成的结果。"
        "原有 3,518 条轨迹、生成用量和步分直接复用。",
        "两套 PRM 只重评替换的候选。沿用 PR #52 的七种回放规则和 MMLU-Pro 票差门槛。"
        "表中用量按最终保留的候选计，补跑尝试的实际额外用量另存在 repair-summary.json。",
        "", "| 模型 | 1,024 触顶 | 4,096 触顶 | 8,192 触顶 | 替换候选无有效答案（前 → 后） |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, c in summary["counts"].items():
        lines.append(f"| {model} | {c['original_truncated']} | {c['truncated_4096']} | "
                     f"{c['truncated_8192']} | {c['original_missing_answer']} → {c['final_missing_answer']} |")
    lines.extend([
        "", "| 组合 | 规则 | 正确率（前 → 后） | 总 token（前 → 后） | PRM 次数（前 → 后） | 翻对 / 翻错 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for r in table:
        lines.append(f"| {PAIR_LABELS[r['combination']]} | {ARMS[r['arm']]} | "
                     f"{r['before_accuracy']:.2%} → {r['after_accuracy']:.2%} | "
                     f"{r['before_total_tokens']:,} → {r['after_total_tokens']:,} | "
                     f"{r['before_prm_calls']:,} → {r['after_prm_calls']:,} | "
                     f"{r['wrong_to_correct']} / {r['correct_to_wrong']} |")
    lines.extend([
        "", "## 生成调度记录", "",
        "| 模型 | 输出上限 | 本轮请求 | 峰值在途请求 | KV 抢占 | 生成耗时（秒） |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for model, stages in summary["profiles"].items():
        for stage in stages:
            lines.append(f"| {model} | {stage['max_tokens']:,} | {stage['requests']} | "
                         f"{stage.get('peak_inflight', 0)} | {stage.get('preemptions', 0)} | "
                         f"{stage.get('seconds', 0):.1f} |")
    fence = chr(96) * 3
    lines.extend([
        "", "## 复现", "",
        f"原始候选和步分取自 [PR #52 固定提交](https://github.com/zhaqian21/adaptive-ttc-lab/tree/{BASELINE_COMMIT}"
        "/experiments/general-ttc/results/gpqa-diamond-e2-replay)。沿用其 vLLM 启动参数，"
        "客户端根据 KV 缓存压力调整，并发最多 384。先启动 Qwen 服务完成对应生成，再切换 Llama。",
        "", fence + "sh",
        "tool=experiments/general-ttc/gpqa-replay",
        "baseline=experiments/general-ttc/results/gpqa-diamond-e2-replay",
        'python "$tool/repair.py" generate --model qwen --baseline "$baseline" --output work/repair/checkpoints',
        'python "$tool/repair.py" generate --model llama --baseline "$baseline" --output work/repair/checkpoints',
        'python "$tool/repair.py" merge --baseline "$baseline" --checkpoints work/repair/checkpoints --output work/repair/merged',
        'python "$tool/score.py" --scorer versa --models "$VERSA_MODELS" --pool-dir work/repair/merged --output-dir work/repair/scores --candidate-selection work/repair/merged/selection.json',
        'python "$tool/score.py" --scorer dprm --models "$DPRM_MODELS" --max-context 32768 --pool-dir work/repair/merged --output-dir work/repair/scores --candidate-selection work/repair/merged/selection.json',
        'python "$tool/compare_repair.py" --baseline "$baseline" --run-dir work/repair --output work/repair/results',
        fence, "",
        "只复算已上传结果时，将 run-dir 指向本归档目录即可使用原始 PR #52 步分和新增步分离线回放。", "",
        "- [comparison.csv](comparison.csv) 含 28 组精确前后指标和配对翻转。",
        "- [replacement-attempts.jsonl.gz](replacement-attempts.jsonl.gz) 保存全部补跑请求的候选和用量。"
        "两份 repair-scores JSONL 保存新增的完整步分。",
        "- 四份组合 JSONL 共 792 条逐题前后对照。",
        "- [repair-summary.json](repair-summary.json) 保存实测并发、评分配置和补跑用量。",
        "- [SHA256SUMS](SHA256SUMS) 核对归档。", "",
    ])
    path.write_bytes("\n".join(lines).encode())


def run(baseline, inputs, output):
    verify_baseline(baseline)
    summary_path = inputs / "repair-summary.json"
    archive = json.loads(summary_path.read_bytes()) if summary_path.is_file() else None
    merged = inputs if archive is not None else inputs / "merged"
    if inputs.resolve() == output.resolve():
        raise ValueError("Choose a separate output directory")
    rows, replacements, selection, counts = load_replacements(baseline, merged)
    scores, metadata, pools = load_replacement_scores(baseline, inputs, archive, replacements, selection)
    with (baseline / "comparison.csv").open(encoding="utf-8", newline="") as handle:
        old = {(r["combination"], r["arm"]): r for r in csv.DictReader(handle)}
    output.mkdir(parents=True, exist_ok=True)
    table, files = [], []
    for pair in GATES:
        before = read_jsonl(baseline / f"{pair}.jsonl.gz")
        decisions, comparison = replay_pair(pair, rows, before, replacements, scores[pair.split("-")[1]], old)
        path = output / f"{pair}.jsonl.gz"
        write_jsonl(path, decisions)
        files.append(path)
        table.extend(comparison)
    path = output / "comparison.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    summary = {
        "baseline_commit": BASELINE_COMMIT, "caps": CAPS, "counts": counts, "vote_gates": GATES,
        "profiles": archive["profiles"] if archive is not None else {
            m: json.loads((inputs / f"checkpoints/{m}-profile.json").read_bytes()) for m in TARGET_COUNTS},
        "prm_metadata": metadata, "merged_pools_sha256": pools,
        "repair_prm_tokens": {m: sum(r["prm_input_tokens"] for r in group.values()) for m, group in scores.items()},
        "repair_prm_calls": {m: sum(r["prm_calls"] for r in group.values()) for m, group in scores.items()},
    }
    write_json(output / "repair-summary.json", summary)
    write_report(output / "README.md", table, summary)
    for name in ("replacement-attempts.jsonl.gz", "selection.json"):
        shutil.copyfile(merged / name, output / name)
        files.append(output / name)
    for name, group in scores.items():
        path = output / f"{name}-repair-scores.jsonl.gz"
        write_jsonl(path, [{**dict(zip(KEY_FIELDS, key)), **value} for key, value in sorted(group.items())])
        files.append(path)
    files.extend(output / n for n in ("comparison.csv", "repair-summary.json", "README.md"))
    index = "".join(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in sorted(files))
    (output / "SHA256SUMS").write_bytes(index.encode())
    print(json.dumps(counts))
    for r in table:
        print(r["combination"], r["arm"], r["before_correct"], r["after_correct"],
              r["before_total_tokens"], r["after_total_tokens"], r["before_prm_calls"], r["after_prm_calls"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "run-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.baseline, args.run_dir, args.output)
