"""Compare the 8,192- and 16,384-token GPQA candidate pools."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil

from compare_repair import (FIELDS, KEY_FIELDS, load_replacement_scores, load_replacements,
                            read_jsonl, replay_pair,
                            verify_baseline, write_json, write_jsonl)
from extend_repair import CAP, EXPECTED, extension_targets
from inference import parse
from replay import ARMS, GATES, PAIR_LABELS


def verified_index(directory):
    raw = (directory / "SHA256SUMS").read_bytes().replace(b"\r\n", b"\n")
    for expected, name in (line.split() for line in raw.decode().splitlines()):
        data = (directory / name).read_bytes()
        if not name.endswith(".gz"):
            data = data.replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Previous artifact checksum mismatch: {name}")
    return sha256(raw).hexdigest()


def load_extensions(merged, targets):
    expected = {(model, row["task_id"], c["cot_id"]): (row, c)
                for model, group in targets.items() for row, c in group}
    attempts = read_jsonl(merged / "extension-attempts.jsonl.gz")
    selection = (merged / "selection.json").read_bytes()
    identities = [tuple(r[k] for k in KEY_FIELDS) for r in json.loads(selection)]
    keys = [tuple(r[k] for k in KEY_FIELDS) for r in attempts]
    if keys != identities or len(keys) != len(expected) or set(keys) != expected.keys():
        raise ValueError("Extension attempts must match the 93 ordered positions selected for scoring")
    final = {}
    counts = {m: Counter(at_8192=n, at_16384=0, missing_at_8192=0, missing_at_16384=0,
                         generation_input_tokens=0, generation_output_tokens=0)
              for m, n in EXPECTED.items()}
    for key, attempt in zip(keys, attempts):
        row, original = expected[key]
        c = attempt["candidate"]
        if (attempt["max_tokens"] != CAP or c["cot_id"] != original["cot_id"]
                or c["seed"] != attempt["seed"] or c["seed"] != original["seed"]
                or c["generation_input_tokens"] != original["generation_input_tokens"]
                or not 0 <= c["generation_output_tokens"] <= CAP
                or (c["finish_reason"] == "length" and c["generation_output_tokens"] != CAP)):
            raise ValueError(f"Unexpected extension identity or token count: {key}")
        steps, answer = parse(c["text"], len(row["options"]))
        if list(steps) != c["steps"] or answer != c["answer"]:
            raise ValueError(f"Extended parse differs from raw output: {key}")
        final[key] = c
        total = counts[key[0]]
        total["at_16384"] += c["finish_reason"] == "length"
        total["missing_at_8192"] += original["answer"] is None
        total["missing_at_16384"] += answer is None
        for field in ("generation_input_tokens", "generation_output_tokens"):
            total[field] += c[field]
    return final, selection, counts


def csv_index(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return {(r["combination"], r["arm"]): r for r in csv.DictReader(handle)}


def replay_extension(pair, baseline, previous, originals, repairs, rescored, old_metrics,
                     previous_metrics, extension_keys):
    original_rows = read_jsonl(baseline / f"{pair}.jsonl.gz")
    prior = read_jsonl(previous / f"{pair}.jsonl.gz")
    decisions, base_table = replay_pair(pair, originals, original_rows, repairs, rescored, old_metrics)
    if len(decisions) != len(prior):
        raise ValueError(f"Unexpected previous coverage: {pair}")
    for current, old in zip(decisions, prior):
        if any(current[k] != old[k] for k in ("task_id", "gold", "before", "replaced_cot_ids")):
            raise ValueError(f"Previous replay used a different candidate pool: {pair}")
        model = pair.split("-")[0]
        current["extended_cot_ids"] = [i for i in current["replaced_cot_ids"]
                                       if (model, current["task_id"], i) in extension_keys]
        current["at_1024"] = current.pop("before")
        current["at_8192"] = old["after"]
        current["at_16384"] = current.pop("after")
        current.pop("replaced_cot_ids")
        if not current["extended_cot_ids"] and current["at_8192"] != current["at_16384"]:
            raise ValueError(f"An untouched question changed: {current['task_id']}")
    table = []
    for row in base_table:
        arm = row["arm"]
        previous_row = previous_metrics[pair, arm]
        before = [r["at_8192"][arm]["correct"] for r in decisions]
        after = [r["at_16384"][arm]["correct"] for r in decisions]
        if int(previous_row["after_correct"]) != sum(before):
            raise ValueError(f"Previous correct count mismatch: {pair} {arm}")
        row = {
            "combination": pair, "arm": arm, "questions": row["questions"],
            **{f"at_1024_{k}": row[f"before_{k}"] for k in FIELDS},
            **{f"at_8192_{k}": float(previous_row[f"after_{k}"]) if k == "accuracy"
               else int(previous_row[f"after_{k}"]) for k in FIELDS},
            **{f"at_16384_{k}": row[f"after_{k}"] for k in FIELDS},
            "wrong_to_correct": sum(not x and y for x, y in zip(before, after)),
            "correct_to_wrong": sum(x and not y for x, y in zip(before, after)),
        }
        table.append(row)
    return decisions, table


def write_report(path, summary, table):
    lines = [
        "# GPQA Diamond 16,384 token 补跑", "",
        "将 8,192 轮仍以长度上限结束的 Qwen 1 条、Llama 92 条按原题号、候选编号和种子重新生成。"
        "两套 PRM 各为这 93 条打一次完整步分，原池其他 3,867 条候选及其步分复用。"
        "四个组合沿用 198 题和七种规则。表中 token 和 PRM 次数按回放实际使用的候选计算。", "",
        "| 模型 | 8,192 触顶 | 16,384 触顶 | 补跑候选无答案（前 → 后） | 并发上限 | KV 抢占 | 生成秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m, c in summary["counts"].items():
        p = summary["profiles"][m]
        lines.append(f"| {m} | {c['at_8192']} | {c['at_16384']} | "
                     f"{c['missing_at_8192']} → {c['missing_at_16384']} | "
                     f"{p['worker_limit']} | {p.get('preemptions', 0)} | {p.get('seconds', 0):.1f} |")
    lines += [
        "", "| 组合 | 规则 | 正确率（8K → 16K） | 总 token（8K → 16K） | PRM 次数（8K → 16K） | 翻对 / 翻错 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in table:
        lines.append(f"| {PAIR_LABELS[r['combination']]} | {ARMS[r['arm']]} | "
                     f"{r['at_8192_accuracy']:.2%} → {r['at_16384_accuracy']:.2%} | "
                     f"{r['at_8192_total_tokens']:,} → {r['at_16384_total_tokens']:,} | "
                     f"{r['at_8192_prm_calls']:,} → {r['at_16384_prm_calls']:,} | "
                     f"{r['wrong_to_correct']} / {r['correct_to_wrong']} |")
    fence = chr(96) * 3
    lines += [
        "", "## 复现", "",
        "沿用上一轮的 vLLM 模型、采样参数和端口，服务端设 max-num-seqs=16。"
        "客户端按实测 KV 缓存与单请求最大长度计算并发。以下命令读取已发布的 8,192 归档，"
        "在相应模型服务就绪后执行对应的生成命令。", "",
        fence + "sh",
        "tool=experiments/general-ttc/gpqa-replay",
        "baseline=experiments/general-ttc/results/gpqa-diamond-e2-replay",
        "previous=experiments/general-ttc/results/gpqa-diamond-truncation-repair",
        'python "$tool/extend_repair.py" generate --model qwen --engine-log qwen-vllm.log --max-num-seqs 16 --baseline "$baseline" --previous "$previous" --checkpoints work/extension/checkpoints',
        'python "$tool/extend_repair.py" generate --model llama --engine-log llama-vllm.log --max-num-seqs 16 --baseline "$baseline" --previous "$previous" --checkpoints work/extension/checkpoints',
        'python "$tool/extend_repair.py" merge --baseline "$baseline" --previous "$previous" --checkpoints work/extension/checkpoints --output work/extension/merged',
        'python "$tool/score.py" --scorer versa --models "$VERSA_MODELS" --max-context 32768 --pool-dir work/extension/merged --output-dir work/extension/scores --candidate-selection work/extension/merged/selection.json',
        'python "$tool/score.py" --scorer dprm --models "$DPRM_MODELS" --max-context 32768 --pool-dir work/extension/merged --output-dir work/extension/scores --candidate-selection work/extension/merged/selection.json',
        'python "$tool/compare_extension.py" --baseline "$baseline" --previous "$previous" --run-dir work/extension --output work/extension/results',
        fence, "",
        "离线复算时将 run-dir 指向本目录。[comparison.csv](comparison.csv) 包含 1,024、8,192、16,384 "
        "三轮指标。[extension-summary.json](extension-summary.json) 保存新增生成和重新打分的实际 token。"
        "四份组合 JSONL 保存 792 条逐题记录，[SHA256SUMS](SHA256SUMS) 可验证归档。", "",
    ]
    path.write_bytes("\n".join(lines).encode())


def run(baseline, previous, inputs, output):
    if output.resolve() in (baseline.resolve(), previous.resolve(), inputs.resolve()):
        raise ValueError("Choose an output directory separate from the archives and run inputs")
    verify_baseline(baseline)
    previous_index = verified_index(previous)
    summary_path = inputs / "extension-summary.json"
    archive = json.loads(summary_path.read_bytes()) if summary_path.is_file() else None
    if archive is not None and archive["previous_sha256sums"] != previous_index:
        raise ValueError("The extension archive uses a different 8,192-token replay")
    merged = inputs if archive else inputs / "merged"
    _, targets = extension_targets(baseline, previous)
    final, selection, counts = load_extensions(merged, targets)
    extension_scores, metadata, pools = load_replacement_scores(baseline, inputs, archive, final, selection)
    originals, repaired, old_selection, _ = load_replacements(baseline, previous)
    prior_summary = json.loads((previous / "repair-summary.json").read_bytes())
    prior_scores, _, _ = load_replacement_scores(baseline, previous, prior_summary, repaired, old_selection)
    old_metrics = csv_index(baseline / "comparison.csv")
    previous_metrics = csv_index(previous / "comparison.csv")
    output.mkdir(parents=True, exist_ok=True)
    table = []
    for pair in GATES:
        scorer = pair.split("-")[1]
        decisions, comparison = replay_extension(
            pair, baseline, previous, originals, {**repaired, **final},
            {**prior_scores[scorer], **extension_scores[scorer]}, old_metrics, previous_metrics, final.keys(),
        )
        write_jsonl(output / f"{pair}.jsonl.gz", decisions)
        table.extend(comparison)
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    summary = {
        "previous_sha256sums": previous_index, "max_tokens": CAP, "counts": counts,
        "profiles": archive["profiles"] if archive else {
            m: json.loads((inputs / f"checkpoints/{m}-profile.json").read_bytes()) for m in EXPECTED},
        "prm_metadata": metadata, "merged_pools_sha256": pools,
        "extension_prm_tokens": {m: sum(r["prm_input_tokens"] for r in g.values()) for m, g in extension_scores.items()},
        "extension_prm_calls": {m: sum(r["prm_calls"] for r in g.values()) for m, g in extension_scores.items()},
    }
    write_json(output / "extension-summary.json", summary)
    write_report(output / "README.md", summary, table)
    artifact_names = ["comparison.csv", "extension-summary.json", "README.md"]
    artifact_names += [f"{pair}.jsonl.gz" for pair in GATES]
    for name in ("extension-attempts.jsonl.gz", "selection.json"):
        shutil.copyfile(merged / name, output / name)
        artifact_names.append(name)
    for scorer, records in extension_scores.items():
        name = f"{scorer}-repair-scores.jsonl.gz"
        write_jsonl(output / name, ({**dict(zip(KEY_FIELDS, k)), **v} for k, v in sorted(records.items())))
        artifact_names.append(name)
    index = "".join(f"{sha256((output / name).read_bytes()).hexdigest()}  {name}\n"
                    for name in sorted(artifact_names))
    (output / "SHA256SUMS").write_bytes(index.encode())
    print(json.dumps(counts))
    for row in table:
        print(row["combination"], row["arm"], row["at_8192_correct"], row["at_16384_correct"],
              row["at_8192_total_tokens"], row["at_16384_total_tokens"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "previous", "run-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.baseline, args.previous, args.run_dir, args.output)
