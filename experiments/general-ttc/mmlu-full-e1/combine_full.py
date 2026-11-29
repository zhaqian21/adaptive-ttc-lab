"""Validate and combine archived and new E1 results on the full MMLU-Pro test split."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
from string import ascii_uppercase
import unicodedata

from prepare_full import ARCHIVE_COMMIT, PARQUET_SHA256, SOURCE_REVISION, read_datasets, task_id, write_json


ARCHIVE_INDEX = "523b576d4836dcdef525e5b77e1e8248f3d25617287a4722a6ff7e929fbeb6ac"
EXPECTED = {"qwen": (726, "published-qwen25"), "llama": (642, "published-llama31")}
PLAN_FIELDS = ("method", "outer_k", "seed", "max_tokens", "search_steps", "fixed_strategy",
               "generator", "scorer", "code_revision")
COST_FIELDS = ("generator_calls", "input_tokens", "output_tokens", "prm_calls", "prm_input_tokens")
SCORE_FILE = "predictions.jsonl"
CATEGORY_LABELS = {
    "biology": "生物", "business": "商业", "chemistry": "化学", "computer science": "计算机",
    "economics": "经济", "engineering": "工程", "health": "健康与医学", "history": "历史",
    "law": "法律", "math": "数学", "other": "其他", "philosophy": "哲学", "physics": "物理",
    "psychology": "心理学",
}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def prior_index(archive):
    raw = (archive / "SHA256SUMS").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != ARCHIVE_INDEX:
        raise ValueError("Use the pinned PR #45 archive")
    return {(name[2:] if name.startswith("./") else name): digest for digest, name in (line.split() for line in raw.decode().splitlines())}


def verify_archived_file(path, archive, index):
    contents = path.read_bytes()
    if path.suffix != ".gz":
        contents = contents.replace(b"\r\n", b"\n")
    if sha256(contents).hexdigest() != index[path.relative_to(archive).as_posix()]:
        raise ValueError(f"Historical file checksum differs: {path}")


def prediction_bytes(directory):
    raw = directory / SCORE_FILE
    if raw.is_file():
        return raw.read_bytes()
    compressed = directory / f"{SCORE_FILE}.gz"
    if compressed.is_file():
        return gzip.decompress(compressed.read_bytes())
    question_ids = json.loads((directory / "config.json").read_bytes())["questions"]
    chunks = []
    for qid in question_ids:
        name = sha256(qid.encode()).hexdigest()[:20] + ".json"
        row = json.loads((directory / "questions" / name).read_bytes())
        chunks.append((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    return b"".join(chunks)


def normalized_rows(data, expected):
    rows = list(map(json.loads, data.splitlines()))
    by_id = {r["task_id"]: r for r in rows}
    if len(rows) != len(by_id) or by_id.keys() != expected.keys():
        raise ValueError("Missing or duplicate prediction IDs")
    for id_, row in by_id.items():
        target = expected[id_]
        pred = row["prediction"]
        limits = ascii_uppercase[:len(target["options"])]
        if pred is not None and (not isinstance(pred, str) or len(pred) != 1 or pred not in limits):
            raise ValueError(f"Invalid stored prediction in {id_}")
        event, = row["events"]
        digest = sha256(f"0:{id_}:direct:0".encode()).digest()
        expected_seed = int.from_bytes(digest[:4], "big") % (2**31)
        if (row["gold"] != target["answer"] or row["category"] != target["category"]
                or row["correct"] != (pred == row["gold"]) or row["generator_calls"] != 1
                or row["prm_calls"] or row["prm_input_tokens"] or event["kind"] != "generation"
                or event["purpose"] != "complete" or event["seed"] != expected_seed
                or event["usage"]["prompt_tokens"] != row["input_tokens"]
                or event["usage"]["completion_tokens"] != row["output_tokens"]
                or not 0 <= row["output_tokens"] <= 1024):
            raise ValueError(f"Invalid E1 record in {id_}")
    return by_id


def align_legacy(old, official):
    a = list(map(normalize, old["options"]))
    b = list(map(normalize, official["options"]))
    if (old["category"] != official["category"] or normalize(old["question"]) != normalize(official["question"])
            or Counter(a) != Counter(b)):
        raise ValueError(f"Archived question does not match official item {official['question_id']}")
    if a == b:
        return {ascii_uppercase[i]: ascii_uppercase[i] for i in range(len(a))}
    if len(set(a)) != len(a):
        raise ValueError(f"Cannot unambiguously align duplicated options in {official['question_id']}")
    return {ascii_uppercase[i]: ascii_uppercase[b.index(text)] for i, text in enumerate(a)}


def metrics(rows):
    correct = sum(r["correct"] for r in rows)
    return {
        "questions": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "invalid_answers": sum(r["prediction"] is None for r in rows),
        "at_output_cap": sum(r["output_tokens"] == 1024 for r in rows),
        **{field: sum(r[field] for r in rows) for field in COST_FIELDS},
    }


def gzip_write(path, data):
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
        out.write(data)


def validate_model(model, archive, index, manifest_digest, full, reused, new, run, output):
    old_dir = archive / "runs" / f"{model}-dprm" / "E1"
    new_dir = run / model
    for name in ("config.json", "summary.json", f"{SCORE_FILE}.gz"):
        verify_archived_file(old_dir / name, archive, index)
    old_config = json.loads((old_dir / "config.json").read_bytes())
    new_config = json.loads((new_dir / "config.json").read_bytes())
    if (new_config["manifest_sha256"] != manifest_digest or
            old_config["generator"] != EXPECTED[model][1] or
            any(old_config[k] != new_config[k] for k in PLAN_FIELDS)):
        raise ValueError(f"Historical and new E1 configurations disagree for {model}")
    old = {r["id"]: r for r in reused.values()}
    if (set(old_config["questions"]) != old.keys() or new_config["questions"] != list(new)):
        raise ValueError(f"Unexpected config question list for {model}")
    old_pred = normalized_rows(prediction_bytes(old_dir), old)
    if sum(r["correct"] for r in old_pred.values()) != EXPECTED[model][0]:
        raise ValueError(f"Original E1 results differ for {model}")
    new_raw = prediction_bytes(new_dir)
    new_pred = normalized_rows(new_raw, new)
    new_summary = json.loads((new_dir / "summary.json").read_bytes())
    check = metrics(list(new_pred.values()))
    for key in ("questions", "correct", "invalid_answers", *COST_FIELDS):
        if new_summary[key] != check[key]:
            raise ValueError(f"Raw prediction summary differs for {model}: {key}")

    rows = []
    for qid, official in sorted(full.items()):
        prior = reused.get(qid)
        record = old_pred[prior["id"]] if prior else new_pred[task_id(qid)]
        prediction = record["prediction"]
        metadata = {}
        if prior:
            mapping = align_legacy(prior, official)
            metadata = {"legacy_gold": record["gold"], "legacy_prediction": prediction,
                        "legacy_correct": record["correct"], "option_order_changed": any(k != v for k, v in mapping.items()),
                        "official_answer_changed": mapping[record["gold"]] != official["answer"]}
            prediction = mapping[prediction] if prediction else None
        rows.append({
            "question_id": qid, "task_id": record["task_id"], "category": official["category"],
            "origin": "reused-pr45" if prior else "new", "prediction": prediction, "gold": official["answer"],
            "correct": prediction == official["answer"], **{field: record[field] for field in COST_FIELDS},
            **metadata,
        })
    frozen = [r for r in rows if r["origin"] == "reused-pr45"]
    summary = {
        "legacy_correct": EXPECTED[model][0],
        "legacy_official_correct": sum(r["correct"] for r in frozen),
        "legacy_score_flips": [r["question_id"] for r in frozen if r["correct"] != r["legacy_correct"]],
        "legacy_official_answer_changed": [r["question_id"] for r in frozen if r["official_answer_changed"]],
        "legacy_option_order_changed": sum(r["option_order_changed"] for r in frozen),
        "new_elapsed_seconds": new_summary["elapsed_seconds"],
        "workers_by_segment": [r["workers"] for r in json.loads((new_dir / "runtime-segments.json").read_bytes())],
    }
    target = output / "runs" / model
    target.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "summary.json", "runtime-segments.json"):
        shutil.copyfile(new_dir / name, target / name)
    gzip_write(target / f"{SCORE_FILE}.gz", new_raw)
    return rows, summary


def write_report(output, summary, table):
    by_pair = {(r["model"], r["category"]): r for r in table}
    cols = ["all", *CATEGORY_LABELS]
    lines = [
        "# MMLU-Pro 全量 E1 基线", "",
        "Qwen2.5-7B-Instruct 和 Llama-3.1-8B-Instruct 各在官方 test 的 12,032 个题号上完成 E1。"
        "每个模型新增推理 10,632 题，复用 PR #45 dPRM 批次的 1,400 条 E1 预测。"
        "单次直接作答的输出上限是 1,024 token，生成输入沿用通用 E1 提示，PRM 调用为 0。", "",
        "| 领域 | 题数 | Qwen 答对数与正确率 | Llama 答对数与正确率 |",
        "|---|---:|---:|---:|",
    ]
    for category in cols:
        left, right = (by_pair[model, category] for model in EXPECTED)
        label = CATEGORY_LABELS.get(category, "总体")
        lines.append(f"| {label} | {left['questions']:,} | {left['correct']:,}（{left['accuracy']:.2%}） | "
                     f"{right['correct']:,}（{right['accuracy']:.2%}） |")
    lines += [
        "", "## 题单与旧结果对齐", "",
        f"- 官方 Parquet 锁定在 [Hugging Face 提交](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/{SOURCE_REVISION})。"
        f"原题单和预测取自 [PR #45](https://github.com/zhaqian21/adaptive-ttc-lab/tree/{ARCHIVE_COMMIT}/experiments/general-ttc/results/mmlu-pro-1400)。",
        "- 对旧题按官方题号连接。正规化空白后核对题干和选项集合，按选项文本把作答映射到官方选项字母。"
        f"其中 {summary['models']['qwen']['legacy_option_order_changed']} 道旧题的选项顺序有变，"
        "仍使用历史提示产生的作答。官方答案键与旧键实际指向不同选项的题号保存在汇总 JSON。"
        "原始字母和旧评分保存在逐题文件里。", "",
        "## 归档与复现", "",
        "- [comparison.csv](comparison.csv) 包含总体和 14 个领域的精确题量、正确题数、正确率和 token。",
        "- [predictions-full.jsonl.gz](predictions-full.jsonl.gz) 每个官方题号一行，含两个模型的作答和来源。"
        "runs 下保存两份新跑的原始生成记录和配置。",
        "- [summary.json](summary.json) 含数据版本、重用范围和按官方键重评前后的计数。[SHA256SUMS](SHA256SUMS) 校验归档。",
        "- 新题按官方题号升序，通过下文命令生成固定补集。已上传的原始预测可直接用同一合并脚本重算。", "",
        "需要 Python 和 PyArrow。下载锁定的官方 parquet，以及 VersaPRM 提交 "
        "[81a3c99](https://github.com/UW-Madison-Lee-Lab/VersaPRM/blob/81a3c993eb80c38ee3900405bee67405dd79f610/synth_cot_generation/data/mmlu_eval_questions.json)"
        " 中的原始评测题单。下列命令从仓库根目录运行。", "",
        "```sh",
        "root=experiments/general-ttc",
        "old=$root/results/mmlu-pro-1400",
        "new=$root/results/mmlu-pro-full-e1",
        'python "$root/mmlu-full-e1/prepare_full.py" mmlu-pro-test.parquet mmlu-eval.json "$old/mmlu-pro-1400.json.gz" mmlu-pro-new.json',
        'python "$root/mmlu-full-e1/combine_full.py" mmlu-pro-test.parquet mmlu-eval.json "$old" mmlu-pro-new.json "$new/runs" out',
        "```", "",
        "重新生成时，启动与旧归档相同的 vLLM 0.33.0 单卡 BF16 生成服务。服务参数为 "
        "max-model-len=32768、启用前缀缓存。Qwen 初始 96 并发阶段使用 max-num-seqs=112、"
        "max-num-batched-tokens=8192 和 0.60 显存比例。切换后设 max-num-seqs=288、"
        "max-num-batched-tokens=16384 和 0.92 显存比例，Qwen 256 并发，Llama 192 并发。"
        "对应模型就绪后执行以下命令，服务别名分别为 published-qwen25 和 published-llama31。", "",
        "```sh",
        'python "$root/run.py" --manifest mmlu-pro-new.json --output "runs/$model" --method E1 \x5c',
        '  --generator-url http://127.0.0.1:19520/v1 --generator-model "$alias" --seed 0 \x5c',
        '  --max-tokens 1024 --search-steps 2 --workers "$workers" --code-revision 2046e098ed83869a4d71fe772cc18b62336ac3de',
        "```", "",
    ]
    (output / "README.md").write_bytes("\n".join(lines).encode())


def combine(parquet, legacy, archive, manifest, runs, output):
    if output.resolve() in (archive.resolve(), runs.resolve(), runs.parent.resolve()):
        raise ValueError("Select a separate output directory")
    index = prior_index(archive)
    full, reused = read_datasets(parquet, legacy, archive / "mmlu-pro-1400.json.gz")
    raw = manifest.read_bytes()
    manifest_digest = sha256(raw).hexdigest()
    new = {r["id"]: r for r in json.loads(raw)["questions"]}
    expected = {task_id(qid): {**{k: r[k] for k in ("category", "question", "options", "answer")},
                               "id": task_id(qid)}
                for qid, r in sorted(full.items()) if qid not in reused}
    if new != expected or list(new) != list(expected):
        raise ValueError("Manifest does not contain the exact ordered official complement")

    output.mkdir(parents=True, exist_ok=True)
    results, table, model_meta = {}, [], {}
    for model in EXPECTED:
        rows, model_meta[model] = validate_model(model, archive, index, manifest_digest, full, reused, new, runs, output)
        results[model] = rows
        table.append({"model": model, "category": "all", **metrics(rows)})
        for category in CATEGORY_LABELS:
            table.append({"model": model, "category": category, **metrics([r for r in rows if r["category"] == category])})
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    lines = []
    for qwen, llama in zip(results["qwen"], results["llama"]):
        common = {k: qwen[k] for k in ("question_id", "task_id", "category", "gold", "origin")}
        if any(llama[k] != v for k, v in common.items()):
            raise ValueError(f"Model question identities differ: {common['question_id']}")
        lines.append(json.dumps({**common, **{m: {k: v for k, v in row.items() if k not in common}
                                              for m, row in (("qwen", qwen), ("llama", llama))}},
                                ensure_ascii=False, separators=(",", ":")))
    gzip_write(output / "predictions-full.jsonl.gz", ("\n".join(lines) + "\n").encode())
    summary = {
        "source_revision": SOURCE_REVISION, "source_parquet_sha256": PARQUET_SHA256,
        "legacy_commit": ARCHIVE_COMMIT, "legacy_index_sha256": ARCHIVE_INDEX,
        "total_questions": 12032, "reused_questions": 1400, "new_questions_per_model": 10632,
        "new_manifest_sha256": manifest_digest, "seed": 0, "max_tokens": 1024,
        "models": model_meta, "overall": [r for r in table if r["category"] == "all"],
    }
    write_json(output / "summary.json", summary)
    write_report(output, summary, table)
    names = sorted(path for path in output.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
    (output / "SHA256SUMS").write_bytes("".join(
        f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(output).as_posix()}\n" for path in names).encode())
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parquet", "legacy", "archive", "manifest", "runs", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    combine(args.parquet, args.legacy, args.archive, args.manifest, args.runs, args.output)
