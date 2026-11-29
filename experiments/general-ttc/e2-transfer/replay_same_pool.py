"""Recompute five E2 policies using only each combination's fixed-K=10 baseline."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from archive_transfer import ARM_LABELS, PAIR_LABELS, csv_rows, expected_questions
from audit_transfer import ARMS, FIELDS, TOKENS, audit, load

# Reuse the same candidate ranking as the online general-TTC runner.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import Iteration, Trajectory


REPO = "zhaqian21/adaptive-ttc-lab"
RAW = f"https://raw.githubusercontent.com/{REPO}"
ONLINE = "mmlu-pro-e2-online"
TRANSFER = "mmlu-pro-e2-transfer"
VOTE_ARM = "stop5-vote"
REPLAY_LABELS = {**ARM_LABELS, VOTE_ARM: "五条一致早停＋多数票"}
ARCHIVES = {
    ONLINE: (46, "275f76459db89fab7ceca84b46d8f0373d224513"),
    TRANSFER: (47, "2ab98836aef79ada63fdf6d327ac1622648205d8"),
}
PAIRS = (
    ("qwen-versa", TRANSFER, "runs/qwen-versa/k10-mean"),
    ("llama-versa", TRANSFER, "runs/llama-versa/k10-mean"),
    ("qwen-dprm", ONLINE, "runs/k10-mean"),
    ("llama-dprm", TRANSFER, "runs/llama-dprm/k10-mean"),
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def download(url):
    with urlopen(url, timeout=90) as response:
        return response.read()


def replay_row(source):
    candidates = [
        Trajectory(steps=tuple(c["steps"]), answer=c["answer"], step_scores=tuple(c["step_scores"]))
        for c in source["candidates"]
    ]
    usage = [e["usage"] for e in source["events"] if e["kind"] == "generation"]
    rankings = {
        rule: candidates.index(Iteration.rank(candidates, prefer_answers=True, aggregation=rule)[0])
        for rule in ("mean", "min")
    }

    outcomes = {}
    first = candidates[0].answer
    for name, (rule, agreement) in ARMS.items():
        stop = bool(agreement and first and all(c.answer == first for c in candidates[:agreement]))
        selected = 0 if stop else rankings[rule]
        generated = usage[:agreement] if stop else usage
        prediction = candidates[selected].answer
        outcomes[name] = {
            "prediction": prediction,
            "selected_candidate_index": selected,
            "correct": prediction == source["gold"],
            "early_stopped": stop,
            "generator_calls": len(generated),
            "input_tokens": sum(g["prompt_tokens"] for g in generated),
            "output_tokens": sum(g["completion_tokens"] for g in generated),
            "prm_input_tokens": 0 if stop else source["prm_input_tokens"],
            "prm_calls": 0 if stop else source["prm_calls"],
        }

    answers = [c.answer for c in candidates]
    early = outcomes["stop5-mean"]
    votes = Counter(a for a in answers[:early["generator_calls"]] if a)
    # Counter preserves first appearance, so a tie favors the earliest tied answer.
    majority = max(votes, key=votes.get, default=None)
    outcomes[VOTE_ARM] = {
        **early,
        "prediction": majority,
        "selected_candidate_index": answers.index(majority) if majority is not None else None,
        "correct": majority == source["gold"],
        "prm_input_tokens": 0,
        "prm_calls": 0,
    }

    baseline = outcomes["k10-mean"]
    if (baseline["selected_candidate_index"], baseline["prediction"]) != (source["selected"], source["prediction"]):
        raise ValueError(f"Replay did not reproduce archived choice: {source['task_id']}")
    return {
        "task_id": source["task_id"],
        "category": source["category"],
        "gold": source["gold"],
        "candidate_answers": answers,
        "majority_vote_counts": dict(votes),
        "candidate_mean_step_scores": [c.aggregate("mean") for c in candidates],
        "candidate_min_step_scores": [c.aggregate("min") for c in candidates],
        "outcomes": outcomes,
    }


def audited_replay(pair, base_url, checksums, expected, replay_question):
    name, _, folder = pair
    paths = {f"{folder}/{filename}" for filename in ("config.json", "summary.json")}
    shards = sorted(
        path for path in checksums
        if path.startswith(folder + "/predictions") and path.endswith(".jsonl.gz")
    )
    if len(shards) != (1 if folder == "runs/k10-mean" else 4):
        raise ValueError(f"Unexpected number of prediction shards for {name}")
    paths.update(shards)

    def checked(path):
        data = download(base_url + path)
        if sha256(data) != checksums[path]:
            raise ValueError(f"Source checksum mismatch: {path}")
        return path, data

    with ThreadPoolExecutor(max_workers=4) as executor:
        files = dict(executor.map(checked, sorted(paths)))

    rows = []

    def originals():
        for shard in shards:
            with gzip.GzipFile(fileobj=io.BytesIO(files[shard])) as handle:
                for line in handle:
                    source = json.loads(line)
                    rows.append(replay_question(source))
                    yield source

    with TemporaryDirectory(prefix="e2-baseline-audit-") as temporary:
        run = Path(temporary)
        for filename in ("config.json", "summary.json"):
            (run / filename).write_bytes(files[f"{folder}/{filename}"])
        observed, correctness = audit(run, "k10-mean", originals(), expected, load(run / "config.json"))

    return rows, observed, correctness, {path: checksums[path] for path in sorted(paths)}


def replay_pair(pair, base_url, checksums, expected):
    name, _, _ = pair
    rows, observed, correctness, used = audited_replay(pair, base_url, checksums, expected, replay_row)
    comparisons = []
    for arm in REPLAY_LABELS:
        outcomes = [row["outcomes"][arm] for row in rows]
        totals = {field: sum(outcome[field] for outcome in outcomes) for field in FIELDS}
        comparisons.append({
            "combination": name,
            "arm": arm,
            "questions": len(rows),
            **totals,
            "accuracy": totals["correct"] / len(rows),
            "total_tokens": sum(totals[k] for k in TOKENS),
            "incorrect_to_correct_vs_baseline": sum(
                not correctness[row["task_id"]] and outcome["correct"]
                for row, outcome in zip(rows, outcomes)
            ),
            "correct_to_incorrect_vs_baseline": sum(
                correctness[row["task_id"]] and not outcome["correct"]
                for row, outcome in zip(rows, outcomes)
            ),
        })

    if any(comparisons[0][key] != observed[key] for key in (*FIELDS, "total_tokens", "accuracy")):
        raise ValueError(f"Replay could not reproduce archived baseline totals for {name}")
    return rows, comparisons, used


def write_report(path, comparisons):
    lines = [
        "# MMLU-Pro E2 同池消融",
        "",
        "每个组合都用本轮固定 10 条＋平均步分的 1,400 题候选及原始 PRM 步分回放五种规则。",
        "Qwen + dPRM 取自 [PR #46](https://github.com/zhaqian21/adaptive-ttc-lab/pull/46)，"
        "其余组合取自 [PR #47](https://github.com/zhaqian21/adaptive-ttc-lab/pull/47)。",
        "若前五条均给出同一个有效答案，早停组返回该答案，其开销为前五条的生成输入和输出。"
        "有分歧时保留全部十条。平均和最低步分沿用原 PRM 开销，两种规则均优先选有效答案。",
        "多数票按有效答案的出现次数选优，最高票数并列时取最先出现的并列答案。"
        "若所有候选答案均为空，多数票返回空预测。多数票组全程零次 PRM 调用。",
        "总 token 包含生成输入、生成输出和 PRM 输入。成本是按归档请求回算的用量。",
        "",
        "| 组合 | 规则 | 正确率（答对题数） | 总 token | PRM 调用 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in comparisons:
        lines.append(
            f"| {PAIR_LABELS[row['combination']]} | {REPLAY_LABELS[row['arm']]} | "
            f"{row['accuracy']:.2%}（{row['correct']}） | {row['total_tokens']:,} | {row['prm_calls']:,} |"
        )
    fence = chr(96) * 3
    lines.extend([
        "", "## 复现与逐题结果", "",
        "在仓库根目录用 Python 3.8 或更新版本运行 [回放脚本](../../e2-transfer/replay_same_pool.py)。"
        "脚本下载固定提交的归档并验证 SHA-256，核对冻结题单、十条候选顺序、"
        "PRM 步分和原基线的逐题预测及汇总。",
        "", fence + "sh",
        "python -B experiments/general-ttc/e2-transfer/replay_same_pool.py --output-dir replay-output",
        fence, "",
        "- [comparison.csv](comparison.csv) 含 token 分项、早停数和相对基线翻转数。",
        "- [sources.json](sources.json) 记录源 PR、固定提交、归档文件和 SHA-256。",
        "- [Qwen + VersaPRM](qwen-versa.jsonl.gz)、[Llama + VersaPRM](llama-versa.jsonl.gz)、"
        "[Qwen + dPRM](qwen-dprm.jsonl.gz)、[Llama + dPRM](llama-dprm.jsonl.gz)"
        "各有 1,400 条逐题记录。每条包括十个候选答案、候选平均与最低步分、多数票票数，以及五种规则的预测和开销。"
        "所选候选的索引从零开始。多数票记录胜出答案首次出现的索引，空预测的索引为空。",
        "- [SHA256SUMS](SHA256SUMS) 用于核对生成的交付文件。", "",
    ])
    path.write_bytes("\n".join(lines).encode("utf-8"))


def load_sources():
    frozen_url = (
        f"{RAW}/{ARCHIVES[TRANSFER][1]}/experiments/general-ttc/results/mmlu-pro-1400/mmlu-pro-1400.json.gz"
    )
    frozen = download(frozen_url)
    expected = expected_questions(gzip.decompress(frozen))
    sources = {"frozen_questions": {"url": frozen_url, "sha256": sha256(frozen)}, "archives": {}}
    archives = {}
    for name, (pr, commit) in ARCHIVES.items():
        url = f"{RAW}/{commit}/experiments/general-ttc/results/{name}/"
        manifest = download(url + "SHA256SUMS")
        entries = [line.split(maxsplit=1) for line in manifest.decode("utf-8").splitlines() if line.strip()]
        archives[name] = (url, {p[2:] if p.startswith("./") else p: h for h, p in entries})
        sources["archives"][name] = {
            "pull_request": pr, "commit": commit, "archive_url": url,
            "checksum_manifest_sha256": sha256(manifest), "files": {},
        }

    return expected, archives, sources


def run(output):
    expected, archives, sources = load_sources()
    with ThreadPoolExecutor(max_workers=len(PAIRS)) as executor:
        jobs = [executor.submit(replay_pair, pair, *archives[pair[1]], expected) for pair in PAIRS]
        results = [job.result() for job in jobs]
    order = [row["task_id"] for row in results[0][0]]
    if any([row["task_id"] for row in result[0]] != order for result in results[1:]):
        raise ValueError("Archived baseline question order differs across combinations")

    output.mkdir(parents=True, exist_ok=True)
    files = []
    comparisons = []
    for (name, archive, _), (rows, stats, used) in zip(PAIRS, results):
        path = output / f"{name}.jsonl.gz"
        with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            for row in rows:
                zipped.write((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))
        files.append(path)
        comparisons.extend(stats)
        sources["archives"][archive]["files"].update(used)
    csv_path = output / "comparison.csv"
    csv_rows(csv_path, comparisons)
    sources_path = output / "sources.json"
    sources_path.write_bytes((json.dumps(sources, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    report = output / "README.md"
    write_report(report, comparisons)
    files.extend((csv_path, sources_path, report))
    checksum_report = "".join(f"{sha256(path.read_bytes())}  {path.name}\n" for path in sorted(files))
    (output / "SHA256SUMS").write_bytes(checksum_report.encode("utf-8"))
    for row in comparisons:
        print(row["combination"], row["arm"], row["correct"], row["total_tokens"], row["prm_calls"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)
