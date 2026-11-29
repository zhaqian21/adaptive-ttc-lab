"""Sweep vote thresholds for calling a PRM on frozen MMLU-Pro E2 candidates."""

import argparse
from collections import Counter
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path

from archive_transfer import PAIR_LABELS, csv_rows, read_csv


SOURCE_COMMIT = "49a8485afe5050e8468e4266864e1e0b23e0d457"
SOURCE_INDEX_SHA256 = "3d55a0675cac66827539934b7871c83e2ae6839f8ef2ea36b37f71119ace2ccd"
SOURCE_DIR = Path(__file__).resolve().parents[1] / "results" / "mmlu-pro-e2-same-pool"
PAIRS = ("qwen-versa", "llama-versa", "qwen-dprm", "llama-dprm")
THRESHOLDS = tuple(product(range(11), repeat=2))
ALL_VOTE = (0, 0)
ALL_PRM = (10, 10)
TOKEN_FIELDS = ("input_tokens", "output_tokens", "prm_input_tokens")
ENDPOINT_FIELDS = ("questions", "correct", "early_stopped", "generator_calls", *TOKEN_FIELDS,
                   "total_tokens", "prm_calls")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def verify_source(source):
    manifest = (source / "SHA256SUMS").read_bytes()
    # Git on Windows can check tracked text files out with CRLF.
    if sha256(manifest.replace(b"\r\n", b"\n")) != SOURCE_INDEX_SHA256:
        raise ValueError("Source checksum index does not match the pinned PR #49 commit")
    checksums = {name: digest for digest, name in
                 (line.split() for line in manifest.decode("utf-8").splitlines())}
    names = ["comparison.csv", *(f"{pair}.jsonl.gz" for pair in PAIRS)]
    for name in names:
        data = (source / name).read_bytes()
        if name == "comparison.csv":
            data = data.replace(b"\r\n", b"\n")
        if sha256(data) != checksums[name]:
            raise ValueError(f"Source checksum mismatch: {name}")
    return {name: checksums[name] for name in names}


def replay_question(row):
    vote = row["outcomes"]["stop5-vote"]
    prm = row["outcomes"]["stop5-min"]
    answers = row["candidate_answers"]
    early = bool(answers[0]) and len(set(answers[:5])) == 1
    count = 5 if early else 10
    vote_counts = Counter(a for a in answers[:count] if a)
    expected_vote = max(vote_counts, key=vote_counts.get, default=None)
    if (
        len(answers) != 10 or dict(vote_counts) != row["majority_vote_counts"]
        or vote["prediction"] != expected_vote
        or any(result["early_stopped"] != early or result["generator_calls"] != count for result in (vote, prm))
        or any(vote[key] != prm[key] for key in ("input_tokens", "output_tokens"))
        or vote["prm_calls"] or vote["prm_input_tokens"]
        or (early and (prm["prm_calls"] or prm["prm_input_tokens"] or prm["prediction"] != expected_vote))
        or any(result["correct"] != (result["prediction"] == row["gold"]) for result in (vote, prm))
    ):
        raise ValueError(f"Source replay outcomes disagree: {row['task_id']}")

    top_two = sorted(vote_counts.values(), reverse=True)[:2]
    leading, runner_up = (top_two + [0, 0])[:2]
    gap = leading - runner_up
    return {
        "task_id": row["task_id"],
        "category": row["category"],
        "gold": row["gold"],
        "early_stopped": early,
        "vote_counts": dict(vote_counts),
        "leading_votes": leading,
        "runner_up_votes": runner_up,
        "vote_margin": gap,
        "majority": vote,
        "minimum_step": prm,
        "routes": "".join(
            "E" if early else "V" if leading >= min_votes and gap >= min_gap else "P"
            for min_votes, min_gap in THRESHOLDS
        ),
    }


def replay_pair(source, output, pair, expected):
    totals = {rule: Counter() for rule in THRESHOLDS}
    identities = []
    tokens = Counter()
    name = f"{pair}.jsonl.gz"
    with gzip.open(source / name, "rt", encoding="utf-8") as handle, (output / name).open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            for line in handle:
                row = replay_question(json.loads(line))
                identities.append((row["task_id"], row["category"], row["gold"]))
                early = row["early_stopped"]
                vote, prm = row["majority"], row["minimum_step"]
                tokens.update({key: vote[key] for key in ("input_tokens", "output_tokens", "generator_calls")})
                for rule, route in zip(THRESHOLDS, row["routes"]):
                    stats = totals[rule]
                    chosen = prm if route == "P" else vote
                    stats["correct"] += chosen["correct"]
                    stats["early_stopped"] += early
                    stats["voted_after_disagreement"] += route == "V"
                    stats["prm_routed"] += route == "P"
                    stats["prm_calls"] += chosen["prm_calls"]
                    stats["prm_input_tokens"] += chosen["prm_input_tokens"]
                compressed.write((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))

    questions = len(identities)
    if questions != 1400 or len({item[0] for item in identities}) != questions:
        raise ValueError(f"Unexpected question count: {pair}")
    reference = totals[ALL_PRM]
    results = []
    for (min_votes, min_gap), stats in totals.items():
        results.append({
            "combination": pair,
            "minimum_leading_votes": min_votes,
            "minimum_vote_margin": min_gap,
            "questions": questions,
            **tokens,
            **stats,
            "accuracy": stats["correct"] / questions,
            "total_tokens": sum(stats[key] + tokens[key] for key in TOKEN_FIELDS),
            "correct_delta_vs_full_prm": stats["correct"] - reference["correct"],
            "token_saving_vs_full_prm": reference["prm_input_tokens"] - stats["prm_input_tokens"],
            "prm_call_saving_vs_full_prm": reference["prm_calls"] - stats["prm_calls"],
        })

    for gate, arm in ((ALL_VOTE, "stop5-vote"), (ALL_PRM, "stop5-min")):
        result = results[THRESHOLDS.index(gate)]
        if any(result[field] != int(expected[pair, arm][field]) for field in ENDPOINT_FIELDS):
            raise ValueError(f"Threshold endpoint does not match the PR #49 summary: {pair} {arm}")
    return identities, results


def selected_points(rows):
    all_vote = rows[THRESHOLDS.index(ALL_VOTE)]
    full_prm = rows[THRESHOLDS.index(ALL_PRM)]

    def cost(row):
        return (row["prm_calls"], row["total_tokens"], -row["correct"],
                row["minimum_leading_votes"], row["minimum_vote_margin"])

    same_accuracy = min((row for row in rows if row["correct"] >= full_prm["correct"]), key=cost)
    one_point = min((row for row in rows if row["correct"] >= full_prm["correct"] - 14), key=cost)
    return (("纯多数票", all_vote), ("全分歧题 PRM", full_prm),
            ("至少持平全 PRM", same_accuracy), ("最多低 1 个百分点", one_point))


def write_report(output, points):
    lines = [
        "# MMLU-Pro E2 按票差调用 PRM", "",
        "四个组合各用 PR #49 冻结的 1,400 道题以及本轮 E2 基线的同一批十条候选。"
        "前五条给出同一个有效答案时早停。其余题到第十条时统计有效答案的票数。",
        "最高票数与前两名票差均达到各自门槛时选多数票，否则用原 PRM 最低步分。"
        "只有一个有效选项获得投票时第二名记零票。所有候选均无有效答案时最高票数和票差都记零。"
        "多数票平票取并列答案中最先出现者。",
        "两道门槛各扫 0–10，端点 0/0 等于纯多数票，10/10 等于对所有分歧题使用 PRM。"
        "总 token 含生成输入、生成输出和所选 PRM 的输入。所有阈值共享生成成本，"
        "开销根据归档的请求回算。",
        "", "## 同池回放的阈值对比", "",
        "每种准确率条件先选 PRM 调用最少的阈值，依次用总 token、正确数和门槛数值打破平局。"
        "1 个百分点对应 14 道题。",
        "",
        "| 组合 | 条件 | 最低领先票数 | 最低票差 | 正确率（答对数） | 总 token | PRM 调用 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in points:
        lines.append(
            f"| {PAIR_LABELS[row['combination']]} | {label} | "
            f"{row['minimum_leading_votes']} | {row['minimum_vote_margin']} | "
            f"{row['accuracy']:.2%}（{row['correct']}） | {row['total_tokens']:,} | {row['prm_calls']:,} |"
        )
    fence = chr(96) * 3
    lines.extend([
        "", "## 复现与逐题结果", "",
        "用 Python 3.8 或更新版本在本 PR 的仓库根目录运行 [回放脚本](../../e2-transfer/replay_vote_gate.py)。"
        f"输入取自 [PR #49 的固定提交](https://github.com/zhaqian21/adaptive-ttc-lab/tree/{SOURCE_COMMIT}"
        "/experiments/general-ttc/results/mmlu-pro-e2-same-pool)。脚本检查输入校验和并复核两个端点的统计。",
        "", fence + "sh",
        "python -B experiments/general-ttc/e2-transfer/replay_vote_gate.py --output-dir replay-output",
        fence, "",
        "- [comparison.csv](comparison.csv) 有 484 条阈值对比，含逐项 token、PRM 调用数与相对全 PRM 的差异。",
        "- [rules.json](rules.json) 对应各组共用的 121 个阈值组合。"
        "每题的 routes 字符串按该文件的规则顺序排列，E 为前五条一致早停，V 为十条多数票，P 为十条最低步分。"
        "E 和 V 使用 majority 路径的预测与成本，P 使用 minimum_step。"
        "每题同时保存票数、票差和两路的预测、正确性与成本。",
        "- [Qwen + VersaPRM](qwen-versa.jsonl.gz)、[Llama + VersaPRM](llama-versa.jsonl.gz)、"
        "[Qwen + dPRM](qwen-dprm.jsonl.gz)、[Llama + dPRM](llama-dprm.jsonl.gz)"
        "各有 1,400 条逐题结果。",
        "- [sources.json](sources.json) 和 [SHA256SUMS](SHA256SUMS) 记录来源与输出校验值。", "",
    ])
    (output / "README.md").write_bytes("\n".join(lines).encode("utf-8"))


def run(source, output):
    checksums = verify_source(source)
    expected = {(row["combination"], row["arm"]): row for row in read_csv(source / "comparison.csv")}
    output.mkdir(parents=True, exist_ok=True)
    all_rows, points = [], []
    order = None
    for pair in PAIRS:
        identities, rows = replay_pair(source, output, pair, expected)
        if order is not None and order != identities:
            raise ValueError("Source question order or labels differ across combinations")
        order = identities
        all_rows.extend(rows)
        points.extend(selected_points(rows))
    csv_rows(output / "comparison.csv", all_rows)
    rules = [{"minimum_leading_votes": lead, "minimum_vote_margin": gap} for lead, gap in THRESHOLDS]
    sources = {"pull_request": 49, "commit": SOURCE_COMMIT,
               "checksum_index_sha256": SOURCE_INDEX_SHA256, "files": checksums}
    for name, value in (("rules.json", rules), ("sources.json", sources)):
        (output / name).write_bytes((json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    write_report(output, points)
    names = sorted([*(f"{pair}.jsonl.gz" for pair in PAIRS),
                    "comparison.csv", "rules.json", "sources.json", "README.md"])
    sums = "".join(f"{sha256((output / name).read_bytes())}  {name}\n" for name in names)
    (output / "SHA256SUMS").write_bytes(sums.encode("utf-8"))
    for label, row in points:
        print(row["combination"], row["minimum_leading_votes"], row["minimum_vote_margin"],
              row["correct"], row["total_tokens"], row["prm_calls"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.source_dir, args.output_dir)
