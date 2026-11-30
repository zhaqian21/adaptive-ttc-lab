"""Replay early stopping, vote-gated scoring, and adaptive sampling on PR #59 pools."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import fmean
from string import ascii_uppercase
import sys
from unicodedata import normalize

import pyarrow.parquet as pq


FRAMEWORK = Path(__file__).resolve().parents[1]
N = 12032
HISTORICAL = 1400
CAP = 10
WINDOW = 5
COMPRESSED_STOP = 3
COMPRESSED_CAP = 5
SCORE_GAP = 0.05
SCORE_GAP_SWEEP = (0.02, SCORE_GAP, 0.10, 0.20, 0.40)
AC_THRESHOLD = 0.95
PAIRS = {
    "qwen-dprm": "Qwen + dPRM", "qwen-versa": "Qwen + VersaPRM",
    "llama-dprm": "Llama + dPRM", "llama-versa": "Llama + VersaPRM",
}
METHODS = {
    "esc": "ESC（2024 · ICLR）", "ac": "AC（2023 · EMNLP）",
    "stop5-vote": "五条早停＋多数票（无 PRM）",
    "stop5-mean": "五条早停＋PRM 平均步分（消融最低步分）",
    "stop5-min": "五条早停＋PRM 最低步分（完整方法）",
    "stop5-gate-min": "五条一致早停＋票差按需评分",
    "stop3-cap5-min": "三条早停＋最多五条＋PRM 最低步分",
    "stop3-cap10-min": "三条早停＋最多十条＋PRM 最低步分",
    "stop5-cap5-min": "五条早停＋最多五条＋PRM 最低步分",
    "stop3-score-gap-min": "三条早停＋按分差补样（0.05）",
}
# The PR #50 operating points also frozen for transfer in the GPQA study.
FROZEN_GATES = {"qwen-dprm": (0, 5), "qwen-versa": (7, 0), "llama-dprm": (0, 4), "llama-versa": (0, 3)}
GATE_COMMIT = "a7487998fe9115634771c6b675de080c6047b68a"
FULL_E1 = "8ea514bdcbd0f7fa11d0aba85152ff047b70b45f"
FULL_E2 = "573e3dfe0687162fb190138f9134eecb00a48494"
DATASET = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
DATASET_SHA = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
E1_SHA = "c0957ea133fd74d9e9c9ffeea753f2990ed7911efee09d716858638fec3f4fa1"
E2_INDEX = "c2601ffdc743c78e9c5c0631cecc1d8dcf66e37486cd070833c84fd5cca838a3"
FROZEN_SHA = "9246bdbb6f285f89babb74cbefa6cd3f8e443f79bf798130c867ab2d4b509dd0"
ONLINE = "mmlu-pro-e2-online"
TRANSFER = "mmlu-pro-e2-transfer"
HISTORY = {
    ONLINE: ("275f76459db89fab7ceca84b46d8f0373d224513", "705dd2798c924d8edf2c9693b3b800ce2e5993348d388c9149e842487e9db258"),
    TRANSFER: ("2ab98836aef79ada63fdf6d327ac1622648205d8", "2f0dc7bb2c83510426f9c42e4812e4df0d9c187a413fdec7aeb4b76f1a6636f6"),
}
TOKENS = ("input_tokens", "output_tokens", "prm_input_tokens")
COST = ("generator_calls", *TOKENS, "prm_calls")


def checked(path, digest):
    data = path.read_bytes()
    if path.suffix not in (".gz", ".parquet"):
        data = data.replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Input checksum mismatch: {path}")
    return data


def checksum_index(root, digest):
    return {name.removeprefix("./"): hash_value
            for hash_value, name in (line.split() for line in checked(root / "SHA256SUMS", digest).decode().splitlines())}


def jsonl_bytes(data):
    return [json.loads(line) for line in gzip.decompress(data).splitlines()]


def write_jsonl(path, rows):
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", mtime=0, fileobj=raw) as stream:
        for row in rows:
            stream.write((json.dumps(row, separators=(",", ":")) + "\n").encode())


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def read_history(framework, pair, frozen, audit):
    name = ONLINE if pair == "qwen-dprm" else TRANSFER
    root = framework / "results" / name
    folder = "runs/stop5-min" if name == ONLINE else f"runs/{pair}/stop5-min"
    index = checksum_index(root, HISTORY[name][1])
    selected_paths = [path for path in sorted(index) if path.startswith(folder + "/predictions") and path.endswith(".jsonl.gz")]
    if len(selected_paths) != (1 if name == ONLINE else 4):
        raise ValueError(f"Historical prediction shards are incomplete for {pair}")
    rows = [row for path in selected_paths for row in jsonl_bytes(checked(root / path, index[path]))]
    for path in (f"{folder}/config.json", f"{folder}/summary.json"):
        checked(root / path, index[path])
    config = json.loads((root / folder / "config.json").read_bytes())
    audit(root / folder, "stop5-min", rows, {k: (q["category"], q["answer"]) for k, q in frozen.items()}, config)
    return {r["task_id"]: r for r in rows}


def align_options(old, official):
    # Match PR #56's NFKC and whitespace normalization for historical options.
    def clean(text):
        return " ".join(normalize("NFKC", text).split())

    former, current = (list(map(clean, row["options"])) for row in (old, official))
    if (old["category"] != official["category"] or clean(old["question"]) != clean(official["question"])
            or Counter(former) != Counter(current)):
        raise ValueError(f"Historical question does not match official ID {official['question_id']}")
    letters = ascii_uppercase[:len(former)]
    if former == current:
        return dict(zip(letters, letters))
    if len(former) != len(set(former)):
        raise ValueError(f"Ambiguous historical options for {official['question_id']}")
    return {letter: letters[current.index(text)] for letter, text in zip(letters, former)}


def history_candidates(original, row, mapping):
    if mapping.get(original["prediction"]) != row["prediction"] or original["gold"] != row["legacy_gold"]:
        raise ValueError(f"Historical E2 result does not map to PR #59: {row['question_id']}")
    if any(original[k] != row[k] for k in (*COST, "early_stopped", "selected")):
        raise ValueError(f"Historical E2 usage differs from PR #59: {row['question_id']}")
    generation = [event["usage"] for event in original["events"] if event["kind"] == "generation"]
    scoring = {event["iteration"]: event for event in original["events"] if event["kind"] == "prm"}
    return [{
        "index": i, "answer": mapping.get(c["answer"]), "step_scores": c["step_scores"],
        "input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
        "prm_calls": int(i in scoring), "prm_input_tokens": scoring[i]["input_tokens"] if i in scoring else 0,
    } for i, (c, usage) in enumerate(zip(original["candidates"], generation))]


def majority(answers):
    votes = Counter(a for a in answers if a)
    winner = max(votes, key=votes.get, default=None)
    return answers.index(winner) if winner else None


def esc(answers):
    for start in range(0, len(answers), WINDOW):
        window = answers[start:start + WINDOW]
        if window[0] and window == [window[0]] * WINDOW:
            return start, start + WINDOW, "unanimous-window"
    if len(answers) != CAP:
        raise ValueError("ESC needs a missing candidate")
    return majority(answers), CAP, "vote-at-cap"


def ac(answers):
    votes = Counter()
    for count, answer in enumerate(answers, start=1):
        if not answer:
            continue
        votes[answer] += 1
        leaders = votes.most_common(2)
        leader, first = leaders[0]
        second = leaders[1][1] if len(leaders) == 2 else 0
        trials = first + second + 1
        posterior = sum(comb(trials, i) for i in range(first + 1)) / (2 ** trials)
        if posterior >= AC_THRESHOLD:
            return answers.index(leader), count, "beta-threshold"
    if len(answers) != CAP:
        raise ValueError("AC needs a missing candidate")
    return majority(answers), CAP, "vote-at-cap"


def answer_score_gap(candidates):
    """Measure the gap between the best trajectories for two distinct valid answers."""
    best_by_answer = {}
    for candidate in candidates:
        answer, scores = candidate["answer"], candidate["step_scores"]
        if answer and scores:
            score = min(scores)
            best_by_answer[answer] = max(score, best_by_answer.get(answer, score))
    best_scores = sorted(best_by_answer.values(), reverse=True)
    gap = best_scores[0] - best_scores[1] if len(best_scores) >= 2 else None
    return gap, len(best_scores)


def decisions(row, candidates, thresholds):
    answers = [candidate["answer"] for candidate in candidates]
    count = len(answers)
    unanimous = bool(answers[0]) and answers[:WINDOW] == [answers[0]] * WINDOW
    if (count != (WINDOW if unanimous else CAP) or row["early_stopped"] != unanimous
            or [c["index"] for c in candidates] != list(range(count))):
        raise ValueError(f"Unexpected candidate prefix at official ID {row['question_id']}")

    def rank(i, aggregate):
        c = candidates[i]
        return bool(c["answer"]), aggregate(c["step_scores"]) if c["step_scores"] else -1.0

    best = 0 if unanimous else max(range(count), key=lambda i: rank(i, min))

    def outcome(index, size, route, use_prm=False):
        prefix = candidates[:size]
        pred = answers[index] if index is not None else None
        return {"prediction": pred, "correct": pred == row["gold"], "selected_candidate_index": index,
                "route": route, "generator_calls": size,
                "input_tokens": sum(c["input_tokens"] for c in prefix),
                "output_tokens": sum(c["output_tokens"] for c in prefix),
                "prm_input_tokens": sum(c["prm_input_tokens"] for c in prefix) if use_prm else 0,
                "prm_calls": sum(c["prm_calls"] for c in prefix) if use_prm else 0}

    reference = outcome(best, count, "agreement" if unanimous else "prm", not unanimous)
    if (best != row["selected"] or any(row[k] != reference[k] for k in (*COST, "prediction", "correct"))):
        raise ValueError(f"PR #59 selection or usage did not reproduce at official ID {row['question_id']}")
    average = reference if unanimous else outcome(max(range(count), key=lambda i: rank(i, fmean)), count, "prm", True)
    vote = outcome(majority(answers), count, "agreement" if unanimous else "vote-at-cap")
    counts = sorted(Counter(a for a in answers if a).values(), reverse=True)
    leading, runner_up = (counts + [0, 0])[:2]
    margin = leading - runner_up
    min_leading, min_margin = thresholds
    use_vote = leading >= min_leading and margin >= min_margin
    gated = vote if unanimous or use_vote else reference
    first = answers[0]
    agree_three = bool(first) and answers[:COMPRESSED_STOP] == [first] * COMPRESSED_STOP
    stop_at_three = outcome(0, COMPRESSED_STOP, "agreement") if agree_three else None
    if unanimous:
        cap_at_five = reference
    else:
        best_five = max(range(COMPRESSED_CAP), key=lambda i: rank(i, min))
        cap_at_five = outcome(best_five, COMPRESSED_CAP, "prm", True)
    if stop_at_three:
        adaptive = stop_at_three
        score_gap, distinct_scored = None, None
    else:
        score_gap, distinct_scored = answer_score_gap(candidates[:COMPRESSED_CAP])
        if score_gap is not None and score_gap <= SCORE_GAP:
            adaptive = {**reference, "route": "prm-extended-to-ten"}
        else:
            adaptive = {**cap_at_five, "route": "prm-at-five"}
    return {"esc": outcome(*esc(answers)), "ac": outcome(*ac(answers)),
            "stop5-vote": vote, "stop5-mean": average, "stop5-min": reference,
            "stop5-gate-min": {**gated, "leading_votes": leading, "runner_up_votes": runner_up,
                               "vote_margin": margin},
            "stop3-cap5-min": stop_at_three or cap_at_five,
            "stop3-cap10-min": stop_at_three or reference,
            "stop5-cap5-min": cap_at_five,
            "stop3-score-gap-min": {**adaptive, "score_gap_at_five": score_gap,
                                    "distinct_scored_answers_at_five": distinct_scored}}


def metrics(combination, method, rows):
    count = len(rows)
    totals = {k: sum(r[k] for r in rows) for k in ("correct", *COST)}
    return {"combination": combination, "method": method, "questions": count, **totals,
            "accuracy": totals["correct"] / count, "total_tokens": sum(totals[k] for k in TOKENS)}


def sweep_score_gaps(pair, results):
    for threshold in SCORE_GAP_SWEEP:
        outcomes = []
        expanded = 0
        for result in results:
            rules = result["outcomes"]
            gap = rules["stop3-score-gap-min"]["score_gap_at_five"]
            if gap is not None and gap <= threshold:
                outcomes.append(rules["stop3-cap10-min"])
                expanded += 1
            else:
                outcomes.append(rules["stop3-cap5-min"])
        yield {**metrics(pair, "stop3-score-gap-min", outcomes),
               "score_gap_threshold": threshold, "expanded_questions": expanded}


def write_comparison(path, table):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def write_report(output, table, score_gap_table):
    totals = {(r["combination"], r["method"]): r for r in table}

    def cell(row):
        return f"{row['accuracy']:.2%}（{row['correct']:,}） / {row['total_tokens']:,} / {row['prm_calls']:,}"

    lines = ["# MMLU-Pro 全量早停基线同池回放", "",
             "每格依次为正确率（答对题数） / 总 token / PRM 调用次数。每个条件均为 12,032 题。", "",
             "| 组合 | E1 直接作答 | " + " | ".join(METHODS.values()) + " |",
             "|---|" + "---:|" * (len(METHODS) + 1)]
    for pair, label in PAIRS.items():
        model = pair.split("-")[0]
        values = [cell(totals[model, "e1"]), *(cell(totals[pair, method]) for method in METHODS)]
        lines.append("| " + " | ".join([label, *values]) + " |")
    lines += ["", "## 票差按需评分相比所有分歧题用最低步分", "",
              "| 组合 | 最低领先票数 / 最低票差 | 正确率变化（百分点 / 题） | 节省总 token | 节省 PRM 调用 |",
              "|---|---:|---:|---:|---:|"]
    for pair, label in PAIRS.items():
        full, gated = (totals[pair, method] for method in ("stop5-min", "stop5-gate-min"))
        delta = gated["correct"] - full["correct"]
        saved_tokens = full["total_tokens"] - gated["total_tokens"]
        saved_calls = full["prm_calls"] - gated["prm_calls"]
        lead, margin = FROZEN_GATES[pair]
        lines.append(f"| {label} | {lead} / {margin} | {100 * delta / N:+.2f} / {delta:+,} | "
                     f"{saved_tokens:,}（{saved_tokens / full['total_tokens']:.2%}） | "
                     f"{saved_calls:,}（{saved_calls / full['prm_calls']:.2%}） |")
    lines += ["", "## 三条早停后按 PRM 分差补样", "",
              "主表使用预设阈值 0.05。以下为全量同池回放的阈值对照，"
              "正确率变化和开销节省均相对 3/10。", "",
              "| 组合 | 分差阈值 | 补到十条的题 | 正确率 | 正确率变化（百分点） | 节省总 token | 节省 PRM 调用 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in score_gap_table:
        pair = row["combination"]
        full = totals[pair, "stop3-cap10-min"]
        lines.append(f"| {PAIRS[pair]} | {row['score_gap_threshold']:.2f} | {row['expanded_questions']:,} | "
                     f"{row['accuracy']:.2%} | {100 * (row['correct'] - full['correct']) / N:+.2f} | "
                     f"{1 - row['total_tokens'] / full['total_tokens']:.2%} | "
                     f"{1 - row['prm_calls'] / full['prm_calls']:.2%} |")
    lines += [
        "", "## 数据与规则", "",
        "- 新增 10,632 题使用 [PR #59](https://github.com/zhaqian21/adaptive-ttc-lab/pull/59) 的有序候选。"
        "历史 1,400 题恢复同一在线轮次的候选，Qwen + dPRM 来自 [PR #46](https://github.com/zhaqian21/adaptive-ttc-lab/pull/46)，"
        "其余来自 [PR #47](https://github.com/zhaqian21/adaptive-ttc-lab/pull/47)。旧候选按选项文本映射到官方字母。",
        "- E1 沿用 [PR #56](https://github.com/zhaqian21/adaptive-ttc-lab/pull/56) 的单次直接作答。"
        "校验六个条件的题号、领域、标准答案和新旧题划分，并逐题复核 PR #59 的最低步分结果与开销。",
        "- ESC 用连续非重叠五条窗口，命中一致即返回，最多十条。AC 使用前两名票数的 Beta 后验，阈值 0.95。"
        "达到上限时取多数票。五条一致早停＋多数票沿用最低步分方法的生成条数。空答案跳过，平票取最早出现的并列答案。"
        "[ESC，ICLR 2024](https://openreview.net/forum?id=ndR8Ytrzhh) · [AC，EMNLP 2023](https://aclanthology.org/2023.emnlp-main.761/)",
        "- 多数票列消融 PRM 选优。平均步分列消融最低步分，沿用原来的早停、候选和 PRM 步分，"
        "按每条候选的平均步分排名。PRM 排名优先考虑有效答案，平分时取最早候选。",
        "- 三条早停方案在前三条答案一致时直接返回，其余题使用前五条候选并按最低步分排序。"
        "前三条有分歧的题在原实验中均已生成完整十条并保存评分，可以按前五条的生成和 PRM 用量精确回放。",
        "- 3/10 对照只把一致检查提前到第三条，其余题补到十条。5/5 保留五条一致检查，"
        "前五条有分歧时直接从这五条里按 PRM 最低步分选优。两组分别测提前早停和压低候选上限。",
        "- 分差补样先检查前三条有效答案是否一致。分歧时给前五条打分，每条取最低步分，"
        "每个有效答案取其最高轨迹分。只有至少两个答案有分且前两名分差不超过阈值，才补到十条。"
        "扩样只计入第六到第十条的新 PRM 调用，沿用前五条分数。"
        "选优和平分规则与 3/10 一致。阈值结果均来自同一份题单，开销为回放统计。",
        "- 票差方案在前五条一致时直接返回。分歧题完成十条后，领先票数和票差同时满足门槛才用多数票。"
        "只有一个有效选项时第二名记零票。阈值沿用在 1,400 题上选择、用于跨题集迁移的「最多低 1 个百分点」四组阈值。"
        "全量题单原样复用阈值。[PR #50](https://github.com/zhaqian21/adaptive-ttc-lab/pull/50)",
        "- PR #59 的早停题只生成五条，回放规则均能在已有前缀内作出决定。"
        "总 token 取生成输入和输出及 PRM 输入之和。PRM 调用按实际需要评分的轨迹数统计。", "",
        "## 复现", "",
        "需要 Python 3.9 或更新版本和 PyArrow。从仓库根目录运行以下命令。"
        "PR #59 与历史在线归档均在此分支的父提交中。", "", "```sh",
        f"curl -fL 'https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/{DATASET}/data/test-00000-of-00001.parquet' -o mmlu-pro-test.parquet",
        f"curl -fL 'https://raw.githubusercontent.com/zhaqian21/adaptive-ttc-lab/{FULL_E1}/experiments/general-ttc/results/mmlu-pro-full-e1/predictions-full.jsonl.gz' -o e1-predictions-full.jsonl.gz",
        "python experiments/general-ttc/mmlu-full-e2/replay_vote_baselines.py --e1 e1-predictions-full.jsonl.gz --parquet mmlu-pro-test.parquet --output-dir replay-output",
        "```", "",
        "[全表 CSV](comparison.csv) 含精确 token 分项。[分差阈值 CSV](score_gap_sweep.csv) 含扩样题数和各阈值开销。"
        "[来源和规则](sources.json) 记录固定版本。"
        "[SHA256SUMS](SHA256SUMS) 复核全部输出。四份逐题归档各含 12,032 条，"
        "记录候选顺序、E1 预测和各策略的选答、正确性及开销。", "",
        " · ".join(f"[{label}]({pair}.jsonl.gz)" for pair, label in PAIRS.items()), "",
    ]
    (output / "README.md").write_bytes("\n".join(lines).encode())


def run(framework, e2, e1_path, parquet, output):
    sys.path.insert(0, str(framework / "e2-transfer"))
    from audit_transfer import audit

    checked(parquet, DATASET_SHA)
    official = {r["question_id"]: r for r in pq.read_table(
        parquet, columns=["question_id", "category", "answer", "question", "options"]).to_pylist()}
    e1 = jsonl_bytes(checked(e1_path, E1_SHA))
    ids = [r["question_id"] for r in e1]
    if len(ids) != len(set(ids)) or set(ids) != official.keys() or len(ids) != N:
        raise ValueError("E1 and the official test set differ")
    for r in e1:
        q = official[r["question_id"]]
        if (r["category"], r["gold"]) != (q["category"], q["answer"]):
            raise ValueError(f"E1 does not match the official category or answer: {r['question_id']}")
        if any(r[m]["correct"] != (r[m]["prediction"] == r["gold"]) for m in ("qwen", "llama")):
            raise ValueError(f"E1 correctness differs from the recorded answer: {r['question_id']}")
    manifest = gzip.decompress((framework / "results/mmlu-pro-1400/mmlu-pro-1400.json.gz").read_bytes())
    if sha256(manifest).hexdigest() != FROZEN_SHA:
        raise ValueError("Unexpected historical frozen manifest")
    frozen = {q["id"]: q for q in json.loads(manifest)["questions"]}
    index = checksum_index(e2, E2_INDEX)
    reference = json.loads(checked(e2 / "summary.json", index["summary.json"]))
    expected = {r["pair"]: r for r in reference["overall"] if r["cohort"] == "combined-12032"}
    table = [metrics(model, "e1", [row[model] for row in e1]) for model in ("qwen", "llama")]
    score_gap_table = []
    reordered = set()
    output.mkdir(parents=True, exist_ok=True)
    for pair in PAIRS:
        name = f"runs/{pair}/predictions.jsonl.gz"
        published = jsonl_bytes(checked(e2 / name, index[name]))
        prior = read_history(framework, pair, frozen, audit)
        if [r["question_id"] for r in published] != ids:
            raise ValueError(f"PR #59 and PR #56 question IDs or order differ: {pair}")
        model = pair.split("-")[0]
        results = []
        for row, base in zip(published, e1):
            new = row["origin"] == "new"
            qid = row["question_id"]
            if (row["gold"], row["category"], new) != (base["gold"], base["category"], base["origin"] == "new"):
                raise ValueError(f"Question cohort or gold answer differs: {pair} {qid}")
            if new:
                candidates = row["candidates"]
            else:
                key = row["task_id"]
                mapping = align_options(frozen[key], official[qid])
                if any(a != b for a, b in mapping.items()):
                    reordered.add(qid)
                candidates = history_candidates(prior.pop(key), row, mapping)
            results.append({"question_id": qid, "category": row["category"], "gold": row["gold"],
                            "origin": row["origin"], "candidate_answers": [c["answer"] for c in candidates],
                            "e1": {k: base[model][k] for k in ("prediction", "correct", *COST)},
                            "outcomes": decisions(row, candidates, FROZEN_GATES[pair])})
        if prior or sum(r["origin"] == "reused-online" for r in results) != HISTORICAL:
            raise ValueError(f"Historical alignment is incomplete: {pair}")
        rows = [metrics(pair, m, [r["outcomes"][m] for r in results]) for m in METHODS]
        minimum = next(r for r in rows if r["method"] == "stop5-min")
        if any(minimum[k] != expected[pair][k] for k in ("questions", "correct", *COST, "total_tokens")):
            raise ValueError(f"PR #59 group totals did not reproduce: {pair}")
        average = next(r for r in rows if r["method"] == "stop5-mean")
        if any(average[k] != minimum[k] for k in COST):
            raise ValueError(f"Step aggregation changed the inference cost: {pair}")
        table.extend(rows)
        score_gap_table.extend(sweep_score_gaps(pair, results))
        write_jsonl(output / f"{pair}.jsonl.gz", results)
    write_comparison(output / "comparison.csv", table)
    write_comparison(output / "score_gap_sweep.csv", score_gap_table)
    write_report(output, table, score_gap_table)
    write_json(output / "sources.json", {"e1_pr": 56, "e1_commit": FULL_E1, "e1_predictions_sha256": E1_SHA,
               "e2_pr": 59, "e2_commit": FULL_E2, "e2_manifest_sha256": E2_INDEX, "history": HISTORY,
               "official_revision": DATASET, "official_parquet_sha256": DATASET_SHA,
               "questions": N, "new_questions": N - HISTORICAL, "historical_questions": HISTORICAL,
               "historical_reordered_option_questions": len(reordered),
               "step_aggregation": {"stop5-min": "minimum", "stop5-mean": "arithmetic mean",
                                    "stop3-cap5-min": "minimum", "stop3-cap10-min": "minimum",
                                    "stop5-cap5-min": "minimum", "stop3-score-gap-min": "minimum"},
               "compressed_budget": {"agreement_stop": COMPRESSED_STOP, "max_candidates": COMPRESSED_CAP},
               "budget_ablation": {
                   "stop3-cap10-min": {"agreement_stop": COMPRESSED_STOP, "max_candidates": CAP},
                   "stop5-cap5-min": {"agreement_stop": WINDOW, "max_candidates": COMPRESSED_CAP},
               },
               "score_gap_gate": {"agreement_stop": COMPRESSED_STOP, "first_scored_prefix": COMPRESSED_CAP,
                                  "max_candidates": CAP, "default_threshold": SCORE_GAP,
                                  "threshold_sweep": SCORE_GAP_SWEEP,
                                  "gap": "best minus second-best distinct valid answer, maximum trajectory score per answer",
                                  "expand_if": "at least two valid scored answers and gap <= threshold",
                                  "reuse_prefix_scores": True},
               "vote_gate": {"pull_request": 50, "commit": GATE_COMMIT,
                             "selection": "at most 1 percentage point below full PRM on the 1400-question pool",
                             "thresholds": {pair: {"minimum_leading_votes": lead, "minimum_vote_margin": margin}
                                            for pair, (lead, margin) in FROZEN_GATES.items()}},
               "max_candidates": CAP, "window": WINDOW, "ac_threshold": AC_THRESHOLD})
    names = sorted(["README.md", "sources.json", "comparison.csv", "score_gap_sweep.csv",
                    *(f"{p}.jsonl.gz" for p in PAIRS)])
    (output / "SHA256SUMS").write_bytes("".join(
        f"{sha256((output / name).read_bytes()).hexdigest()}  {name}\n" for name in names).encode())
    print(f"Verified {N * len(PAIRS):,} paired questions and wrote {len(table)} conditions.")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--framework", type=Path, default=FRAMEWORK)
    cmd.add_argument("--e2-archive", type=Path)
    cmd.add_argument("--e1", type=Path, required=True)
    cmd.add_argument("--parquet", type=Path, required=True)
    cmd.add_argument("--output-dir", type=Path, required=True)
    args = cmd.parse_args()
    run(args.framework, args.e2_archive or args.framework / "results/mmlu-pro-full-e2-stop5-min",
        args.e1, args.parquet, args.output_dir)
