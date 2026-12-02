"""Replay E2 policies over the completed full MMLU-Pro candidate pools."""

import argparse
import csv
import gzip
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from string import ascii_uppercase
import subprocess
import sys
from unicodedata import normalize
from urllib.request import ProxyHandler, build_opener

OWNER = "zhaqian21/adaptive-ttc-lab"
BASELINE = "573e3dfe0687162fb190138f9134eecb00a48494"
BASELINE_INDEX = "c2601ffdc743c78e9c5c0631cecc1d8dcf66e37486cd070833c84fd5cca838a3"
PARQUET_SHA = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
FROZEN_SHA = "9246bdbb6f285f89babb74cbefa6cd3f8e443f79bf798130c867ab2d4b509dd0"
ONLINE = "mmlu-pro-e2-online"
TRANSFER = "mmlu-pro-e2-transfer"
HISTORY = {
    ONLINE: ("275f76459db89fab7ceca84b46d8f0373d224513", "705dd2798c924d8edf2c9693b3b800ce2e5993348d388c9149e842487e9db258"),
    TRANSFER: ("2ab98836aef79ada63fdf6d327ac1622648205d8", "2f0dc7bb2c83510426f9c42e4812e4df0d9c187a413fdec7aeb4b76f1a6636f6"),
}
PAIRS = {"qwen-dprm": "Qwen + dPRM", "llama-dprm": "Llama + dPRM",
         "qwen-versa": "Qwen + VersaPRM", "llama-versa": "Llama + VersaPRM"}
METHODS = {
    "fixed10-vote": "固定十条＋多数票",
    "fixed10-mean": "固定十条＋平均步分",
    "fixed10-min": "固定十条＋最低步分",
    "stop5-vote": "五条一致早停＋多数票",
    "stop5-mean": "五条一致早停＋平均步分",
    "stop5-min": "五条一致早停＋最低步分",
    "adaptive": "按需加样（0.20）",
}
SCORE_GAP = 0.20
FIXED_SIZES = range(3, 10)
FIXED_RULES = {"vote": "多数票", "min": "PRM 最低步分"}
FIXED_METHODS = {f"fixed{k}-{rule}": f"固定 {k} 条＋{label}"
                 for k in FIXED_SIZES for rule, label in FIXED_RULES.items()}
FIXED_REFERENCES = ("fixed10-vote", "fixed10-min", "stop5-min")
PR_62 = "1520753d5e2a5aecab5c53d16e0d5a284025753e"
PR_62_RESULTS = "mmlu-pro-full-e2-same-pool-ablation"
PR_62_INDEX = "84f248f4e1f166f03db31079240fcf49e93103e594ac14a263989fcd8c90fc49"
DATASET_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
N = 12032
PINNED_RESULTS = "experiments/general-ttc/results"
BASELINE_PREFIX = f"{PINNED_RESULTS}/mmlu-pro-full-e2-stop5-min"
CONTINUATION_PREFIX = f"{PINNED_RESULTS}/mmlu-pro-full-e2-no-stop"
TOKENS = ("input_tokens", "output_tokens", "prm_input_tokens")
COST = ("generator_calls", "prm_calls", *TOKENS)


def fetch(path, commit, relative):
    endpoint = f"repos/{OWNER}/contents/{relative}?ref={commit}"
    url = f"https://raw.githubusercontent.com/{OWNER}/{commit}/{relative}"
    opener = build_opener(ProxyHandler({}))
    last_error = None
    for _ in range(2):
        try:
            with opener.open(url, timeout=25) as response:
                data = response.read()
            break
        except OSError as error:
            last_error = error
        reply = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github.raw+json", endpoint],
                               capture_output=True, timeout=90)
        if reply.returncode == 0:
            data = reply.stdout
            break
        last_error = reply.stderr.decode(errors="replace").strip()
    else:
        raise RuntimeError(f"Could not fetch pinned artifact {relative}: {last_error}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".download")
    temporary.write_bytes(data)
    temporary.replace(path)


def checked(path, digest, fetch_from=None):
    if not path.exists() and fetch_from:
        fetch(path, *fetch_from)
    data = path.read_bytes()
    if path.suffix not in (".gz", ".parquet"):
        data = data.replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {path}")
    return data


def index(data):
    pairs = [(name.removeprefix("./"), digest) for digest, name in (line.split() for line in data.decode().splitlines())]
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate archive checksum entries")
    return result


def rows(data):
    return [json.loads(line) for line in gzip.decompress(data).splitlines()]


def historical_rows(root, pair, compact):
    name = ONLINE if pair == "qwen-dprm" else TRANSFER
    prefix = "runs/stop5-min/" if name == ONLINE else f"runs/{pair}/stop5-min/"
    commit, digest = HISTORY[name]
    folder = root / name
    checksums = index(checked(folder / "SHA256SUMS", digest,
                              (commit, f"{PINNED_RESULTS}/{name}/SHA256SUMS")))
    paths = [p for p in sorted(checksums) if p.startswith(prefix + "predictions") and p.endswith(".jsonl.gz")]
    if len(paths) != (1 if name == ONLINE else 4):
        raise ValueError(f"Historical shards missing: {pair}")
    archived = [compact(r) for p in paths for r in rows(checked(
        folder / p, checksums[p], (commit, f"{PINNED_RESULTS}/{name}/{p}")))]
    by_task = {r["task_id"]: r for r in archived}
    if len(archived) != len(by_task) or len(by_task) != 1400:
        raise ValueError(f"Historical records incomplete: {pair}")
    return by_task


def option_labels(frozen, official):
    def clean(text):
        return " ".join(normalize("NFKC", text).split())

    old, new = (list(map(clean, row["options"])) for row in (frozen, official))
    if (frozen["category"] != official["category"] or clean(frozen["question"]) != clean(official["question"])
            or Counter(old) != Counter(new)):
        raise ValueError(f"Historical question differs: {official['question_id']}")
    labels = ascii_uppercase[:len(old)]
    if old == new:
        return dict(zip(labels, labels))
    if len(set(old)) != len(old):
        raise ValueError(f"Ambiguous historical labels: {official['question_id']}")
    return {label: labels[new.index(choice)] for label, choice in zip(labels, old)}


def history_prefix(original, baseline, frozen, official):
    if (original["gold"] != baseline["legacy_gold"] or original["category"] != baseline["category"]
            or original["early_stopped"] != baseline["early_stopped"]
            or original["selected"] != baseline["selected"]
            or any(original[k] != baseline[k] for k in COST)):
        raise ValueError(f"Historical record differs from PR #59: {baseline['question_id']}")
    labels = option_labels(frozen, official)
    if labels.get(original["prediction"]) != baseline["prediction"]:
        raise ValueError(f"Historical answer label differs: {baseline['question_id']}")
    return [{**c, "answer": labels.get(c["answer"])} for c in original["candidates"]]


def same_fields(left, right, fields):
    return all(left[k] == right[k] for k in fields)


def merge_candidates(base, continued, original):
    info = ("task_id", "question_id", "category", "origin", "gold")
    if (not same_fields(base, continued, info) or base["early_stopped"] != continued["baseline_early_stopped"]
            or base["prediction"] != continued["baseline_prediction"]
            or base["correct"] != continued["baseline_correct"]):
        raise ValueError(f"Continuation differs from its baseline record: {base['question_id']}")
    if base["early_stopped"]:
        all_candidates = continued["candidates"]
        prefix_fields = ("index", "seed", "answer", "input_tokens", "output_tokens")
        if len(original) != 5 or not all(same_fields(a, b, prefix_fields) for a, b in zip(original, all_candidates[:5])):
            raise ValueError(f"Original prefix changed: {base['question_id']}")
    else:
        all_candidates = original
        if not same_fields(base, continued, ("prediction", "correct", "selected", *COST)):
            raise ValueError(f"Reused disagreement differs: {base['question_id']}")
    if ([c["index"] for c in all_candidates] != list(range(10))
            or continued["generator_calls"] != 10
            or any(sum(c[key] for c in all_candidates) != continued[key] for key in (*TOKENS, "prm_calls"))):
        raise ValueError(f"Incomplete candidate pool or usage: {base['question_id']}")
    return all_candidates


def evaluate(gold, candidates, *, fixed_sizes=()):
    answers = [c["answer"] for c in candidates]
    agree5 = bool(answers[0]) and answers[:5] == [answers[0]] * 5
    agree3 = bool(answers[0]) and answers[:3] == [answers[0]] * 3

    def variant(size, method, route):
        prefix = candidates[:size]
        if route == "agreement":
            selected = 0
        elif method == "vote":
            counts = Counter(a for a in answers[:size] if a)
            selected = answers.index(max(counts, key=counts.get)) if counts else None
        else:
            aggregate = min if method == "min" else fmean

            def rank(i):
                c = prefix[i]
                scores = c["step_scores"]
                return bool(c["answer"]), aggregate(scores) if scores else -1.0
            selected = max(range(size), key=rank)
        pred = answers[selected] if selected is not None else None
        scored = method != "vote" and route != "agreement"
        return {
            "prediction": pred, "correct": pred == gold, "selected": selected, "route": route,
            "generator_calls": size, "input_tokens": sum(c["input_tokens"] for c in prefix),
            "output_tokens": sum(c["output_tokens"] for c in prefix),
            "prm_calls": sum(c["prm_calls"] for c in prefix) if scored else 0,
            "prm_input_tokens": sum(c["prm_input_tokens"] for c in prefix) if scored else 0,
        }

    outcomes = {}
    for rule in ("vote", "mean", "min"):
        outcomes[f"fixed10-{rule}"] = variant(10, rule, rule)
        outcomes[f"stop5-{rule}"] = variant(5, rule, "agreement") if agree5 else outcomes[f"fixed10-{rule}"]
    scores = {}
    gap = None
    if agree3:
        adaptive = variant(3, "min", "agreement")
    else:
        for candidate in candidates[:5]:
            answer, step_scores = candidate["answer"], candidate["step_scores"]
            if answer and step_scores:
                score = min(step_scores)
                scores[answer] = max(score, scores.get(answer, score))
        best = sorted(scores.values(), reverse=True)
        if len(best) >= 2:
            gap = best[0] - best[1]
        adaptive = (variant(10, "min", "prm-extended-to-ten") if gap is not None and gap <= SCORE_GAP
                    else variant(5, "min", "prm-at-five"))
    outcomes["adaptive"] = {**adaptive, "score_gap_at_five": gap,
                            "distinct_scored_answers_at_five": None if agree3 else len(scores)}
    for size in fixed_sizes:
        for rule in FIXED_RULES:
            outcomes[f"fixed{size}-{rule}"] = variant(size, rule, rule)
    return outcomes


def verify_outcomes(base, continued, outcomes):
    measured = ("prediction", "correct", *COST)
    for label, original in (("stop5-min", base), ("fixed10-min", continued)):
        actual = outcomes[label]
        if not same_fields(actual, original, measured):
            raise ValueError(f"{label} fails paired replay: {base['question_id']}")
        # Ties are stable in the original solver and in this replay.
        if actual["selected"] != original["selected"]:
            raise ValueError(f"{label} selected trajectory differs: {base['question_id']}")


def totals(pair, table, methods=METHODS):
    for name in methods:
        cases = [row["outcomes"][name] for row in table]
        sums = {k: sum(r[k] for r in cases) for k in ("correct", *COST)}
        yield {"pair": pair, "method": name, "questions": len(cases), **sums,
               "accuracy": sums["correct"] / len(cases),
               "mean_candidates": sums["generator_calls"] / len(cases),
               "total_tokens": sum(sums[k] for k in TOKENS),
               "extended_to_ten": sum(r["route"] == "prm-extended-to-ten" for r in cases)}


def write_rows(path, table):
    with path.open("wb") as out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as archive:
            for row in table:
                archive.write((json.dumps(row, separators=(",", ":")) + "\n").encode())


def write_report(path, table):
    def cell(row):
        return f"{row['accuracy']:.2%}（{row['correct']:,}） / {row['total_tokens']:,} / {row['prm_calls']:,}"

    lines = [
        "# MMLU-Pro 全量 E2 同候选消融", "",
        "四个模型组合均为 12,032 题。每组策略按原候选顺序读取同一批十条候选和已保存步分。",
        "每格依次为正确率（答对题数）、总 token 和 PRM 调用数。总 token 合计生成输入、生成输出和 PRM 输入。",
        "耗时属于在线推理指标，本表统计离线回放的候选用量。", "",
        "| 模型组合 | " + " | ".join(METHODS.values()) + " |",
        "|---|" + "---:|" * len(METHODS),
    ]
    for pair, name in PAIRS.items():
        lines.append("| " + " | ".join([name, *(cell(row) for row in table if row["pair"] == pair)]) + " |")
    lines += [
        "", "固定十条使用全部候选。五条一致早停要求前五条的有效答案一致，命中时直接返回且跳过 PRM。",
        "各列在分歧时按列名使用多数票、轨迹平均步分或轨迹最低步分。",
        "按需加样在前三条有效答案一致时早停。其余给前五条打分，每个有效答案保留最高轨迹分。",
        "前两名不同答案的分差不超过 0.20 才补到十条，复用已打分的前五条。只有一个或没有带分的有效答案时停在五条。",
        "", "逐题复核五条早停＋最低步分与 PR #59 一致、固定十条＋最低步分与补跑归档一致。",
        "逐题文件记录七组预测、选中候选索引、候选数量和 token 分项。[汇总 CSV](comparison.csv) · [版本与输入](sources.json)",
        "", " · ".join(f"[{name}]({pair}.jsonl.gz)" for pair, name in PAIRS.items()), "",
        "## 复现", "",
        "从仓库根目录执行回放脚本，使用 PyArrow。题单用同版本官方 Parquet，补跑提交填入 sources.json 中的值。",
        "历史预测可从 GitHub 固定提交下载，下载后会先校验。", "",
        "~~~sh",
        "r=experiments/general-ttc/results",
        "python experiments/general-ttc/mmlu-full-e2/replay_full_e2_ablation.py \\",
        "  --baseline \"$r/mmlu-pro-full-e2-stop5-min\" --continuation \"$r/mmlu-pro-full-e2-no-stop\" \\",
        "  --history \"$r\" --parquet mmlu-pro-test.parquet --frozen \"$r/mmlu-pro-1400/mmlu-pro-1400.json.gz\" \\",
        "  --continuation-commit \"$CONTINUATION_COMMIT\" --output replay-output",
        "~~~", "",
    ]
    path.write_bytes("\n".join(lines).encode())


def fixed_k_reference(history):
    folder = history / PR_62_RESULTS
    prefix = f"{PINNED_RESULTS}/{PR_62_RESULTS}"
    manifest = index(checked(folder / "SHA256SUMS", PR_62_INDEX, (PR_62, f"{prefix}/SHA256SUMS")))
    config = json.loads(checked(folder / "sources.json", manifest["sources.json"],
                                (PR_62, f"{prefix}/sources.json")))
    csv_bytes = checked(folder / "comparison.csv", manifest["comparison.csv"],
                        (PR_62, f"{prefix}/comparison.csv"))
    results = {(r["pair"], r["method"]): r for r in csv.DictReader(csv_bytes.decode().splitlines())
               if r["method"] in FIXED_REFERENCES}
    return config, results


def write_fixed_k_report(path, table, references, continuation_commit):
    def cell(row):
        return (f"{float(row['accuracy']):.2%}（{int(row['correct']):,}） / "
                f"{int(row['total_tokens']):,} / {int(row['prm_calls']):,}")

    indexed = {**references, **{(r["pair"], r["method"]): r for r in table}}
    lines = [
        "# MMLU-Pro 全量固定 K 回放", "",
        "四个模型组合各使用同一份 12,032 题，按原顺序取每题前 K 条。"
        "K=3–9 每档回放多数票和 PRM 最低步分，共 56 组。",
        "多数票忽略无效答案，平票取最早出现的有效答案。PRM 优先选择有有效答案的轨迹，按最低步分选优，同分取最早轨迹。",
        "PRM 组对每题计入前 K 条候选原有的评分成本。总 token 合计生成输入、生成输出和 PRM 输入。",
        "每格依次为正确率（答对题数）、总 token 和 PRM 调用数。"
        "固定 K=10 和五条一致早停沿用 [PR #62](https://github.com/zhaqian21/adaptive-ttc-lab/pull/62)，本次重算核对。", "",
    ]
    for rule, label in FIXED_RULES.items():
        lines += [f"## {label}", "",
                  "| 候选预算 | " + " | ".join(PAIRS.values()) + " |",
                  "|---|" + "---:|" * len(PAIRS)]
        for k in range(FIXED_SIZES.start, FIXED_SIZES.stop + 1):
            values = " | ".join(cell(indexed[pair, f"fixed{k}-{rule}"]) for pair in PAIRS)
            lines.append(f"| 固定 K={k} | {values} |")
        if rule == "min":
            values = " | ".join(cell(indexed[pair, "stop5-min"]) for pair in PAIRS)
            lines.append(f"| 五条一致早停 | {values} |")
        lines.append("")
    lines += [
        "## 复现", "",
        "[汇总 CSV](comparison.csv) · [输入和规则](sources.json) · [结果校验和](SHA256SUMS)", "",
        " · ".join(f"[{label} 逐题结果]({pair}.jsonl.gz)" for pair, label in PAIRS.items()), "",
        "在仓库根目录运行下列命令，Python 环境需安装 PyArrow。"
        "脚本按固定提交下载缺失的候选档案并校验，逐题检查历史题选项映射、候选顺序和参考结果。",
        "逐题归档包含新增的 K=3–9 结果。token 和 PRM 调用依据已保存候选计算。", "",
        "~~~sh",
        'r="replay-inputs"',
        f'curl -fL "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/{DATASET_REVISION}/data/test-00000-of-00001.parquet" -o mmlu-pro-test.parquet',
        "python -B experiments/general-ttc/mmlu-full-e2/replay_full_e2_ablation.py \\",
        '  --fixed-k-sweep --baseline "$r/mmlu-pro-full-e2-stop5-min" --continuation "$r/mmlu-pro-full-e2-no-stop" \\',
        '  --history "$r" --parquet mmlu-pro-test.parquet \\',
        '  --frozen experiments/general-ttc/results/mmlu-pro-1400/mmlu-pro-1400.json.gz \\',
        f"  --continuation-commit {continuation_commit} --output replay-output",
        "~~~", "",
    ]
    path.write_bytes("\n".join(lines).encode())


def run(args):
    import pyarrow.parquet as pq

    sys.path.insert(0, str(args.baseline_code))
    from archive_full_e2 import compact

    checked(args.parquet, PARQUET_SHA)
    official = {r["question_id"]: r for r in pq.read_table(
        args.parquet, columns=["question_id", "question", "category", "options", "answer"]).to_pylist()}
    frozen_bytes = args.frozen.read_bytes()
    if args.frozen.suffix == ".gz":
        frozen_bytes = gzip.decompress(frozen_bytes)
    if sha256(frozen_bytes).hexdigest() != FROZEN_SHA or len(official) != N:
        raise ValueError("Unexpected official dataset or frozen subset")
    frozen = {r["id"]: r for r in json.loads(frozen_bytes)["questions"]}
    assert len(frozen) == 1400
    base_source = (BASELINE, f"{BASELINE_PREFIX}/SHA256SUMS") if args.fixed_k_sweep else None
    base_checksums = index(checked(args.baseline / "SHA256SUMS", BASELINE_INDEX, base_source))
    if args.fixed_k_sweep:
        config, references = fixed_k_reference(args.history)
        if args.continuation_commit != config["continuation_commit"]:
            raise ValueError("Fixed K sweep requires the continuation commit used by PR #62")
        continuation_manifest = checked(args.continuation / "SHA256SUMS", config["continuation_manifest_sha256"],
                                        (args.continuation_commit, f"{CONTINUATION_PREFIX}/SHA256SUMS"))
    else:
        continuation_manifest = (args.continuation / "SHA256SUMS").read_bytes() if not args.check else b""
    continuation_index = index(continuation_manifest) if continuation_manifest else {}
    if not args.check:
        args.output.mkdir(parents=True, exist_ok=True)
    report = []
    methods = FIXED_METHODS if args.fixed_k_sweep else METHODS
    sizes = FIXED_SIZES if args.fixed_k_sweep else ()
    for pair in PAIRS:
        name = f"runs/{pair}/predictions.jsonl.gz"
        source = (BASELINE, f"{BASELINE_PREFIX}/{name}") if args.fixed_k_sweep else None
        original = rows(checked(args.baseline / name, base_checksums[name], source))
        original_1400 = historical_rows(args.history, pair, compact)
        expected_ids = sorted(official)
        if [r["question_id"] for r in original] != expected_ids:
            raise ValueError(f"Original question coverage differs: {pair}")
        if args.check:
            directory = args.continuation.parent / "runs" / pair / "completed"
            sample = sorted(directory.glob("*.json"))[:25]
            actual = {r["question_id"]: r for r in (json.loads(p.read_bytes()) for p in sample)}
        else:
            path = f"{pair}.jsonl.gz"
            source = (args.continuation_commit, f"{CONTINUATION_PREFIX}/{path}") if args.fixed_k_sweep else None
            data = rows(checked(args.continuation / path, continuation_index[path], source))
            if [r["question_id"] for r in data] != expected_ids:
                raise ValueError(f"Continuation question coverage differs: {pair}")
            actual = {r["question_id"]: r for r in data}
        results = []
        for base in original:
            qid, task_id = base["question_id"], base["task_id"]
            assert base["gold"] == official[qid]["answer"]
            if base["origin"] == "reused-online":
                past = history_prefix(original_1400.pop(task_id), base, frozen[task_id], official[qid])
            else:
                past = base["candidates"]
            continued = actual.get(qid)
            if args.check and continued is None:
                if base["early_stopped"]:
                    continue
                continued = {**base, "baseline_early_stopped": False, "baseline_prediction": base["prediction"],
                             "baseline_correct": base["correct"]}
            candidates = merge_candidates(base, continued, past)
            outcomes = evaluate(base["gold"], candidates, fixed_sizes=sizes)
            verify_outcomes(base, continued, outcomes)
            results.append({"question_id": qid, "task_id": task_id, "category": base["category"], "gold": base["gold"],
                            "origin": base["origin"], "prior_early_stopped": base["early_stopped"], "outcomes": outcomes})
        if original_1400:
            raise ValueError(f"Unused historical records: {pair}")
        print(f"{pair}: {len(results):,} paired questions verified, including "
              f"{sum(r['prior_early_stopped'] for r in results):,} completed continuations", flush=True)
        if not args.check:
            assert len(results) == N
            if args.fixed_k_sweep:
                for row in totals(pair, results, FIXED_REFERENCES):
                    reference = references[pair, row["method"]]
                    if any(row[key] != int(reference[key]) for key in ("questions", "correct", *COST)):
                        raise ValueError(f"{pair} {row['method']} totals differ from PR #62")
                for row in results:
                    row["outcomes"] = {method: row["outcomes"][method] for method in methods}
            report.extend(totals(pair, results, methods))
            write_rows(args.output / f"{pair}.jsonl.gz", results)
    if args.check:
        return
    assert len(report) == len(PAIRS) * len(methods)
    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=report[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
    if args.fixed_k_sweep:
        write_fixed_k_report(args.output / "README.md", report, references, args.continuation_commit)
    else:
        write_report(args.output / "README.md", report)
    identifiers = {
        "dataset": "MMLU-Pro test", "questions": N, "parquet_sha256": PARQUET_SHA, "frozen_1400_sha256": FROZEN_SHA,
        "baseline_commit": BASELINE, "baseline_manifest_sha256": BASELINE_INDEX, "historical_archives": HISTORY,
        "continuation_commit": args.continuation_commit,
        "continuation_manifest_sha256": sha256(continuation_manifest).hexdigest(),
        "candidate_order": "original", "maximum_candidates": 10, "stop5_window": 5,
        "adaptive": {"first_stop": 3, "score_after": 5, "maximum_candidates": 10, "score_gap": SCORE_GAP,
                     "gap": "maximum minimum-step trajectory score per distinct valid answer, top minus runner-up",
                     "reuse_first_five_scores": True},
    }
    if args.fixed_k_sweep:
        identifiers["fixed_k_sweep"] = {
            "candidate_counts": list(FIXED_SIZES), "rules": list(FIXED_RULES),
            "reference_commit": PR_62, "reference_manifest_sha256": PR_62_INDEX,
        }
        del identifiers["adaptive"]
        del identifiers["stop5_window"]
    (args.output / "sources.json").write_bytes((json.dumps(identifiers, indent=2) + "\n").encode())
    names = ["README.md", "comparison.csv", "sources.json", *(f"{pair}.jsonl.gz" for pair in PAIRS)]
    (args.output / "SHA256SUMS").write_bytes(
        "".join(f"{sha256((args.output / name).read_bytes()).hexdigest()}  {name}\n" for name in sorted(names)).encode())
    print(f"Wrote {len(report)} conditions and {N*len(PAIRS):,} paired records.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "continuation", "history", "parquet", "frozen", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline-code", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--continuation-commit")
    parser.add_argument("--fixed-k-sweep", action="store_true")
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    if options.fixed_k_sweep and options.check:
        parser.error("--fixed-k-sweep requires a complete pool")
    if not options.check and not options.continuation_commit:
        parser.error("--continuation-commit is required for publication")
    run(options)
