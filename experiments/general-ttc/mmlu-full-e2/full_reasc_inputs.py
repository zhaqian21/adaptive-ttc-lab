"""Recover full MMLU-Pro prompts and completions from the original E2 checkpoints."""

from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys


REF_COMMIT = "b6b4b77862a9cecf42a5274e51156f3ad2e74a60"
AUTHOR_COMMIT = "8ee1c76ea0c04bb3cdb81d09bc2655dbc3a8cecb"
REF_FILES = {
    "reasc_score.py": "f0070d4415d374670a12576eeefed85dc03724bdf480631c2f64fb78c44073ae",
    "reasc_inputs.py": "74390e56ff7ab46b2a98f9f5a07ed404d6a1f9184ffc258818cf33a1a4ee0b87",
    "reasc_replay.py": "6db94858704595e4ca55d5e5373047df6d358f8db78856984eeb763ffa98c1cd",
    "replay_baselines.py": "b84818c17e40ac57a4387834cf55e6bb79a34949eb7db18bcfe1e80b03f27997",
}
N = 12032
PAIRS = {"qwen-dprm": "Qwen + dPRM", "llama-dprm": "Llama + dPRM",
         "qwen-versa": "Qwen + VersaPRM", "llama-versa": "Llama + VersaPRM"}
REVISIONS = {"qwen": "a09a35458c702b33eeacc393d103063234e8bc28",
             "llama": "359efdbb8af05b788a4ad4185215c6b8caa9052c"}
SYSTEM = "You solve multiple-choice reasoning problems carefully."


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json_text(value) + "\n", encoding="utf-8")
    temp.replace(path)


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def reference_code(base):
    root = base / "reasc-20261130/repo/experiments/general-ttc/baseline-replay"
    for filename, digest in REF_FILES.items():
        if checksum(root / filename) != digest:
            raise ValueError(f"Unexpected PR #58 implementation file: {filename}")
    sys.path.insert(0, str(root))


def paths(base):
    return (base / "mmlu-pro-full-e2-no-stop-20261201",
            base / "mmlu-pro-full-e2-replay-20261201",
            base / "mmlu-pro-full-e2-20261130")


def model_path(base, model):
    if model == "qwen":
        return base / "vgpu48/models/Qwen2.5-7B-Instruct"
    return base / "general-ttc/models-next/Llama-3.1-8B-Instruct" / REVISIONS["llama"]


def open_database(path):
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS property (name TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS complete_pairs (pair TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS questions (
          pair TEXT, qid INTEGER, task TEXT, category TEXT, gold TEXT, origin TEXT, candidates TEXT,
          PRIMARY KEY (pair, qid)
        );
        CREATE TABLE IF NOT EXISTS trajectories (
          model TEXT, id TEXT, chat TEXT, completion TEXT, prompt_tokens INTEGER,
          PRIMARY KEY (model, id)
        );
        CREATE TABLE IF NOT EXISTS scores (
          model TEXT, id TEXT, confidence REAL, prompt_tokens INTEGER, completion_tokens INTEGER,
          PRIMARY KEY (model, id)
        );
    """)
    return db


def check_pinned_baseline(base):
    parent, replay, prior = paths(base)
    sys.path[:0] = [str(parent), str(replay)]
    from continue_full_e2 import prepare
    project, _, _, plans = prepare(base)
    import replay_full_e2_ablation as ablation
    from archive_full_e2 import compact
    from inference import Iteration, Task, parse

    return project, parent, replay, prior, plans, ablation, compact, Iteration, Task, parse


def provenance(parent, replay):
    verified = {}
    for label, folder in (("continuation", parent), ("ablation", replay)):
        pr = read(folder / "published.json")
        raw = (folder / "results/SHA256SUMS").read_bytes()
        verified[label] = {"commit": pr["headRefOid"], "pr": pr["number"],
                           "manifest_sha256": sha256(raw).hexdigest()}
    return {"dataset": "MMLU-Pro test", "questions": N, **verified,
            "reference_commit": REF_COMMIT, "author_commit": AUTHOR_COMMIT,
            "model_revisions": REVISIONS, "displayed_output_retokenized": True}


def archived_rows(folder, name, ablation):
    checksums = ablation.index((folder / "results/SHA256SUMS").read_bytes())
    return ablation.rows(ablation.checked(folder / "results" / name, checksums[name]))


def records(base, sample=False):
    from string import ascii_uppercase
    project, parent, replay, prior, plans, ablation, compact, Iteration, Task, parse = check_pinned_baseline(base)
    from continue_full_e2 import checkpoint, raw_folder, rng

    official = {q["question_id"]: q for q in ablation.pq.read_table(
        base / "mmlu-pro-full-e1-20261129/inputs/mmlu-pro-test.parquet",
        columns=["question_id", "category", "question", "options", "answer"]).to_pylist()}
    frozen = {q["id"]: q for q in read(project / "mmlu-pro-1400.json")["questions"]}
    fresh = {q["id"]: q for q in read(base / "mmlu-pro-full-e1-20261129/inputs/mmlu-pro-new.json")["questions"]}
    for pair, (model, _, _, early, reused, _) in plans.items():
        early_by_id = {row["question_id"]: source for row, _, _, source in early}
        baseline = {r["question_id"]: r for r in reused}
        baseline.update((row["question_id"], row) for row, _, _, _ in early)
        if sample:
            selected = [next(r for r in reused if r["origin"] == origin) for origin in ("new", "reused-online")]
            finished = parent / "runs" / pair / "completed"
            selected.extend(read(p) for p in sorted(finished.glob("*.json"))[:3])
        else:
            selected = archived_rows(parent, f"{pair}.jsonl.gz", ablation)
            aligned = archived_rows(replay, f"{pair}.jsonl.gz", ablation)
            if [r["question_id"] for r in selected] != sorted(baseline) or len(aligned) != N:
                raise ValueError(f"Unexpected full-pool coverage: {pair}")
            for source, outcome in zip(selected, aligned):
                fixed = outcome["outcomes"]["fixed10-min"]
                if source["question_id"] != outcome["question_id"] or not ablation.same_fields(
                        source, fixed, ("prediction", "correct", *ablation.COST)):
                    raise ValueError(f"Replayed and continued pools differ: {pair} {source['question_id']}")
        previous = ablation.historical_rows(replay / "inputs/history", pair, compact)
        for continued in selected:
            qid = continued["question_id"]
            old = baseline[qid]
            task_id = old["task_id"]
            legacy = old["origin"] == "reused-online"
            item = (frozen if legacy else fresh)[task_id]
            row_path = checkpoint(raw_folder(project, prior, pair, legacy) / "questions", task_id)
            data = row_path.read_bytes()
            saved = json.loads(data)
            original = compact(saved)
            labels = ablation.option_labels(item, official[qid]) if legacy else dict(zip(ascii_uppercase, ascii_uppercase))
            if legacy:
                if previous[task_id] != original:
                    raise ValueError(f"Local historical raw record differs from PR #46/#47: {pair} {task_id}")
                prefix = ablation.history_prefix(original, old, item, official[qid])
            else:
                prefix = original["candidates"]
                if prefix != old["candidates"]:
                    raise ValueError(f"Original candidates differ from PR #59: {pair} {task_id}")
            events = [e for e in saved["events"] if e["kind"] == "generation"]
            if old["early_stopped"]:
                state = read(checkpoint(parent / "runs" / pair / "partial", task_id))
                if (state["task_id"] != task_id or len(state["generated"]) != 5
                        or sha256(data).hexdigest() != state["source_sha256"]
                        or state["source_sha256"] != continued["source_sha256"]):
                    raise ValueError(f"Continuation input does not match the original trajectory: {pair} {task_id}")
                events.extend(e["event"] for e in state["generated"])
            elif sample:
                continued = {**continued, "baseline_prediction": old["prediction"],
                             "baseline_correct": old["correct"], "baseline_early_stopped": False}
            pool = ablation.merge_candidates(old, continued, prefix)
            if len(events) != 10:
                raise ValueError(f"Need all ten raw completion strings: {pair} {task_id}")
            task = Task(task_id, item["category"], item["question"], tuple(item["options"]), tuple(item.get("evidence", ())))
            captured = []

            def capture(prompt, *_):
                captured.append(prompt)
                return "", {}

            Iteration(task, capture, None, 0, 1024, 2, None).finish()
            prompt, = captured
            chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
            candidates = []
            unique = []
            for i, (event, candidate) in enumerate(zip(events, pool)):
                text = event["text"]
                _, answer = parse(text, len(item["options"]))
                usage = event["usage"]
                if (event["purpose"] != "complete" or event["seed"] != candidate["seed"]
                        or candidate["seed"] != rng(task_id, i) or labels.get(answer) != candidate["answer"]
                        or usage["prompt_tokens"] != candidate["input_tokens"]
                        or usage["completion_tokens"] != candidate["output_tokens"]):
                    raise ValueError(f"Original completion cannot be aligned: {pair} {task_id} candidate {i}")
                key = sha256(json_text([chat, text]).encode()).hexdigest()
                candidates.append({"id": key, "cot_id": i, "answer": candidate["answer"],
                                   "generation_input_tokens": candidate["input_tokens"],
                                   "generation_output_tokens": candidate["output_tokens"],
                                   "prm_calls": 0, "prm_input_tokens": 0})
                unique.append((model, key, json_text(chat), text, candidate["input_tokens"]))
            yield pair, qid, task_id, old["category"], old["gold"], old["origin"], candidates, unique


def prepare(base, output):
    parent, replay, _ = paths(base)
    meta = provenance(parent, replay)
    output.mkdir(parents=True, exist_ok=True)
    db = open_database(output / "confidence.sqlite3")
    existing = db.execute("SELECT value FROM property WHERE name='sources'").fetchone()
    if existing and json.loads(existing[0]) != meta:
        raise ValueError("Source publications changed since the database was initialized")
    with db:
        db.execute("INSERT OR IGNORE INTO property VALUES ('sources',?)", (json_text(meta),))
    complete = {r[0] for r in db.execute("SELECT pair FROM complete_pairs")}
    counts = {p: 0 for p in PAIRS}
    active = None
    try:
        if complete != set(PAIRS):
            for pair, qid, task, cat, gold, origin, candidates, unique in records(base):
                if pair in complete:
                    continue
                if active != pair:
                    if active:
                        assert counts[active] == N
                        db.execute("INSERT INTO complete_pairs VALUES (?)", (active,))
                        db.commit()
                    active = pair
                    print(f"Recovering original prompts and completions: {pair}", flush=True)
                db.executemany("INSERT OR IGNORE INTO trajectories VALUES (?,?,?,?,?)", unique)
                db.execute("INSERT INTO questions VALUES (?,?,?,?,?,?,?)",
                           (pair, qid, task, cat, gold, origin, json_text(candidates)))
                counts[pair] += 1
            if active:
                assert counts[active] == N
                db.execute("INSERT INTO complete_pairs VALUES (?)", (active,))
                db.commit()
        assert dict(db.execute("SELECT pair, COUNT(*) FROM questions GROUP BY pair")) == {p: N for p in PAIRS}
        unique = dict(db.execute("SELECT model, COUNT(*) FROM trajectories GROUP BY model"))
        assert set(unique) == set(REVISIONS) and all(0 < size <= 2*N*10 for size in unique.values()), unique
        write(output / "inputs.json", {**meta, "pairs": list(PAIRS),
                                       "candidate_occurrences": N*10*len(PAIRS), "unique": unique})
        print(f"Prepared {N*10*len(PAIRS):,} trajectory occurrences, unique {unique}", flush=True)
    finally:
        db.close()


def check(base):
    from transformers import AutoTokenizer
    tokenizers = {}
    verified = {}
    for pair, _, _, _, _, _, _, unique in records(base, sample=True):
        model = pair.split("-")[0]
        if model not in tokenizers:
            tokenizers[model] = AutoTokenizer.from_pretrained(model_path(base, model), local_files_only=True)
        tok = tokenizers[model]
        for _, key, chat, _, length in unique:
            actual = tok.apply_chat_template(json.loads(chat), tokenize=True, add_generation_prompt=True, return_dict=False)
            if len(actual) != length:
                raise ValueError(f"Archived prompt token count differs: {pair} {key}: {len(actual)} != {length}")
        verified[pair] = verified.get(pair, 0) + len(unique)
    print(f"Verified four real candidate pools and exact prompt tokenization: {verified}", flush=True)
