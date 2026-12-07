import gzip
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

JOB_DIR = Path("/content/drive/MyDrive/adaptive-ttc-lab/mmlu-pro-full-qwen14b")
OUT_DIR = JOB_DIR / "final_12032_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

assert (JOB_DIR / "scores" / "dprm" / "qwen14b" / "complete.json").exists(), "dPRM not complete yet!"

def mcnemar_exact_p(a_corr, b_corr):
    ao = sum(1 for a, b in zip(a_corr, b_corr) if a and not b)
    bo = sum(1 for a, b in zip(a_corr, b_corr) if not a and b)
    n = ao + bo
    if n == 0:
        return 1.0, ao, bo
    k = min(ao, bo)
    lh = -n * math.log(2.0)
    lt = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + lh for i in range(k + 1)]
    m = max(lt)
    return min(1.0, 2.0 * math.exp(m) * sum(math.exp(t - m) for t in lt)), ao, bo

def is_valid(a):
    return a is not None and str(a).strip() != ""

def cand_min(ss):
    return min(ss) if ss else 0.0

def cand_mean(ss):
    return sum(ss) / len(ss) if ss else 0.0

def sel_best(cands, fn):
    return max(cands, key=lambda c: fn(c["step_scores"]) if is_valid(c["answer"]) else -1e9)["answer"]

def sel_vote(cands):
    cnt = Counter(c["answer"] for c in cands if is_valid(c["answer"]))
    if not cnt:
        return None
    mc = max(cnt.values())
    for c in cands:
        if is_valid(c["answer"]) and cnt[c["answer"]] == mc:
            return c["answer"]
    return None

def sel_power_min(cands, gamma=3):
    w, order = defaultdict(float), []
    for c in cands:
        a = c["answer"]
        if not is_valid(a):
            continue
        if a not in w:
            order.append(a)
        w[a] += max(0.0, cand_min(c["step_scores"])) ** gamma
    return max(order, key=lambda a: w[a]) if w else None

print("[MERGE] Loading PR #72 1,400 questions...", flush=True)
gold_by_id = {}
cat_by_id = {}
pool_by_id = defaultdict(list)

with gzip.open(JOB_DIR / "pr72_dprm_preds.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        gold_by_id[d["id"]] = d["gold"]
        if "category" in d:
            cat_by_id[d["id"]] = d["category"]

with gzip.open(JOB_DIR / "pr72_pool.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        pool_by_id[d["id"]].append({
            "id": d["id"],
            "index": d["index"],
            "seed": d["seed"],
            "answer": d["answer"],
            "confidence": d.get("confidence"),
            "finish_reason": d.get("finish_reason"),
            "input_tokens": d["input_tokens"],
            "output_tokens": d["output_tokens"],
            "scores": {"dprm": d["scores"]["dprm"]},
        })

print("[MERGE] Loading 10,632 remaining questions + generation + dPRM scores...", flush=True)
rem_q = json.loads(gzip.decompress((JOB_DIR / "questions.json.gz").read_bytes()))["questions"]
for q in rem_q:
    gold_by_id[q["id"]] = q["answer"]
    if "category" in q:
        cat_by_id[q["id"]] = q["category"]

gen_rem = {}
for p in sorted((JOB_DIR / "generation" / "qwen14b").glob("[0-9]*/rows.jsonl.gz")):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gen_rem[(r["id"], r["index"])] = r

sc_rem = {}
for p in sorted((JOB_DIR / "scores" / "dprm" / "qwen14b").glob("[0-9]*.jsonl.gz")):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            sc_rem[(r["id"], r["index"])] = r

for q in rem_q:
    qid = q["id"]
    for idx in range(10):
        g = gen_rem[(qid, idx)]
        pool_by_id[qid].append({
            "id": qid,
            "index": idx,
            "seed": g["seed"],
            "answer": g["answer"],
            "confidence": g.get("confidence"),
            "finish_reason": g.get("finish_reason"),
            "input_tokens": g["input_tokens"],
            "output_tokens": g["output_tokens"],
            "scores": {"dprm": sc_rem[(qid, idx)]},
        })

all_ids = sorted(pool_by_id.keys())
assert len(all_ids) == 12032, f"Expected 12032, got {len(all_ids)}"

pool_out = OUT_DIR / "qwen14b-full-12032-dprm-replay-pool.jsonl.gz"
print(f"[MERGE] Writing {pool_out}...", flush=True)
with gzip.open(pool_out, "wt", encoding="utf-8") as f:
    for qid in all_ids:
        for c in sorted(pool_by_id[qid], key=lambda x: x["index"]):
            f.write(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n")

pols = [
    "e1", "fixed10-vote", "fixed10-min", "fixed10-mean", "fixed10-agpv-g3",
    "stop5-vote", "stop5-min", "stop5-mean", "stop5-agpv-g3", "stop5-wvote-min",
]
corr = {p: [] for p in pols}
toks = {p: 0 for p in pols}
prms = {p: 0 for p in pols}
fk_corr = {k: [] for k in range(1, 11)}
fk_toks = {k: [] for k in range(1, 11)}
fk_prms = {k: [] for k in range(1, 11)}
stop5_count = 0
stop5_correct = 0
pass10_count = 0

for qid in all_ids:
    gold = gold_by_id[qid]
    raw_c = sorted(pool_by_id[qid], key=lambda x: x["index"])[:10]
    cands = [{
        "answer": c["answer"],
        "step_scores": c["scores"]["dprm"]["step_scores"],
        "gen_tok": c["input_tokens"] + c["output_tokens"],
        "prm_tok": c["scores"]["dprm"]["prm_input_tokens"],
        "prm_call": c["scores"]["dprm"]["prm_calls"],
    } for c in raw_c]

    if any(c["answer"] == gold for c in cands):
        pass10_count += 1

    a5 = [c["answer"] for c in cands[:5]]
    stopped = all(is_valid(a) for a in a5) and len(set(a5)) == 1
    sa = a5[0] if stopped else None
    if stopped:
        stop5_count += 1
        if sa == gold:
            stop5_correct += 1

    for k in range(1, 11):
        sub = cands[:k]
        pk = sub[0]["answer"] if k == 1 else sel_best(sub, cand_min)
        fk_corr[k].append(pk == gold)
        fk_toks[k].append(sum(c["gen_tok"] for c in sub) + (0 if k == 1 else sum(c["prm_tok"] for c in sub)))
        fk_prms[k].append(0 if k == 1 else sum(c["prm_call"] for c in sub))

    g1 = cands[0]["gen_tok"]
    g5 = sum(c["gen_tok"] for c in cands[:5])
    g10 = sum(c["gen_tok"] for c in cands)
    p10 = sum(c["prm_tok"] for c in cands)
    pc10 = sum(c["prm_call"] for c in cands)

    f10_v = sel_vote(cands)
    f10_min = sel_best(cands, cand_min)
    f10_mean = sel_best(cands, cand_mean)
    f10_g3 = sel_power_min(cands, 3)
    f10_g1 = sel_power_min(cands, 1)

    rm = {
        "e1": (cands[0]["answer"] == gold, g1, 0),
        "fixed10-vote": (f10_v == gold, g10, 0),
        "fixed10-min": (f10_min == gold, g10 + p10, pc10),
        "fixed10-mean": (f10_mean == gold, g10 + p10, pc10),
        "fixed10-agpv-g3": (f10_g3 == gold, g10 + p10, pc10),
        "stop5-vote": ((sa if stopped else f10_v) == gold, g5 if stopped else g10, 0),
        "stop5-min": ((sa if stopped else f10_min) == gold, g5 if stopped else g10 + p10, 0 if stopped else pc10),
        "stop5-mean": ((sa if stopped else f10_mean) == gold, g5 if stopped else g10 + p10, 0 if stopped else pc10),
        "stop5-agpv-g3": ((sa if stopped else f10_g3) == gold, g5 if stopped else g10 + p10, 0 if stopped else pc10),
        "stop5-wvote-min": ((sa if stopped else f10_g1) == gold, g5 if stopped else g10 + p10, 0 if stopped else pc10),
    }
    for p, (ok, tk, pc) in rm.items():
        corr[p].append(ok)
        toks[p] += tk
        prms[p] += pc

target = toks["stop5-min"]
tot_fk = {k: sum(fk_toks[k]) for k in range(1, 11)}
k_lo = max(k for k in range(1, 11) if tot_fk[k] <= target)
k_hi = min(10, k_lo + 1)
cur, best_m, best_diff = tot_fk[k_lo], 0, abs(tot_fk[k_lo] - target)
for i in range(len(all_ids)):
    cur += fk_toks[k_hi][i] - fk_toks[k_lo][i]
    if abs(cur - target) < best_diff:
        best_diff, best_m = abs(cur - target), i + 1

corr["equal-token-fixed-k"] = [fk_corr[k_hi][i] if i < best_m else fk_corr[k_lo][i] for i in range(len(all_ids))]
toks["equal-token-fixed-k"] = sum(fk_toks[k_hi][i] if i < best_m else fk_toks[k_lo][i] for i in range(len(all_ids)))
prms["equal-token-fixed-k"] = sum(fk_prms[k_hi][i] if i < best_m else fk_prms[k_lo][i] for i in range(len(all_ids)))

rec = {}
for p in pols + ["equal-token-fixed-k"]:
    acc = 100.0 * sum(corr[p]) / len(all_ids)
    rec[p] = {
        "acc": round(acc, 4),
        "correct": int(sum(corr[p])),
        "total": len(all_ids),
        "tokens": int(toks[p]),
        "prm_calls": int(prms[p]),
    }

mcnemar = {}
pairs = [
    ("stop5-agpv-g3", "equal-token-fixed-k"),
    ("stop5-agpv-g3", "fixed10-min"),
    ("stop5-agpv-g3", "fixed10-vote"),
    ("stop5-agpv-g3", "stop5-min"),
    ("stop5-min", "equal-token-fixed-k"),
    ("stop5-min", "fixed10-min"),
    ("stop5-min", "fixed10-vote"),
]
for a, b in pairs:
    pv, ao, bo = mcnemar_exact_p(corr[a], corr[b])
    mcnemar[f"{a}__vs__{b}"] = {
        "delta_pp": round(rec[a]["acc"] - rec[b]["acc"], 4),
        "p_value": pv,
        "a_only": ao,
        "b_only": bo,
    }

summary = {
    "benchmark": "mmlu-pro-full",
    "n_questions": len(all_ids),
    "generator": "Qwen/Qwen2.5-14B-Instruct",
    "scorer": "dongboklee/dPRM-qwen",
    "pass_at_10": round(100.0 * pass10_count / len(all_ids), 4),
    "stop5_rate": round(100.0 * stop5_count / len(all_ids), 4),
    "stop5_stopped_acc": round(100.0 * stop5_correct / max(1, stop5_count), 4),
    "equal_token_k_lo": k_lo,
    "equal_token_k_hi": k_hi,
    "equal_token_mix_m": best_m,
    "token_saving_vs_fixed10_pct": round(100.0 * (1.0 - toks["stop5-agpv-g3"] / toks["fixed10-min"]), 2),
    "prm_call_saving_vs_fixed10_pct": round(100.0 * (1.0 - prms["stop5-agpv-g3"] / prms["fixed10-min"]), 2),
    "policies": rec,
    "mcnemar": mcnemar,
}

out_json = OUT_DIR / "summary_12032_dprm.json"
out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
os.sync()
print("===SUMMARY_JSON_START===", flush=True)
print(json.dumps(summary, indent=2), flush=True)
print("===SUMMARY_JSON_END===", flush=True)
print(f"[DONE] Saved {out_json} and {pool_out}", flush=True)
