import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

JOB = Path("/root/autodl-tmp/adaptive-ttc-lab/mmlu-pro-1400-qwen14b-20261203")
OUT_DIR = JOB / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def mcnemar_exact_p(a_corr, b_corr):
    a_only = sum(1 for a, b in zip(a_corr, b_corr) if a and not b)
    b_only = sum(1 for a, b in zip(a_corr, b_corr) if not a and b)
    n = a_only + b_only
    if n == 0:
        return 1.0, a_only, b_only
    k = min(a_only, b_only)
    log_half_n = -n * math.log(2.0)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(k + 1)
    ]
    m = max(log_terms)
    p = 2.0 * math.exp(m) * sum(math.exp(t - m) for t in log_terms)
    return min(1.0, p), a_only, b_only


def fmt_p(p):
    if p < 1e-4:
        return "<1e-4"
    if p < 1e-3:
        return f"{p:.4f}"
    return f"{p:.3f}"


def is_valid(a):
    return a is not None and str(a).strip() != ""


def cand_min(ss):
    return min(ss) if ss else 0.0


def cand_mean(ss):
    return sum(ss) / len(ss) if ss else 0.0


def check_stop5(c5):
    ans = [c["answer"] for c in c5]
    if len(ans) == 5 and all(is_valid(a) for a in ans) and len(set(ans)) == 1:
        return True, ans[0]
    return False, None


def sel_best(cands, fn):
    bi, bs = 0, -1e18
    for i, c in enumerate(cands):
        s = fn(c["step_scores"]) if is_valid(c["answer"]) else -1e9
        if s > bs:
            bs, bi = s, i
    return cands[bi]["answer"]


def sel_vote(cands):
    cnt = Counter(c["answer"] for c in cands if is_valid(c["answer"]))
    if not cnt:
        return None
    mc = max(cnt.values())
    for c in cands:
        a = c["answer"]
        if is_valid(a) and cnt[a] == mc:
            return a
    return None


def sel_wvote(cands, fn):
    w = defaultdict(float)
    order = []
    for c in cands:
        a = c["answer"]
        if not is_valid(a):
            continue
        if a not in w:
            order.append(a)
        w[a] += fn(c["step_scores"])
    if not w:
        return None
    return max(order, key=lambda a: w[a])


# Load frozen questions
qdata = json.loads(gzip.decompress((JOB / "questions.json.gz").read_bytes()))
questions = qdata["questions"]
assert len(questions) == 1400

# Load generation rows
gen_by_key = {}
for p in sorted((JOB / "generation" / "qwen14b").glob("[0-9]*/rows.jsonl.gz")):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gen_by_key[(r["id"], r["index"])] = r
assert len(gen_by_key) == 14000, f"Expected 14000 gen rows, got {len(gen_by_key)}"

summary = {}
for scorer in ("dprm", "versa"):
    sc_by_key = {}
    for p in sorted((JOB / "scores" / scorer / "qwen14b").glob("[0-9]*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                sc_by_key[(r["id"], r["index"])] = r
    assert len(sc_by_key) == 14000, f"Expected 14000 {scorer} rows, got {len(sc_by_key)}"

    policies = [
        "e1", "fixed10-vote", "fixed10-mean", "fixed10-min", "fixed10-wvote-min", "fixed10-wvote-mean",
        "stop5-vote", "stop5-mean", "stop5-min", "stop5-wvote-min", "stop5-wvote-mean"
    ]
    corr = {p: [] for p in policies}
    toks = {p: 0 for p in policies}
    prms = {p: 0 for p in policies}
    fk_corr = {k: [] for k in range(1, 11)}
    fk_toks = {k: [] for k in range(1, 11)}
    fk_prms = {k: [] for k in range(1, 11)}
    cats = []

    pass10 = stop5_cnt = stop5_ok = hard_cnt = hard_pass10 = 0
    hard_err = defaultdict(int)

    for q in questions:
        qid = q["id"]
        gold = q["answer"]
        cats.append(q["category"])
        cands = []
        for idx in range(10):
            g = gen_by_key[(qid, idx)]
            s = sc_by_key[(qid, idx)]
            cands.append({
                "index": idx,
                "answer": g["answer"],
                "step_scores": s["step_scores"],
                "gen_tok": g["input_tokens"] + g["output_tokens"],
                "prm_tok": s["prm_input_tokens"],
                "prm_call": s["prm_calls"],
            })

        any_ok = any(c["answer"] == gold for c in cands)
        if any_ok:
            pass10 += 1
        stopped, stop_ans = check_stop5(cands[:5])
        if stopped:
            stop5_cnt += 1
            if stop_ans == gold:
                stop5_ok += 1
        else:
            hard_cnt += 1
            if any_ok:
                hard_pass10 += 1

        # Fixed-K (1..10) min-step for exact equal-token mixture
        for k in range(1, 11):
            sub = cands[:k]
            pred_k = sub[0]["answer"] if k == 1 else sel_best(sub, cand_min)
            fk_corr[k].append(pred_k == gold)
            t_k = sum(c["gen_tok"] for c in sub) + (0 if k == 1 else sum(c["prm_tok"] for c in sub))
            p_k = 0 if k == 1 else sum(c["prm_call"] for c in sub)
            fk_toks[k].append(t_k)
            fk_prms[k].append(p_k)

        gen1 = cands[0]["gen_tok"]
        gen5 = sum(c["gen_tok"] for c in cands[:5])
        gen10 = sum(c["gen_tok"] for c in cands)
        prm10 = sum(c["prm_tok"] for c in cands)
        prmc10 = sum(c["prm_call"] for c in cands)

        f10_vote = sel_vote(cands)
        f10_mean = sel_best(cands, cand_mean)
        f10_min = sel_best(cands, cand_min)
        f10_wmin = sel_wvote(cands, cand_min)
        f10_wmean = sel_wvote(cands, cand_mean)

        res_map = {
            "e1": (cands[0]["answer"] == gold, gen1, 0),
            "fixed10-vote": (f10_vote == gold, gen10, 0),
            "fixed10-mean": (f10_mean == gold, gen10 + prm10, prmc10),
            "fixed10-min": (f10_min == gold, gen10 + prm10, prmc10),
            "fixed10-wvote-min": (f10_wmin == gold, gen10 + prm10, prmc10),
            "fixed10-wvote-mean": (f10_wmean == gold, gen10 + prm10, prmc10),
            "stop5-vote": ((stop_ans if stopped else f10_vote) == gold, gen5 if stopped else gen10, 0),
            "stop5-mean": ((stop_ans if stopped else f10_mean) == gold, gen5 if stopped else gen10 + prm10, 0 if stopped else prmc10),
            "stop5-min": ((stop_ans if stopped else f10_min) == gold, gen5 if stopped else gen10 + prm10, 0 if stopped else prmc10),
            "stop5-wvote-min": ((stop_ans if stopped else f10_wmin) == gold, gen5 if stopped else gen10 + prm10, 0 if stopped else prmc10),
            "stop5-wvote-mean": ((stop_ans if stopped else f10_wmean) == gold, gen5 if stopped else gen10 + prm10, 0 if stopped else prmc10),
        }
        for p, (ok, tk, pc) in res_map.items():
            corr[p].append(ok)
            toks[p] += tk
            prms[p] += pc
        if not stopped and any_ok:
            for p in ("stop5-vote", "stop5-min", "stop5-mean", "stop5-wvote-min", "stop5-wvote-mean"):
                if not res_map[p][0]:
                    hard_err[p] += 1

    # Equal-token fixed-K mixture matching stop5-min token budget (deterministic prefix of K_hi, rest K_lo)
    target_tok = toks["stop5-min"]
    tot_fk = {k: sum(fk_toks[k]) for k in range(1, 11)}
    k_lo = max(k for k in range(1, 11) if tot_fk[k] <= target_tok)
    k_hi = min(10, k_lo + 1)
    # Find deterministic prefix m of k_hi and rest k_lo closest to target_tok
    cur = tot_fk[k_lo]
    best_m, best_diff = 0, abs(cur - target_tok)
    for i in range(len(questions)):
        cur += fk_toks[k_hi][i] - fk_toks[k_lo][i]
        if abs(cur - target_tok) < best_diff:
            best_diff = abs(cur - target_tok)
            best_m = i + 1
    eqk_corr = [fk_corr[k_hi][i] if i < best_m else fk_corr[k_lo][i] for i in range(len(questions))]
    eqk_tok = sum(fk_toks[k_hi][i] if i < best_m else fk_toks[k_lo][i] for i in range(len(questions)))
    eqk_prm = sum(fk_prms[k_hi][i] if i < best_m else fk_prms[k_lo][i] for i in range(len(questions)))
    corr["equal-token-fixed-k"] = eqk_corr
    toks["equal-token-fixed-k"] = eqk_tok
    prms["equal-token-fixed-k"] = eqk_prm

    def mi_ma(cl):
        mi = 100.0 * sum(cl) / len(cl)
        by_c = defaultdict(list)
        for c, ok in zip(cats, cl):
            by_c[c].append(ok)
        ma = 100.0 * sum(sum(v) / len(v) for v in by_c.values()) / len(by_c)
        return mi, ma

    print(f"\n================ Qwen2.5-14B-Instruct + {scorer.upper()} (MMLU-Pro 1,400) ================")
    rec = {"metrics": {}, "mcnemar": {}, "decomp": {}}
    for p in policies + ["equal-token-fixed-k"]:
        mi, ma = mi_ma(corr[p])
        rec["metrics"][p] = {"micro": round(mi, 2), "macro": round(ma, 2), "tokens": toks[p], "prm_calls": prms[p]}
        print(f"  {p:20s}: micro={mi:6.2f}%  macro={ma:6.2f}%  tok={toks[p]/1e6:6.2f}M  prm={prms[p]:5d}")
    print(f"  (Equal-token fixed-K mixture: {best_m}x K={k_hi} + {1400-best_m}x K={k_lo})")
    print(f"  Decomp: Pass@10={100*pass10/1400:.2f}% | Stop5Rate={100*stop5_cnt/1400:.2f}% ({stop5_cnt}/1400) | Stop5Acc={100*stop5_ok/stop5_cnt:.2f}% (FP={stop5_cnt-stop5_ok}, {100*(stop5_cnt-stop5_ok)/1400:.2f}% of all)")
    print(f"  Hard Selection Loss ({hard_pass10}/{hard_cnt} solvable hard Qs): " +
          " ".join(f"{p}={100*hard_err[p]/hard_pass10:.2f}%" for p in ("stop5-vote", "stop5-min", "stop5-mean", "stop5-wvote-min", "stop5-wvote-mean")))
    rec["decomp"] = {
        "pass10_pct": round(100 * pass10 / 1400, 2),
        "stop5_rate_pct": round(100 * stop5_cnt / 1400, 2),
        "stop5_acc_pct": round(100 * stop5_ok / stop5_cnt, 2),
        "stop5_fp_cnt": stop5_cnt - stop5_ok,
        "stop5_fp_pct": round(100 * (stop5_cnt - stop5_ok) / 1400, 2),
        "hard_cnt": hard_cnt,
        "hard_pass10_cnt": hard_pass10,
        "hard_sel_loss_pct": {p: round(100 * hard_err[p] / hard_pass10, 2) for p in ("stop5-vote", "stop5-min", "stop5-mean", "stop5-wvote-min", "stop5-wvote-mean")},
    }
    for a, b in [
        ("stop5-min", "stop5-vote"),
        ("stop5-min", "stop5-mean"),
        ("stop5-min", "fixed10-min"),
        ("stop5-min", "equal-token-fixed-k"),
        ("stop5-wvote-min", "stop5-min"),
        ("stop5-wvote-min", "fixed10-min"),
        ("stop5-wvote-min", "equal-token-fixed-k"),
        ("fixed10-wvote-min", "fixed10-min"),
    ]:
        pv, ao, bo = mcnemar_exact_p(corr[a], corr[b])
        diff = rec["metrics"][a]["micro"] - rec["metrics"][b]["micro"]
        rec["mcnemar"][f"{a} vs {b}"] = {"diff": round(diff, 2), "p": pv, "a_only": ao, "b_only": bo}
        print(f"  McNemar {a:18s} vs {b:20s}: diff={diff:+6.2f}pp  p={fmt_p(pv):>6s} (+{ao}/-{bo})")
    summary[scorer] = rec

(OUT_DIR / "summary_14b_mmlu1400.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(f"\nSaved {OUT_DIR / 'summary_14b_mmlu1400.json'}")
