"""Unified replay for all 18 settings (3 benchmarks x 3 generators x 2 PRMs).

One code path, one cost definition, exact token-matched baselines, paired bootstrap CIs,
exact McNemar tests with Holm correction across the 18 settings.

Cost definition (applies to every policy):
  tokens    = sum over sampled candidates of (prompt + completion tokens)
            + sum over PRM-scored candidates of PRM input tokens
  prm_calls = number of candidates scored by the PRM
"""
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import betainc

SCRATCH = Path(r"C:\Users\zhaqi\.gemini\antigravity\brain\23eea200-35a4-462d-bf72-b6f3624ac3c0\scratch")
DATA = SCRATCH / "data"
POOLS = SCRATCH / "unified_pools"
K = 10
RNG_SEED = 20261207
N_BOOT = 2000


# ----------------------------------------------------------------------------- loaders

def _bbh_format_map():
    m = {}
    p = DATA / "bbh" / "qwen-dprm-predictions.jsonl.gz"
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            m[d["id"]] = d.get("format_group", "")
    return m


def _mmlu_meta_map():
    m = {}
    p = POOLS / "mmlu-qwen-dprm.jsonl.gz"
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            m[d["id"]] = (d["gold"], d.get("category", ""))
    return m


def load_local_7b8b(bench, gen, prm):
    meta, order = {}, []
    with gzip.open(DATA / bench / f"{gen}-{prm}-predictions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            meta[d["id"]] = (d["gold"], d.get("category", ""), d.get("format_group", ""))
            order.append(d["id"])
    by_id = defaultdict(list)
    with gzip.open(DATA / bench / f"{gen}-replay-pool.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            s = d["scores"][prm]
            by_id[d["id"]].append((d["index"], {
                "answer": d["answer"], "step_scores": s["step_scores"],
                "gen_tok": d["input_tokens"] + d["output_tokens"],
                "prm_tok": s["prm_input_tokens"], "prm_calls": s["prm_calls"],
            }))
    rows = []
    for qid in order:
        cands = [c for _, c in sorted(by_id[qid], key=lambda x: x[0])][:K]
        assert len(cands) == K, (bench, gen, prm, qid)
        gold, cat, fmt = meta[qid]
        rows.append({"id": qid, "gold": gold, "category": cat, "format": fmt, "cands": cands})
    return rows


def load_unified(path, prm=None, fmt_map=None, meta_map=None):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if "cands" in d:  # already unified (one row per question)
                rows.append({"id": d["id"], "gold": d["gold"], "category": d.get("category", ""),
                             "format": (fmt_map or {}).get(d["id"], ""), "cands": d["cands"][:K]})
            else:  # compact 14B pool: one row per candidate, dual-PRM scores
                rows.append(d)
    if rows and "cands" in rows[0]:
        return rows
    by_id, meta, order = defaultdict(list), {}, []
    for d in rows:
        qid = d["id"]
        if qid not in meta:
            if "gold" in d:
                meta[qid] = (d["gold"], d.get("category", ""))
            else:
                meta[qid] = meta_map[qid]
            order.append(qid)
        s = d["scores"][prm]
        by_id[qid].append((d["index"], {
            "answer": d["answer"], "step_scores": s["step_scores"],
            "gen_tok": d["input_tokens"] + d["output_tokens"],
            "prm_tok": s["prm_input_tokens"], "prm_calls": s["prm_calls"],
        }))
    out = []
    for qid in order:
        cands = [c for _, c in sorted(by_id[qid], key=lambda x: x[0])][:K]
        assert len(cands) == K
        out.append({"id": qid, "gold": meta[qid][0], "category": meta[qid][1],
                    "format": (fmt_map or {}).get(qid, ""), "cands": cands})
    return out


def settings():
    """Yield (key, bench, gen, prm, loader) for all available settings."""
    fmt = _bbh_format_map()
    mmlu_meta = _mmlu_meta_map()
    for bench in ("mmlu", "agieval", "bbh"):
        for gen in ("qwen", "llama", "qwen14b"):
            for prm in ("dprm", "versa"):
                key = f"{bench}:{gen}-{prm}"
                if gen != "qwen14b" and bench in ("agieval", "bbh"):
                    yield key, bench, gen, prm, (lambda b=bench, g=gen, p=prm: load_local_7b8b(b, g, p))
                elif gen != "qwen14b":
                    path = POOLS / f"mmlu-{gen}-{prm}.jsonl.gz"
                    if path.exists():
                        yield key, bench, gen, prm, (lambda p=path: load_unified(p))
                else:
                    path = POOLS / f"{bench}-qwen14b-replay-pool.jsonl.gz"
                    if path.exists():
                        yield key, bench, gen, prm, (lambda p=path, pr=prm, b=bench: load_unified(
                            p, prm=pr, fmt_map=fmt if b == "bbh" else None,
                            meta_map=mmlu_meta if b == "mmlu" else None))


# ----------------------------------------------------------------------------- selectors

def valid(a):
    return a is not None and str(a).strip() != ""


def cmin(ss):
    return min(ss) if ss else 0.0


def sel_vote(cands):
    cnt, order = Counter(), []
    for c in cands:
        a = c["answer"]
        if valid(a):
            if a not in cnt:
                order.append(a)
            cnt[a] += 1
    return max(order, key=lambda a: cnt[a]) if cnt else None


def sel_min(cands):
    best, bs = None, -1e18
    for c in cands:
        s = cmin(c["step_scores"]) if valid(c["answer"]) else -1e9
        if s > bs:
            bs, best = s, c["answer"]
    return best


def sel_power(cands, gamma):
    w, order = defaultdict(float), []
    for c in cands:
        a = c["answer"]
        if not valid(a):
            continue
        if a not in w:
            order.append(a)
        w[a] += max(0.0, cmin(c["step_scores"])) ** gamma
    return max(order, key=lambda a: w[a]) if w else None


AGG = {
    "vote": lambda cs: sel_vote(cs),
    "min": lambda cs: sel_min(cs),
    "g1": lambda cs: sel_power(cs, 1),
    "g2": lambda cs: sel_power(cs, 2),
    "g3": lambda cs: sel_power(cs, 3),
}


def gen_cost(cands):
    return sum(c["gen_tok"] for c in cands)


def prm_cost(cands):
    return sum(c["prm_tok"] for c in cands), sum(c["prm_calls"] for c in cands)


def fixed_k(row, k, agg):
    cs = row["cands"][:k]
    pred = cs[0]["answer"] if k == 1 else AGG[agg](cs)
    g = gen_cost(cs)
    if agg == "vote" or k == 1:
        return pred == row["gold"], g, 0, 0
    pt, pc = prm_cost(cs)
    return pred == row["gold"], g + pt, pt, pc


def stop_m(row, m, agg):
    """Agreement gate: if first m valid answers agree, stop and answer; else sample to K and aggregate."""
    cs = row["cands"]
    head = [c["answer"] for c in cs[:m]]
    if all(valid(a) for a in head) and len(set(head)) == 1:
        return head[0] == row["gold"], gen_cost(cs[:m]), 0, 0, True
    ok, tok, pt, pc = fixed_k(row, K, agg)
    return ok, tok, pt, pc, False


def esc(row, w):
    """Early-Stopping Self-Consistency (Li et al., 2024): windows of size w, stop when a window is unanimous."""
    cs = row["cands"]
    n = 0
    while n < K:
        n_next = min(K, n + w)
        win = [c["answer"] for c in cs[n:n_next]]
        n = n_next
        if len(win) == w and all(valid(a) for a in win) and len(set(win)) == 1:
            break
    sub = cs[:n]
    return sel_vote(sub) == row["gold"], gen_cost(sub), 0, 0


def asc(row, thr=0.95):
    """Adaptive-Consistency (Aggarwal et al., 2023), Beta stopping criterion on the top-2 vote counts."""
    cs = row["cands"]
    for n in range(1, K + 1):
        cnt = Counter(c["answer"] for c in cs[:n] if valid(c["answer"]))
        if cnt:
            top = cnt.most_common(2)
            v1 = top[0][1]
            v2 = top[1][1] if len(top) > 1 else 0
            if 1.0 - betainc(v1 + 1, v2 + 1, 0.5) >= thr:
                break
    sub = cs[:n]
    return sel_vote(sub) == row["gold"], gen_cost(sub), 0, 0


# ----------------------------------------------------------------------------- stats

def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    ao, bo = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = ao + bo
    if n == 0:
        return 1.0, ao, bo
    k = min(ao, bo)
    lh = -n * math.log(2.0)
    lt = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + lh for i in range(k + 1)]
    mx = max(lt)
    return min(1.0, 2.0 * math.exp(mx) * sum(math.exp(t - mx) for t in lt)), ao, bo


def boot_ci(a, b, rng):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    idx = rng.integers(0, n, size=(N_BOOT, n), dtype=np.int32)
    means = d[idx].mean(axis=1) * 100.0
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    m = len(pvals)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def token_matched(per_k, target):
    """Deterministic mixture of adjacent K (first m questions use k_hi) matching a total-token target."""
    tot = {k: sum(x[1] for x in per_k[k]) for k in per_k}
    ks = sorted(per_k)
    if target >= tot[ks[-1]]:
        return [x[0] for x in per_k[ks[-1]]], tot[ks[-1]], sum(x[3] for x in per_k[ks[-1]]), True
    if target <= tot[ks[0]]:
        return [x[0] for x in per_k[ks[0]]], tot[ks[0]], sum(x[3] for x in per_k[ks[0]]), True
    k_lo = max(k for k in ks if tot[k] <= target)
    k_hi = k_lo + 1
    n = len(per_k[k_lo])
    cur, best_m, best = tot[k_lo], 0, abs(tot[k_lo] - target)
    for i in range(n):
        cur += per_k[k_hi][i][1] - per_k[k_lo][i][1]
        if abs(cur - target) < best:
            best, best_m = abs(cur - target), i + 1
    pick = [per_k[k_hi][i] if i < best_m else per_k[k_lo][i] for i in range(n)]
    return [x[0] for x in pick], sum(x[1] for x in pick), sum(x[3] for x in pick), False


# ----------------------------------------------------------------------------- main replay

def replay(rows):
    n = len(rows)
    res = {}

    def run(name, fn):
        out = [fn(r) for r in rows]
        res[name] = {"ok": [o[0] for o in out], "tok": sum(o[1] for o in out),
                     "prm_tok": sum(o[2] for o in out), "prm_calls": sum(o[3] for o in out)}
        return out

    run("e1", lambda r: fixed_k(r, 1, "vote"))
    run("vote@10", lambda r: fixed_k(r, K, "vote"))
    for w in (2, 3, 4, 5):
        run(f"esc-w{w}", lambda r, w=w: esc(r, w))
    run("asc-0.95", lambda r: asc(r, 0.95))
    for agg in ("min", "g1", "g3"):
        run(f"fixed10-{agg}", lambda r, a=agg: fixed_k(r, K, a))
    stop_info = None
    for agg in ("vote", "min", "g1", "g2", "g3"):
        out = run(f"stop5-{agg}", lambda r, a=agg: stop_m(r, 5, a)[:4])
    stop_flags = [stop_m(r, 5, "min")[4] for r in rows]

    # Pareto curves: Fixed-K (K=1..10) for vote/min/g3, Stop-m (m=2..6) for min/g3
    per_k = {agg: {k: [fixed_k(r, k, agg) for r in rows] for k in range(1, K + 1)} for agg in ("vote", "min", "g3")}
    curves = {}
    for agg in ("vote", "min", "g3"):
        curves[f"fixedK-{agg}"] = [{"k": k, "acc": 100.0 * sum(x[0] for x in per_k[agg][k]) / n,
                                    "tok": sum(x[1] for x in per_k[agg][k])} for k in range(1, K + 1)]
    for agg in ("min", "g3"):
        pts = []
        for m in range(2, 7):
            o = [stop_m(r, m, agg) for r in rows]
            pts.append({"m": m, "acc": 100.0 * sum(x[0] for x in o) / n, "tok": sum(x[1] for x in o),
                        "stop_rate": 100.0 * sum(x[4] for x in o) / n})
        curves[f"stopM-{agg}"] = pts

    # Token-matched baselines at the AGPV (stop5-g3) budget
    target = res["stop5-g3"]["tok"]
    for agg in ("vote", "min", "g3"):
        ok, tok, pc, capped = token_matched(per_k[agg], target)
        res[f"eqtok-{agg}"] = {"ok": ok, "tok": tok, "prm_tok": None, "prm_calls": pc, "capped": capped}

    summary = {"n": n, "stop5_rate": 100.0 * sum(stop_flags) / n,
               "stop5_acc": 100.0 * sum(r["cands"][0]["answer"] == r["gold"] for r, s in zip(rows, stop_flags) if s)
               / max(1, sum(stop_flags)),
               "pass@10": 100.0 * sum(any(c["answer"] == r["gold"] for c in r["cands"]) for r in rows) / n,
               "fixed10_tok": res["fixed10-min"]["tok"], "fixed10_prm_calls": res["fixed10-min"]["prm_calls"]}
    return res, curves, summary


COMPARISONS = [
    ("stop5-g3", "eqtok-min"),
    ("stop5-g3", "eqtok-g3"),
    ("stop5-g3", "eqtok-vote"),
    ("stop5-g3", "fixed10-min"),
    ("stop5-g3", "vote@10"),
    ("stop5-g3", "stop5-vote"),
    ("stop5-g3", "esc-w3"),
    ("stop5-g3", "asc-0.95"),
    ("stop5-g3", "stop5-min"),
    ("fixed10-g3", "fixed10-min"),
]


def main():
    rng = np.random.default_rng(RNG_SEED)
    report, all_curves = {}, {}
    for key, bench, gen, prm, loader in settings():
        rows = loader()
        res, curves, summ = replay(rows)
        n = summ["n"]
        pol = {}
        for name, r in res.items():
            pol[name] = {"acc": round(100.0 * sum(r["ok"]) / n, 2), "tok": int(r["tok"]),
                         "tok_vs_f10": round(100.0 * r["tok"] / summ["fixed10_tok"], 1),
                         "prm_calls": int(r["prm_calls"]) if r["prm_calls"] is not None else None}
            if r.get("capped"):
                pol[name]["capped_at_K10"] = True
        cmp_ = {}
        for a, b in COMPARISONS:
            p, ao, bo = mcnemar(res[a]["ok"], res[b]["ok"])
            lo, hi = boot_ci(res[a]["ok"], res[b]["ok"], rng)
            cmp_[f"{a}|{b}"] = {"delta": round(pol[a]["acc"] - pol[b]["acc"], 2), "p": p,
                                "ci95": [round(lo, 2), round(hi, 2)], "wins": ao, "losses": bo}
        report[key] = {"bench": bench, "gen": gen, "prm": prm, "summary": {k: round(v, 2) if isinstance(v, float) else v
                                                                             for k, v in summ.items()},
                       "policies": pol, "comparisons": cmp_}
        all_curves[key] = curves
        print(f"{key:22s} n={n:5d} stop={summ['stop5_rate']:5.1f}% | AGPV={pol['stop5-g3']['acc']:.2f} "
              f"EqTok-min={pol['eqtok-min']['acc']:.2f} EqTok-g3={pol['eqtok-g3']['acc']:.2f} "
              f"EqTok-vote={pol['eqtok-vote']['acc']:.2f} F10={pol['fixed10-min']['acc']:.2f} "
              f"Vote10={pol['vote@10']['acc']:.2f} S5vote={pol['stop5-vote']['acc']:.2f} "
              f"ESC3={pol['esc-w3']['acc']:.2f} ASC={pol['asc-0.95']['acc']:.2f} | "
              f"tok AGPV={pol['stop5-g3']['tok_vs_f10']}% vote10={pol['vote@10']['tok_vs_f10']}% "
              f"s5vote={pol['stop5-vote']['tok_vs_f10']}%", flush=True)

    # Holm correction across settings, per comparison family
    keys = list(report)
    for a, b in COMPARISONS:
        c = f"{a}|{b}"
        adj = holm([report[k]["comparisons"][c]["p"] for k in keys])
        for k, pa in zip(keys, adj):
            report[k]["comparisons"][c]["p_holm"] = pa

    (SCRATCH / "unified_replay_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (SCRATCH / "unified_pareto_curves.json").write_text(json.dumps(all_curves, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] {len(report)} settings -> unified_replay_results.json / unified_pareto_curves.json")


if __name__ == "__main__":
    main()
