"""Offline pool export and metrics from the historical 14B jobs. No service control."""
import gzip, json, math, hashlib
from collections import Counter, defaultdict
from pathlib import Path


def is_valid(a):
    return a is not None and str(a).strip() != ""


def cand_min(ss):
    return min(ss) if ss else 0.0


def cand_mean(ss):
    return (sum(ss) / len(ss)) if ss else 0.0


def select_vote(cands):
    cnt = Counter()
    order = []
    for c in cands:
        a = c["answer"]
        if not is_valid(a):
            continue
        if a not in cnt:
            order.append(a)
        cnt[a] += 1
    if not cnt:
        return None
    return max(order, key=lambda a: cnt[a])


def select_score(cands, fn):
    bi, bs = 0, -1e18
    for i, c in enumerate(cands):
        s = fn(c["step_scores"]) if is_valid(c["answer"]) else -1e9
        if s > bs:
            bs, bi = s, i
    return cands[bi]["answer"]


def select_gamma(cands, gamma):
    if gamma is None:
        return select_score(cands, cand_min)
    w = defaultdict(float)
    order = []
    for c in cands:
        a = c["answer"]
        if not is_valid(a):
            continue
        if a not in w:
            order.append(a)
        w[a] += max(0.0, cand_min(c["step_scores"])) ** gamma
    if not w:
        return None
    return max(order, key=lambda a: w[a])


def mcnemar_exact_p(a_ok, b_ok):
    a_only = sum(1 for a, b in zip(a_ok, b_ok) if a and not b)
    b_only = sum(1 for a, b in zip(a_ok, b_ok) if b and not a)
    n = a_only + b_only
    if n == 0:
        return a_only, b_only, 1.0
    k = min(a_only, b_only)
    # Exact two-sided binomial test p=0.5 using math.comb in log-safe sum
    # For large n, compute exact sum with math.comb / 2**n via Decimal or float ldexp
    total = 0.0
    for i in range(k + 1):
        # log2(comb(n, i)) - n
        c = math.comb(n, i)
        # Convert c * 2^(-n) safely
        b = c.bit_length()
        if b > 1000:
            shift = b - 1000
            val = math.ldexp(float(c >> shift), shift - n)
        else:
            val = math.ldexp(float(c), -n)
        total += val
    p = min(1.0, 2.0 * total)
    return a_only, b_only, p


def eval_job(job_dir: Path, bench_name: str, pool_out_path: Path):
    qs = json.loads(gzip.decompress((job_dir / "questions.json.gz").read_bytes()))["questions"]
    n = len(qs)
    gold_map = {q["id"]: q["answer"] for q in qs}
    cat_map = {q["id"]: q.get("category", "") for q in qs}
    fmt_map = {q["id"]: q.get("format_group", "") for q in qs}

    gen_by_id = defaultdict(list)
    for p in sorted((job_dir / "generation" / "qwen14b").glob("[0-9]*/rows.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                gen_by_id[r["id"]].append(r)

    scores_by_prm = {}
    for prm in ("dprm", "versa"):
        m = {}
        for p in sorted((job_dir / "scores" / prm / "qwen14b").glob("[0-9]*.jsonl.gz")):
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    m[(r["id"], r["index"])] = r
        scores_by_prm[prm] = m

    # Write compact replay pool (no full text/logprobs, keeps id, index, answer, input/output tokens, dual-PRM step_scores & prm_input_tokens)
    pool_out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(pool_out_path, "wt", encoding="utf-8", compresslevel=6) as out_f:
        for q in qs:
            qid = q["id"]
            cands = sorted(gen_by_id[qid], key=lambda x: x["index"])[:10]
            for c in cands:
                idx = c["index"]
                rec = {
                    "id": qid,
                    "gold": gold_map[qid],
                    "category": cat_map[qid],
                    "index": idx,
                    "answer": c["answer"],
                    "input_tokens": c["input_tokens"],
                    "output_tokens": c["output_tokens"],
                    "scores": {
                        prm: {
                            "step_scores": scores_by_prm[prm][(qid, idx)]["step_scores"],
                            "prm_input_tokens": scores_by_prm[prm][(qid, idx)]["prm_input_tokens"],
                            "prm_calls": scores_by_prm[prm][(qid, idx)]["prm_calls"],
                        }
                        for prm in ("dprm", "versa")
                    },
                }
                out_f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")

    # Compute full metrics for both PRMs
    summary = {
        "benchmark": bench_name,
        "n_questions": n,
        "generator": "Qwen/Qwen2.5-14B-Instruct",
        "prms": {},
    }

    # Generator-only stats
    pass10 = stop5_cnt = stop5_ok = 0
    for q in qs:
        qid = q["id"]
        g = gold_map[qid]
        cands = sorted(gen_by_id[qid], key=lambda x: x["index"])[:10]
        if any(c["answer"] == g for c in cands):
            pass10 += 1
        a5 = [c["answer"] for c in cands[:5]]
        if all(is_valid(a) for a in a5) and len(set(a5)) == 1:
            stop5_cnt += 1
            if a5[0] == g:
                stop5_ok += 1
    summary["pass_at_10"] = round(100.0 * pass10 / n, 2)
    summary["stop5_rate"] = round(100.0 * stop5_cnt / n, 2)
    summary["stop5_stopped_acc"] = round(100.0 * stop5_ok / max(1, stop5_cnt), 2)

    for prm in ("dprm", "versa"):
        rows = []
        for q in qs:
            qid = q["id"]
            cands = sorted(gen_by_id[qid], key=lambda x: x["index"])[:10]
            enriched = []
            for c in cands:
                sc = scores_by_prm[prm][(qid, c["index"])]
                enriched.append({
                    "answer": c["answer"],
                    "step_scores": sc["step_scores"],
                    "gen_tok": c["input_tokens"] + c["output_tokens"],
                    "prm_tok": sc["prm_input_tokens"],
                    "prm_calls": sc["prm_calls"],
                })
            rows.append((qid, gold_map[qid], enriched))

        # Policy evaluations
        e1_ok, vote_ok, f10_min_ok, f10_mean_ok, f10_g3_ok = [], [], [], [], []
        s5_min_ok, s5_mean_ok, s5_wvote_ok, s5_agpv_ok = [], [], [], []
        f10_tok = s5_tok = f10_prm = s5_prm = 0
        for qid, g, cands in rows:
            e1_ok.append(cands[0]["answer"] == g)
            vote_ok.append(select_vote(cands) == g)
            f10_min_ok.append(select_gamma(cands, None) == g)
            f10_mean_ok.append(select_score(cands, cand_mean) == g)
            f10_g3_ok.append(select_gamma(cands, 3) == g)

            q_f10_tok = sum(c["gen_tok"] + c["prm_tok"] for c in cands)
            q_f10_prm = sum(c["prm_calls"] for c in cands)
            f10_tok += q_f10_tok
            f10_prm += q_f10_prm

            a5 = [c["answer"] for c in cands[:5]]
            if all(is_valid(a) for a in a5) and len(set(a5)) == 1:
                ok = (a5[0] == g)
                s5_min_ok.append(ok)
                s5_mean_ok.append(ok)
                s5_wvote_ok.append(ok)
                s5_agpv_ok.append(ok)
                s5_tok += sum(c["gen_tok"] for c in cands[:5])
            else:
                s5_min_ok.append(select_gamma(cands, None) == g)
                s5_mean_ok.append(select_score(cands, cand_mean) == g)
                s5_wvote_ok.append(select_gamma(cands, 1) == g)
                s5_agpv_ok.append(select_gamma(cands, 3) == g)
                s5_tok += q_f10_tok
                s5_prm += q_f10_prm

        # Exact token-matched Equal-Token Fixed-K (mixture of adjacent K_lo and K_hi)
        k_toks = {}
        for k in range(1, 11):
            k_toks[k] = sum(sum(c["gen_tok"] + c["prm_tok"] for c in cands[:k]) for _, _, cands in rows)
        k_lo = 1
        for k in range(1, 10):
            if k_toks[k] <= s5_tok <= k_toks[k + 1]:
                k_lo = k
                break
        k_hi = min(10, k_lo + 1)
        # Find exact prefix m where m questions use k_hi and n-m use k_lo to match s5_tok
        best_m, best_diff = 0, 10**18
        cur_tok = k_toks[k_lo]
        for m in range(n + 1):
            diff = abs(cur_tok - s5_tok)
            if diff < best_diff:
                best_diff, best_m = diff, m
            if m < n:
                cands = rows[m][2]
                cur_tok += (cands[k_hi - 1]["gen_tok"] + cands[k_hi - 1]["prm_tok"])
        eq_ok = []
        eq_tok = eq_prm = 0
        for i, (qid, g, cands) in enumerate(rows):
            k = k_hi if i < best_m else k_lo
            eq_ok.append(select_gamma(cands[:k], None) == g)
            eq_tok += sum(c["gen_tok"] + c["prm_tok"] for c in cands[:k])
            eq_prm += sum(c["prm_calls"] for c in cands[:k])

        # Gamma sweep
        gs = {}
        for gam in (1, 2, 3, 4, 6, 8, 12, None):
            ok_cnt = 0
            for _, g, cands in rows:
                a5 = [c["answer"] for c in cands[:5]]
                if all(is_valid(a) for a in a5) and len(set(a5)) == 1:
                    pred = a5[0]
                else:
                    pred = select_gamma(cands, gam)
                if pred == g:
                    ok_cnt += 1
            gs["inf" if gam is None else str(gam)] = round(100.0 * ok_cnt / n, 2)

        def acc_pct(arr):
            return round(100.0 * sum(arr) / n, 2)

        ao_eq, bo_eq, p_eq = mcnemar_exact_p(s5_agpv_ok, eq_ok)
        ao_f10, bo_f10, p_f10 = mcnemar_exact_p(s5_agpv_ok, f10_min_ok)
        ao_v, bo_v, p_v = mcnemar_exact_p(s5_agpv_ok, vote_ok)
        ao_s5, bo_s5, p_s5 = mcnemar_exact_p(s5_agpv_ok, s5_min_ok)

        summary["prms"][prm] = {
            "token_saving_vs_fixed10_pct": round(100.0 * (1.0 - s5_tok / f10_tok), 2),
            "prm_saving_vs_fixed10_pct": round(100.0 * (1.0 - s5_prm / max(1, f10_prm)), 2),
            "fixed10_tokens": f10_tok,
            "stop5_tokens": s5_tok,
            "eq_tokens": eq_tok,
            "fixed10_prm_calls": f10_prm,
            "stop5_prm_calls": s5_prm,
            "eq_prm_calls": eq_prm,
            "policies": {
                "e1": acc_pct(e1_ok),
                "fixed10-vote": acc_pct(vote_ok),
                "equal-token-fixed-k": acc_pct(eq_ok),
                "stop5-wvote-min": acc_pct(s5_wvote_ok),
                "stop5-mean": acc_pct(s5_mean_ok),
                "stop5-min": acc_pct(s5_min_ok),
                "stop5-agpv-g3": acc_pct(s5_agpv_ok),
                "fixed10-min": acc_pct(f10_min_ok),
                "fixed10-mean": acc_pct(f10_mean_ok),
                "fixed10-agpv-g3": acc_pct(f10_g3_ok),
            },
            "mcnemar": {
                "agpv_vs_eq_tok": {"delta_pp": round(acc_pct(s5_agpv_ok) - acc_pct(eq_ok), 2), "a_only": ao_eq, "b_only": bo_eq, "p_value": p_eq},
                "agpv_vs_fixed10": {"delta_pp": round(acc_pct(s5_agpv_ok) - acc_pct(f10_min_ok), 2), "a_only": ao_f10, "b_only": bo_f10, "p_value": p_f10},
                "agpv_vs_vote10": {"delta_pp": round(acc_pct(s5_agpv_ok) - acc_pct(vote_ok), 2), "a_only": ao_v, "b_only": bo_v, "p_value": p_v},
                "agpv_vs_stop5min": {"delta_pp": round(acc_pct(s5_agpv_ok) - acc_pct(s5_min_ok), 2), "a_only": ao_s5, "b_only": bo_s5, "p_value": p_s5},
            },
            "gamma_sweep": gs,
        }
    return summary
