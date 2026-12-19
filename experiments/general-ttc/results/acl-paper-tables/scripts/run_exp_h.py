"""Experiment H (P1): Out-of-suite & Open-Ended Generalization Audit (Zero GPU).
Evaluates AGPV (m=5, gamma=3) vs EqTok-min, EqTok-g3, Fixed-10 (min/g3), Vote@10,
Stop5-vote, ESC-w3, ASC-0.95 + 20x permutations on:
  1) GPQA-Diamond (N=198, graduate-level science QA): 4 full settings (Qwen-7B/Llama-8B x dPRM/VersaPRM)
     with exact gen_tok + prm_tok accounting.
  2) MATH-500 (N=500, open-ended symbolic math): Llama-3.1-8B + dPRM (E2 pool, K=10, full step_rewards)
     and Qwen2.5-7B + dPRM (fixed K=10, mean_reward).
"""
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SCRATCH = Path(r"C:\Users\zhaqi\.gemini\antigravity\brain\23eea200-35a4-462d-bf72-b6f3624ac3c0\scratch")
sys.path.insert(0, str(SCRATCH))
import unified_replay as ur

K = 10
N_PERM = 20
RNG_SEED = 20261207


def eval_suite_rows(name, rows, has_exact_tok=True):
    """Run unified replay + 20x permutations on rows with schema:
    {id, gold, cands: [{answer, step_scores, gen_tok, prm_tok, prm_calls, is_correct (optional)}]}
    Note: for open-ended MATH-500, answer equivalence is pre-graded via `is_correct` per candidate,
    so we check correctness via the chosen candidate's `is_correct` (or `pred == gold` when exact string).
    """
    N = len(rows)

    def is_correct_pred(row, pred):
        if pred is None:
            return False
        if "gold" in row and row["gold"] is not None:
            return pred == row["gold"]
        # Open-ended math: look up any candidate with this canonical answer string
        for c in row["cands"]:
            if c["answer"] == pred:
                return bool(c["is_correct"])
        return False

    def fixed_k(row, k, agg):
        cs = row["cands"][:k]
        pred = cs[0]["answer"] if k == 1 else ur.AGG[agg](cs)
        g = sum(c["gen_tok"] for c in cs)
        if agg == "vote" or k == 1:
            return is_correct_pred(row, pred), g, 0, 0
        pt = sum(c["prm_tok"] for c in cs)
        pc = sum(c["prm_calls"] for c in cs)
        return is_correct_pred(row, pred), g + pt, pt, pc

    def stop_m(row, m, agg):
        cs = row["cands"]
        head = [c["answer"] for c in cs[:m]]
        if all(ur.valid(a) for a in head) and len(set(head)) == 1:
            return is_correct_pred(row, head[0]), sum(c["gen_tok"] for c in cs[:m]), 0, 0, True
        ok, tok, pt, pc = fixed_k(row, K, agg)
        return ok, tok, pt, pc, False

    def esc3(row):
        cs = row["cands"]
        n = 0
        while n < K:
            n_next = min(K, n + 3)
            win = [c["answer"] for c in cs[n:n_next]]
            n = n_next
            if len(win) == 3 and all(ur.valid(a) for a in win) and len(set(win)) == 1:
                break
        sub = cs[:n]
        return is_correct_pred(row, ur.sel_vote(sub)), sum(c["gen_tok"] for c in sub), 0, 0

    def asc95(row):
        cs = row["cands"]
        from scipy.special import betainc
        for n in range(1, K + 1):
            cnt = Counter(c["answer"] for c in cs[:n] if ur.valid(c["answer"]))
            if cnt:
                top = cnt.most_common(2)
                v1 = top[0][1]
                v2 = top[1][1] if len(top) > 1 else 0
                if 1.0 - betainc(v1 + 1, v2 + 1, 0.5) >= 0.95:
                    break
        sub = cs[:n]
        return is_correct_pred(row, ur.sel_vote(sub)), sum(c["gen_tok"] for c in sub), 0, 0

    def eval_all(rlist):
        out = {}
        # Fixed-K curves
        curves = {}
        for agg in ("vote", "min", "g3"):
            curves[agg] = []
            for k in range(1, K + 1):
                res = [fixed_k(r, k, agg) for r in rlist]
                oks = np.array([x[0] for x in res], bool)
                tok = sum(x[1] for x in res)
                pc = sum(x[3] for x in res)
                curves[agg].append((oks, tok, pc))

        f10_min_oks, f10_tok, f10_pc = curves["min"][K - 1]
        f10_g3_oks, _, _ = curves["g3"][K - 1]
        v10_oks, v10_tok, _ = curves["vote"][K - 1]
        e1_oks, e1_tok, _ = curves["vote"][0]

        s5_g3 = [stop_m(r, 5, "g3") for r in rlist]
        s5_min = [stop_m(r, 5, "min") for r in rlist]
        s5_vote = [stop_m(r, 5, "vote") for r in rlist]
        esc_r = [esc3(r) for r in rlist]
        asc_r = [asc95(r) for r in rlist]

        agpv_oks = np.array([x[0] for x in s5_g3], bool)
        agpv_tok = sum(x[1] for x in s5_g3)
        agpv_pc = sum(x[3] for x in s5_g3)
        s5_mask = np.array([x[4] for x in s5_g3], bool)

        # Exact token-matched baseline (deterministic paired expectation + single-seed match)
        def eqtok_det(target_tok, curve):
            for idx in range(len(curve) - 1):
                if curve[idx][1] <= target_tok <= curve[idx + 1][1]:
                    lo, hi = curve[idx][1], curve[idx + 1][1]
                    alpha = (target_tok - lo) / (hi - lo) if hi > lo else 0.0
                    a_lo = float(curve[idx][0].mean() * 100.0)
                    a_hi = float(curve[idx + 1][0].mean() * 100.0)
                    return a_lo + alpha * (a_hi - a_lo), idx + 1, alpha
            return float(curve[-1][0].mean() * 100.0), K, 0.0

        eq_min_acc, k_lo_m, alpha_m = eqtok_det(agpv_tok, curves["min"])
        eq_g3_acc, k_lo_g, alpha_g = eqtok_det(agpv_tok, curves["g3"])

        # Paired McNemar using deterministic split on fixed seed for eqtok
        rng = np.random.default_rng(RNG_SEED)
        u_draw = rng.random(N)
        eq_min_oks = np.where(u_draw < alpha_m, curves["min"][min(k_lo_m, K - 1)][0], curves["min"][k_lo_m - 1][0])
        eq_g3_oks = np.where(u_draw < alpha_g, curves["g3"][min(k_lo_g, K - 1)][0], curves["g3"][k_lo_g - 1][0])

        return {
            "n": N,
            "stop5_rate": round(float(s5_mask.mean() * 100.0), 2),
            "stop5_acc": round(float(agpv_oks[s5_mask].mean() * 100.0), 2) if s5_mask.any() else 0.0,
            "e1": round(float(e1_oks.mean() * 100.0), 2),
            "vote10": round(float(v10_oks.mean() * 100.0), 2),
            "stop5_vote": round(float(np.mean([x[0] for x in s5_vote]) * 100.0), 2),
            "esc3": round(float(np.mean([x[0] for x in esc_r]) * 100.0), 2),
            "asc95": round(float(np.mean([x[0] for x in asc_r]) * 100.0), 2),
            "eqtok_min": round(eq_min_acc, 2),
            "eqtok_g3": round(eq_g3_acc, 2),
            "f10_min": round(float(f10_min_oks.mean() * 100.0), 2),
            "f10_g3": round(float(f10_g3_oks.mean() * 100.0), 2),
            "agpv": round(float(agpv_oks.mean() * 100.0), 2),
            "tok_pct": round(agpv_tok / f10_tok * 100.0, 1),
            "prm_pct": round(agpv_pc / f10_pc * 100.0, 1),
            "d_eqtok_min": round(float(agpv_oks.mean() * 100.0) - eq_min_acc, 2),
            "d_eqtok_g3": round(float(agpv_oks.mean() * 100.0) - eq_g3_acc, 2),
            "d_f10_min": round(float((agpv_oks.mean() - f10_min_oks.mean()) * 100.0), 2),
            "d_vote10": round(float((agpv_oks.mean() - v10_oks.mean()) * 100.0), 2),
            "p_eqtok_min": round(ur.mcnemar(agpv_oks, eq_min_oks)[0], 5),
            "p_eqtok_g3": round(ur.mcnemar(agpv_oks, eq_g3_oks)[0], 5),
            "p_f10_min": round(ur.mcnemar(agpv_oks, f10_min_oks)[0], 5),
            "p_vote10": round(ur.mcnemar(agpv_oks, v10_oks)[0], 5),
            "has_exact_tok": has_exact_tok,
        }

    base = eval_all(rows)

    # 20x random permutations
    rng = np.random.default_rng(RNG_SEED)
    d_eqmin_list, d_eqg3_list, agpv_list = [], [], []
    for _ in range(N_PERM):
        prows = []
        for r in rows:
            perm = rng.permutation(K)
            prows.append({**r, "cands": [r["cands"][j] for j in perm]})
        pr = eval_all(prows)
        d_eqmin_list.append(pr["d_eqtok_min"])
        d_eqg3_list.append(pr["d_eqtok_g3"])
        agpv_list.append(pr["agpv"])

    base["perm20"] = {
        "agpv_mean": round(float(np.mean(agpv_list)), 2),
        "agpv_std": round(float(np.std(agpv_list, ddof=1)), 2),
        "d_eqtok_min_mean": round(float(np.mean(d_eqmin_list)), 2),
        "d_eqtok_min_std": round(float(np.std(d_eqmin_list, ddof=1)), 2),
        "d_eqtok_min_pos": int(np.sum(np.array(d_eqmin_list) > 0)),
        "d_eqtok_g3_mean": round(float(np.mean(d_eqg3_list)), 2),
        "d_eqtok_g3_std": round(float(np.std(d_eqg3_list, ddof=1)), 2),
        "d_eqtok_g3_pos": int(np.sum(np.array(d_eqg3_list) > 0)),
    }
    print(f"{name:28s} (N={N:3d}) | Stop5={base['stop5_rate']:5.1f}% (acc={base['stop5_acc']:5.1f}%) | "
          f"AGPV={base['agpv']:5.2f} EqMin={base['eqtok_min']:5.2f} ({base['d_eqtok_min']:+.2f}, p={base['p_eqtok_min']:.3g}) "
          f"EqG3={base['eqtok_g3']:5.2f} ({base['d_eqtok_g3']:+.2f}) F10={base['f10_min']:5.2f} Vote10={base['vote10']:5.2f} | "
          f"Tok={base['tok_pct']:4.1f}% PRM={base['prm_pct']:4.1f}% | "
          f"Perm20 dEqMin={base['perm20']['d_eqtok_min_mean']:+.2f}±{base['perm20']['d_eqtok_min_std']:.2f} ({base['perm20']['d_eqtok_min_pos']}/20)",
          flush=True)
    return base


def load_gpqa(gen, prm):
    p = Path(rf"d:\adaptive-ttc-lab\.pr-literature-baseline-replay\experiments\general-ttc\results\e2-literature-baseline-replay\gpqa-diamond-{gen}-{prm}.jsonl.gz")
    rows = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            cands = []
            for c in sorted(d["candidates"], key=lambda x: x["cot_id"])[:K]:
                cands.append({
                    "answer": c["answer"],
                    "step_scores": c["step_scores"],
                    "gen_tok": c["generation_input_tokens"] + c["generation_output_tokens"],
                    "prm_tok": c["prm_input_tokens"],
                    "prm_calls": c["prm_calls"],
                })
            rows.append({"id": d["task_id"], "gold": d["gold"], "cands": cands})
    return rows


def load_math500_llama(pool_name="e2"):
    base = Path(r"d:\adaptive-ttc-lab\.pr-amo-bench-early-stop-replay\experiments\llama-math500-step-prm-replay")
    scores = {}
    with open(base / "results" / "scores" / pool_name / "step_scores.jsonl", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            scores[(d["problem_id"], d["iteration"])] = d["step_rewards"]
    rows = []
    with gzip.open(base / "inputs" / f"{pool_name}_pool.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            pid = d["problem_id"]
            prob_tok = max(1, int(len(d["problem"]) / 4))
            cands = []
            for c in sorted(d["candidates"], key=lambda x: x["iteration"])[:K]:
                ss = scores[(pid, c["iteration"])]
                out_tok = max(1, int(sum(len(s) for s in c["steps"]) / 4))
                cands.append({
                    "answer": c["answer"],
                    "is_correct": bool(c["correct"]),
                    "step_scores": ss,
                    "gen_tok": prob_tok + out_tok,
                    "prm_tok": prob_tok + out_tok,  # PRM reads problem + solution
                    "prm_calls": 1,
                })
            rows.append({"id": str(pid), "gold": None, "cands": cands})
    return rows


def load_math500_qwen():
    p = Path(r"d:\adaptive-ttc-lab\.pr-amo-bench-early-stop-replay\experiments\llama-e4-online-ab\results\qwen-math500\fixed\predictions.jsonl")
    rows = []
    with open(p, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            # Per-question totals exist; approximate equal per-candidate tokens
            gtok_each = max(1, int((d["input_tokens"] + d["output_tokens"]) / max(1, len(d["candidates"]))))
            cands = []
            for c in sorted(d["candidates"], key=lambda x: x["iteration"])[:K]:
                mr = c["mean_reward"] if c["mean_reward"] is not None else 0.0
                cands.append({
                    "answer": c["predicted_answer"],
                    "is_correct": bool(c["is_correct"]),
                    "step_scores": [mr],  # mean_reward only
                    "gen_tok": gtok_each,
                    "prm_tok": gtok_each,
                    "prm_calls": 1,
                })
            rows.append({"id": str(d["problem_id"]), "gold": None, "cands": cands})
    return rows


def main():
    results = {}
    print("=== 1. GPQA-Diamond (N=198, Graduate Science QA, Exact Token Accounting) ===")
    for gen in ("qwen", "llama"):
        for prm in ("dprm", "versa"):
            k = f"gpqa:{gen}-{prm}"
            results[k] = eval_suite_rows(k, load_gpqa(gen, prm), has_exact_tok=True)

    print("\n=== 2. MATH-500 (N=500, Open-Ended Symbolic Math, Exact step_rewards / mean_reward) ===")
    results["math500:llama-dprm-e2"] = eval_suite_rows("math500:llama-dprm (E2)", load_math500_llama("e2"), has_exact_tok=False)
    results["math500:llama-dprm-e4"] = eval_suite_rows("math500:llama-dprm (E4)", load_math500_llama("e4"), has_exact_tok=False)
    results["math500:qwen-dprm-mean"] = eval_suite_rows("math500:qwen-dprm (mean)", load_math500_qwen(), has_exact_tok=False)

    (SCRATCH / "exp_h_open_ended.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n[DONE] Saved exp_h_open_ended.json")


if __name__ == "__main__":
    main()
