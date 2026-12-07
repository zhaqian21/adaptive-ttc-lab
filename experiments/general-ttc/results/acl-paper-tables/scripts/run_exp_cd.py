"""Experiments C (LOBO/LOGO hyperparameter selection) & D (20x candidate-order permutation)
across all 18 full-scale settings, using the exact same loaders & cost accounting as unified_replay.py.
"""
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SCRATCH = Path(r"C:\Users\zhaqi\.gemini\antigravity\brain\23eea200-35a4-462d-bf72-b6f3624ac3c0\scratch")
sys.path.insert(0, str(SCRATCH))
import unified_replay as ur

K = 10
M_GRID = [3, 4, 5, 6, 7]
G_GRID = [1.0, 2.0, 3.0, 4.0, "min"]  # "min" = gamma -> inf
N_PERM = 20
RNG_SEED = 20261207


def encode_rows(rows):
    """Pre-encode rows into compact Python/NumPy structures for fast sweeps & permutations."""
    N = len(rows)
    ans = np.full((N, K), -1, dtype=np.int32)
    gold = np.zeros(N, dtype=np.int32)
    cmin = np.zeros((N, K), dtype=np.float64)
    gtok = np.zeros((N, K), dtype=np.int64)
    ptok = np.zeros((N, K), dtype=np.int64)
    pcall = np.zeros((N, K), dtype=np.int64)

    for i, r in enumerate(rows):
        amap = {}
        g = r["gold"]
        amap[g] = 0
        gold[i] = 0
        for j, c in enumerate(r["cands"][:K]):
            a = c["answer"]
            if ur.valid(a):
                if a not in amap:
                    amap[a] = len(amap)
                ans[i, j] = amap[a]
            cmin[i, j] = max(0.0, ur.cmin(c["step_scores"])) if ur.valid(a) else -1.0
            gtok[i, j] = c["gen_tok"]
            ptok[i, j] = c["prm_tok"]
            pcall[i, j] = c["prm_calls"]
    return ans, gold, cmin, gtok, ptok, pcall


def sel_batch_agg(ans, cmin, k, gamma):
    """Select answer for first k candidates for all N questions.
    Ties broken by first-seen order (matching unified_replay.py).
    """
    N = ans.shape[0]
    a_sub = ans[:, :k]
    s_sub = cmin[:, :k]
    if gamma == "min":
        # argmax of cmin where ans >= 0 (invalid has cmin = -1.0)
        idx = np.argmax(s_sub, axis=1)
        preds = a_sub[np.arange(N), idx]
        return preds == 0
    # Power-min aggregation: weight = cmin**gamma for valid answers
    # Max distinct valid answers per question <= k <= 10; loop over unique answer ids 0..k
    w_sub = np.where(a_sub >= 0, np.power(np.maximum(0.0, s_sub), gamma), 0.0)
    # Vectorized accumulation over up to K+1 possible answer IDs (0..K)
    max_id = int(a_sub.max()) + 1 if a_sub.size else 1
    if max_id <= 0:
        return np.zeros(N, dtype=bool)
    # Accumulate weights per answer ID; break ties by earliest occurrence
    scores = np.full((N, max_id), -1.0, dtype=np.float64)
    first_pos = np.full((N, max_id), k + 1, dtype=np.int32)
    rows_idx = np.arange(N)
    for j in range(k):
        aj = a_sub[:, j]
        valid = aj >= 0
        r_v = rows_idx[valid]
        a_v = aj[valid]
        # initialize unseen to 0.0
        unseen = scores[r_v, a_v] < 0
        scores[r_v[unseen], a_v[unseen]] = 0.0
        first_pos[r_v[unseen], a_v[unseen]] = j
        scores[r_v, a_v] += w_sub[r_v, j]
    # Pick answer with max score, tie-break by smallest first_pos
    # Use lexsort-style composite key: score - eps * first_pos (safe since weights are float64)
    # Better: exact tie-breaking
    best_score = scores.max(axis=1, keepdims=True)
    is_best = (scores == best_score) & (scores >= 0)
    masked_pos = np.where(is_best, first_pos, k + 2)
    best_id = np.argmin(masked_pos, axis=1)
    has_valid = (best_score[:, 0] >= 0)
    return has_valid & (best_id == 0)


def eval_fixed_curve(ans, cmin, gtok, ptok, pcall, gamma):
    """Return lists of length K for acc (bool array), total_tok (int), total_pcall (int) for k=1..K."""
    N = ans.shape[0]
    accs, toks, pcalls = [], [], []
    cum_g = np.cumsum(gtok, axis=1)
    cum_p = np.cumsum(ptok, axis=1)
    cum_c = np.cumsum(pcall, axis=1)
    for k in range(1, K + 1):
        if k == 1:
            ok = (ans[:, 0] == 0)
            tok = int(cum_g[:, 0].sum())
            pc = 0
        else:
            ok = sel_batch_agg(ans, cmin, k, gamma)
            tok = int((cum_g[:, k - 1] + cum_p[:, k - 1]).sum())
            pc = int(cum_c[:, k - 1].sum())
        accs.append(ok)
        toks.append(tok)
        pcalls.append(pc)
    return accs, toks, pcalls


def eqtok_acc(target_tok, accs, toks):
    """Exact token-matched linear interpolation between bracketing k and k+1 (deterministic expectation)."""
    # Matches unified_replay.py's exact token-matched mixture
    for idx in range(len(toks) - 1):
        if toks[idx] <= target_tok <= toks[idx + 1]:
            lo, hi = toks[idx], toks[idx + 1]
            alpha = (target_tok - lo) / (hi - lo) if hi > lo else 0.0
            a_lo = float(accs[idx].mean() * 100.0)
            a_hi = float(accs[idx + 1].mean() * 100.0)
            return a_lo + alpha * (a_hi - a_lo)
    if target_tok < toks[0]:
        return float(accs[0].mean() * 100.0)
    return float(accs[-1].mean() * 100.0)


def eval_stop_m_gamma(ans, cmin, gtok, ptok, pcall, m, gamma, f10_ok, f10_tok_per_q, f10_pc_per_q):
    """Evaluate Stop-m + gamma."""
    head = ans[:, :m]
    all_valid = np.all(head >= 0, axis=1)
    all_same = np.all(head == head[:, :1], axis=1)
    stopped = all_valid & all_same
    stop_ok = (head[:, 0] == 0)
    ok = np.where(stopped, stop_ok, f10_ok)
    stop_tok = gtok[:, :m].sum(axis=1)
    tok = int(np.where(stopped, stop_tok, f10_tok_per_q).sum())
    pc = int(np.where(stopped, 0, f10_pc_per_q).sum())
    return ok, tok, pc, float(stopped.mean() * 100.0)


def main():
    t0 = time.time()
    exp_c = {}
    exp_d = {}

    for key, bench, gen, prm, loader in ur.settings():
        rows = loader()
        N = len(rows)
        ans, gold, cmin, gtok, ptok, pcall = encode_rows(rows)

        # ---- Precompute Fixed-K curves for gamma in G_GRID ----
        fixed_curves = {}
        for g in G_GRID:
            fixed_curves[str(g)] = eval_fixed_curve(ans, cmin, gtok, ptok, pcall, g)

        f10_tok_per_q = gtok.sum(axis=1) + ptok.sum(axis=1)
        f10_pc_per_q = pcall.sum(axis=1)
        f10_tok_total = int(f10_tok_per_q.sum())
        f10_pc_total = int(f10_pc_per_q.sum())

        min_accs, min_toks, _ = fixed_curves["min"]
        g3_accs, g3_toks, _ = fixed_curves["3.0"]

        # ---- Experiment C: (m, gamma) grid ----
        grid = {}
        for m in M_GRID:
            for g in G_GRID:
                g_key = str(g)
                f10_ok = fixed_curves[g_key][0][K - 1]
                ok, tok, pc, srate = eval_stop_m_gamma(
                    ans, cmin, gtok, ptok, pcall, m, g, f10_ok, f10_tok_per_q, f10_pc_per_q
                )
                acc = float(ok.mean() * 100.0)
                eq_min = eqtok_acc(tok, min_accs, min_toks)
                eq_g3 = eqtok_acc(tok, g3_accs, g3_toks)
                grid[f"m{m}_g{g_key}"] = {
                    "m": m, "gamma": g_key,
                    "acc": round(acc, 4),
                    "tok_pct": round(tok / f10_tok_total * 100.0, 2),
                    "prm_pct": round(pc / f10_pc_total * 100.0, 2),
                    "stop_rate": round(srate, 2),
                    "d_eqtok_min": round(acc - eq_min, 4),
                    "d_eqtok_g3": round(acc - eq_g3, 4),
                    "d_f10_min": round(acc - float(min_accs[K - 1].mean() * 100.0), 4),
                }
        exp_c[key] = {"bench": bench, "gen": gen, "prm": prm, "n": N, "grid": grid}

        # ---- Experiment D: 20x random candidate-order permutations ----
        rng = np.random.default_rng(RNG_SEED)
        perm_records = []
        for r in range(N_PERM):
            # Independent random permutation of 0..9 for each question
            rand_keys = rng.random((N, K))
            perm = np.argsort(rand_keys, axis=1)
            r_idx = np.arange(N)[:, None]
            p_ans = ans[r_idx, perm]
            p_cmin = cmin[r_idx, perm]
            p_gtok = gtok[r_idx, perm]
            p_ptok = ptok[r_idx, perm]
            p_pcall = pcall[r_idx, perm]

            p_min_accs, p_min_toks, _ = eval_fixed_curve(p_ans, p_cmin, p_gtok, p_ptok, p_pcall, "min")
            p_g3_accs, p_g3_toks, _ = eval_fixed_curve(p_ans, p_cmin, p_gtok, p_ptok, p_pcall, 3.0)
            p_f10_tok_q = p_gtok.sum(axis=1) + p_ptok.sum(axis=1)
            p_f10_pc_q = p_pcall.sum(axis=1)

            ok_agpv, tok_agpv, pc_agpv, srate_agpv = eval_stop_m_gamma(
                p_ans, p_cmin, p_gtok, p_ptok, p_pcall, 5, 3.0, p_g3_accs[K - 1], p_f10_tok_q, p_f10_pc_q
            )
            acc_agpv = float(ok_agpv.mean() * 100.0)
            acc_eq_min = eqtok_acc(tok_agpv, p_min_accs, p_min_toks)
            acc_eq_g3 = eqtok_acc(tok_agpv, p_g3_accs, p_g3_toks)
            acc_f10 = float(p_min_accs[K - 1].mean() * 100.0)
            perm_records.append({
                "agpv": acc_agpv,
                "eqtok_min": acc_eq_min,
                "eqtok_g3": acc_eq_g3,
                "f10_min": acc_f10,
                "d_eqtok_min": acc_agpv - acc_eq_min,
                "d_eqtok_g3": acc_agpv - acc_eq_g3,
                "d_f10_min": acc_agpv - acc_f10,
                "tok_pct": tok_agpv / float(p_f10_tok_q.sum()) * 100.0,
                "stop_rate": srate_agpv,
            })

        def agg_stat(field):
            vals = np.array([x[field] for x in perm_records])
            return {
                "mean": round(float(vals.mean()), 3),
                "std": round(float(vals.std(ddof=1)), 3),
                "min": round(float(vals.min()), 3),
                "max": round(float(vals.max()), 3),
                "pos_rate": int(np.sum(vals > 0)),
            }

        exp_d[key] = {
            "bench": bench, "gen": gen, "prm": prm, "n": N, "n_perm": N_PERM,
            "agpv": agg_stat("agpv"),
            "eqtok_min": agg_stat("eqtok_min"),
            "eqtok_g3": agg_stat("eqtok_g3"),
            "d_eqtok_min": agg_stat("d_eqtok_min"),
            "d_eqtok_g3": agg_stat("d_eqtok_g3"),
            "d_f10_min": agg_stat("d_f10_min"),
            "tok_pct": agg_stat("tok_pct"),
            "stop_rate": agg_stat("stop_rate"),
            "orig_agpv": grid["m5_g3.0"]["acc"],
            "orig_d_eqtok_min": grid["m5_g3.0"]["d_eqtok_min"],
            "orig_d_eqtok_g3": grid["m5_g3.0"]["d_eqtok_g3"],
        }
        print(f"{key:22s} | perm AGPV={exp_d[key]['agpv']['mean']:.2f}±{exp_d[key]['agpv']['std']:.2f} "
              f"d_eqMin={exp_d[key]['d_eqtok_min']['mean']:+.2f}±{exp_d[key]['d_eqtok_min']['std']:.2f} ({exp_d[key]['d_eqtok_min']['pos_rate']}/20) "
              f"d_eqG3={exp_d[key]['d_eqtok_g3']['mean']:+.2f}±{exp_d[key]['d_eqtok_g3']['std']:.2f} ({exp_d[key]['d_eqtok_g3']['pos_rate']}/20)",
              flush=True)

    # ---- Compute LOBO and LOGO selection for Experiment C ----
    cfgs = list(next(iter(exp_c.values()))["grid"].keys())

    def run_cv(group_field, group_vals):
        folds = {}
        for hold in group_vals:
            train_keys = [k for k, v in exp_c.items() if v[group_field] != hold]
            test_keys = [k for k, v in exp_c.items() if v[group_field] == hold]
            # Criterion 1: maximize mean d_eqtok_min on train
            best_eq = max(cfgs, key=lambda c: np.mean([exp_c[k]["grid"][c]["d_eqtok_min"] for k in train_keys]))
            # Criterion 2: maximize mean acc on train subject to mean tok_pct <= 75%
            elig = [c for c in cfgs if np.mean([exp_c[k]["grid"][c]["tok_pct"] for k in train_keys]) <= 75.0]
            best_acc75 = max(elig, key=lambda c: np.mean([exp_c[k]["grid"][c]["acc"] for k in train_keys]))
            # Oracle on test (max d_eqtok_min)
            oracle_eq = max(cfgs, key=lambda c: np.mean([exp_c[k]["grid"][c]["d_eqtok_min"] for k in test_keys]))

            def eval_cfg(c):
                return {
                    "cfg": c,
                    "test_acc": round(float(np.mean([exp_c[k]["grid"][c]["acc"] for k in test_keys])), 3),
                    "test_tok_pct": round(float(np.mean([exp_c[k]["grid"][c]["tok_pct"] for k in test_keys])), 2),
                    "test_d_eqtok_min": round(float(np.mean([exp_c[k]["grid"][c]["d_eqtok_min"] for k in test_keys])), 3),
                    "test_d_eqtok_g3": round(float(np.mean([exp_c[k]["grid"][c]["d_eqtok_g3"] for k in test_keys])), 3),
                }

            folds[hold] = {
                "selected_by_eqtok": eval_cfg(best_eq),
                "selected_by_acc75": eval_cfg(best_acc75),
                "fixed_m5_g3": eval_cfg("m5_g3.0"),
                "oracle_eqtok": eval_cfg(oracle_eq),
            }
        return folds

    cv_summary = {
        "LOBO": run_cv("bench", ["mmlu", "agieval", "bbh"]),
        "LOGO": run_cv("gen", ["qwen", "llama", "qwen14b"]),
        "LOPO": run_cv("prm", ["dprm", "versa"]),
    }

    (SCRATCH / "exp_c_lobo_logo.json").write_text(
        json.dumps({"settings": exp_c, "cv": cv_summary}, indent=2), encoding="utf-8"
    )
    (SCRATCH / "exp_d_permutations.json").write_text(
        json.dumps(exp_d, indent=2), encoding="utf-8"
    )

    print("\n=== Experiment C: Cross-Distribution Selection (LOBO / LOGO / LOPO) ===")
    for cv_name, folds in cv_summary.items():
        print(f"\n[{cv_name}]")
        for hold, res in folds.items():
            s1 = res["selected_by_eqtok"]
            s2 = res["selected_by_acc75"]
            f5 = res["fixed_m5_g3"]
            orc = res["oracle_eqtok"]
            print(f"  Hold={hold:8s} | sel_eq={s1['cfg']:8s}(dEq={s1['test_d_eqtok_min']:+.2f}, acc={s1['test_acc']:.2f}, tok={s1['test_tok_pct']:.1f}%) "
                  f"| sel_acc75={s2['cfg']:8s}(dEq={s2['test_d_eqtok_min']:+.2f}, acc={s2['test_acc']:.2f}, tok={s2['test_tok_pct']:.1f}%) "
                  f"| m5_g3(dEq={f5['test_d_eqtok_min']:+.2f}, acc={f5['test_acc']:.2f}, tok={f5['test_tok_pct']:.1f}%) "
                  f"| oracle={orc['cfg']:8s}(dEq={orc['test_d_eqtok_min']:+.2f})")

    # Macro summary for Experiment D
    mean_d_eqmin = np.mean([v["d_eqtok_min"]["mean"] for v in exp_d.values()])
    mean_std_eqmin = np.mean([v["d_eqtok_min"]["std"] for v in exp_d.values()])
    mean_d_eqg3 = np.mean([v["d_eqtok_g3"]["mean"] for v in exp_d.values()])
    mean_std_eqg3 = np.mean([v["d_eqtok_g3"]["std"] for v in exp_d.values()])
    pos_eqmin = sum(1 for v in exp_d.values() if v["d_eqtok_min"]["mean"] > 0)
    pos_eqg3 = sum(1 for v in exp_d.values() if v["d_eqtok_g3"]["mean"] > 0)
    print(f"\n=== Experiment D Macro (20 perms x 18 settings) ===")
    print(f"  d_eqtok_min: mean={mean_d_eqmin:+.2f} pp (avg within-setting std={mean_std_eqmin:.2f} pp), positive settings={pos_eqmin}/18")
    print(f"  d_eqtok_g3 : mean={mean_d_eqg3:+.2f} pp (avg within-setting std={mean_std_eqg3:.2f} pp), positive settings={pos_eqg3}/18")
    print(f"\n[DONE] Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
