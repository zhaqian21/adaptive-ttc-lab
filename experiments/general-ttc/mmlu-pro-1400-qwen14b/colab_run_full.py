"""One-click resumable runner for Qwen2.5-14B-Instruct on remaining 10,632 MMLU-Pro questions (Colab A100 40G/80G)."""

import csv
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from scipy.special import betainc

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

JOB_DIR = Path("/content/drive/MyDrive/adaptive-ttc-lab/mmlu-pro-full-qwen14b")
MODELS_DIR = Path("/content/models")
RAW_MAIN = "https://raw.githubusercontent.com/zhaqian21/adaptive-ttc-lab/main"
RAW_PR72 = "https://raw.githubusercontent.com/zhaqian21/adaptive-ttc-lab/codex/mmlu-pro-1400-qwen14b"


def check_gpu():
    assert torch.cuda.is_available(), "No GPU detected!"
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[GPU] {name} | {vram_gb:.1f} GB VRAM", flush=True)
    stage1_done = (JOB_DIR / "generation" / "qwen14b" / "complete.json").exists()
    min_gb = 20.0 if stage1_done else 38.0
    assert vram_gb >= min_gb, f"Need >= {min_gb:.0f} GB VRAM, got {vram_gb:.1f} GB"
    return vram_gb >= 70.0


def fetch_framework():
    for p in (JOB_DIR / "code", JOB_DIR / "framework", JOB_DIR / "logs", MODELS_DIR):
        p.mkdir(parents=True, exist_ok=True)
    files = [
        (f"{RAW_MAIN}/experiments/general-ttc/inference.py", JOB_DIR / "framework" / "inference.py"),
        (f"{RAW_MAIN}/experiments/general-ttc/prepare.py", JOB_DIR / "framework" / "prepare.py"),
        (f"{RAW_MAIN}/experiments/general-ttc/assets.json", JOB_DIR / "framework" / "assets.json"),
        (f"{RAW_MAIN}/experiments/general-ttc/serve_prm.py", JOB_DIR / "framework" / "serve_prm.py"),
        (f"{RAW_PR72}/experiments/general-ttc/mmlu-pro-1400-qwen14b/collect.py", JOB_DIR / "code" / "collect.py"),
        (f"{RAW_PR72}/experiments/general-ttc/mmlu-pro-1400-qwen14b/prm_batch.py", JOB_DIR / "code" / "prm_batch.py"),
        (f"{RAW_PR72}/experiments/general-ttc/results/mmlu-pro-1400-qwen14b/qwen14b-replay-pool.jsonl.gz", JOB_DIR / "pr72_pool.jsonl.gz"),
        (f"{RAW_PR72}/experiments/general-ttc/results/mmlu-pro-1400-qwen14b/qwen14b-dprm-predictions.jsonl.gz", JOB_DIR / "pr72_dprm_preds.jsonl.gz"),
        (f"{RAW_PR72}/experiments/general-ttc/results/mmlu-pro-1400-qwen14b/qwen14b-versa-predictions.jsonl.gz", JOB_DIR / "pr72_versa_preds.jsonl.gz"),
    ]
    for url, dst in files:
        if not dst.exists():
            print(f"[FETCH] {dst.name}", flush=True)
            urllib.request.urlretrieve(url, dst)

    dprm_py = JOB_DIR / "framework" / "serve_dprm.py"
    if not dprm_py.exists():
        for candidate in (
            f"{RAW_MAIN}/experiments/general-ttc/e2-transfer/serve_dprm.py",
            f"{RAW_MAIN}/experiments/general-ttc/serve_dprm.py",
        ):
            try:
                urllib.request.urlretrieve(candidate, dprm_py)
                print(f"[FETCH] serve_dprm.py from {candidate}", flush=True)
                break
            except Exception:
                continue
    assert dprm_py.exists(), "Failed to fetch serve_dprm.py"

    cpath = JOB_DIR / "code" / "collect.py"
    src = cpath.read_text(encoding="utf-8")
    if "max_num_seqs=64," in src:
        src = src.replace("max_num_seqs=64,", 'max_num_seqs=generation.get("max_num_seqs", 48),')
        cpath.write_text(src, encoding="utf-8")


def prepare_questions(is_80g):
    done_qids = set()
    with gzip.open(JOB_DIR / "pr72_dprm_preds.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            done_qids.add(int(json.loads(line)["id"].split("_")[0]))
    assert len(done_qids) == 1400

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    assert len(ds) == 12032
    remaining = []
    for row in ds:
        qid = int(row["question_id"])
        if qid in done_qids:
            continue
        remaining.append({
            "id": f"mmlu-pro-{qid:05d}",
            "question_id": qid,
            "category": row["category"],
            "question": row["question"],
            "options": list(row["options"]),
            "answer": row["answer"],
        })
    assert len(remaining) == 10632

    payload = {
        "metadata": {"dataset": "mmlu-pro-remaining-10632", "questions": len(remaining)},
        "questions": remaining,
    }
    raw_bytes = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    q_sha = sha256(raw_bytes).hexdigest()
    q_path = JOB_DIR / "questions.json.gz"
    if not q_path.exists():
        with gzip.open(q_path, "wb") as f:
            f.write(raw_bytes)
    else:
        assert sha256(gzip.decompress(q_path.read_bytes())).hexdigest() == q_sha

    cfg = {
        "question_sha256": q_sha,
        "seed": 0,
        "k": 10,
        "batch_size": 48,
        "generation": {
            "max_tokens": 1024,
            "max_model_len": 4096,
            "max_num_seqs": 128 if is_80g else 48,
            "max_num_batched_tokens": 16384 if is_80g else 4096,
            "gpu_memory_utilization": 0.92,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_logprobs": 20,
            "logprobs_mode": "raw_logprobs",
        },
        "generators": {
            "qwen14b": {"path": "/content/models/Qwen2.5-14B-Instruct", "repo": "Qwen/Qwen2.5-14B-Instruct"}
        },
        "scorers": {
            "dprm": "/content/models/dprm_root",
            "versa": "/content/models/versa_root",
        },
    }
    (JOB_DIR / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"[PREP] 10,632 remaining questions ready | profile={'80G(128)' if is_80g else '40G(48)'}", flush=True)


def run_stage1_generate():
    if (JOB_DIR / "generation" / "qwen14b" / "complete.json").exists():
        print("[STAGE 1] Generation already complete, skipping.", flush=True)
        return
    qwen_dir = MODELS_DIR / "Qwen2.5-14B-Instruct"
    if not (qwen_dir / "model.safetensors.index.json").exists():
        print("[STAGE 1] Downloading Qwen/Qwen2.5-14B-Instruct (~1 min)...", flush=True)
        snapshot_download("Qwen/Qwen2.5-14B-Instruct", local_dir=str(qwen_dir), max_workers=8)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(JOB_DIR / "framework")
    subprocess.run([sys.executable, "-u", "-B", str(JOB_DIR / "code" / "collect.py"), "collect", "--job", str(JOB_DIR), "--name", "qwen14b"], env=env, check=True)
    shutil.rmtree(qwen_dir, ignore_errors=True)
    print("[STAGE 1] DONE!", flush=True)


def run_stage2_dprm():
    if (JOB_DIR / "scores" / "dprm" / "qwen14b" / "complete.json").exists():
        print("[STAGE 2] dPRM already complete, skipping.", flush=True)
        return
    root = MODELS_DIR / "dprm_root"
    if not (root / "dPRM-qwen" / "base" / "config.json").exists():
        print("[STAGE 2] Downloading dPRM base + adapter...", flush=True)
        snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", local_dir=str(root / "dPRM-qwen" / "base"), max_workers=8)
    if not (root / "dPRM-qwen" / "adapter" / "adapter_config.json").exists():
        snapshot_download("dongboklee/dPRM-qwen", revision="7fd33134e5b8ffd42da28532e20aca710d718859", local_dir=str(root / "dPRM-qwen" / "adapter"), max_workers=8)
    (root / "downloads").mkdir(parents=True, exist_ok=True)
    (root / "downloads" / "dprm-ready.json").write_text(json.dumps([
        {"subdirectory": "dPRM-qwen/base", "repo": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"},
        {"subdirectory": "dPRM-qwen/adapter", "repo": "dongboklee/dPRM-qwen", "revision": "7fd33134e5b8ffd42da28532e20aca710d718859"},
    ], indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(JOB_DIR / "framework")
    subprocess.run([sys.executable, "-u", "-B", str(JOB_DIR / "code" / "collect.py"), "score", "--job", str(JOB_DIR), "--name", "dprm"], env=env, check=True)
    shutil.rmtree(root, ignore_errors=True)
    print("[STAGE 2] dPRM DONE!", flush=True)


def run_stage3_versa():
    if (JOB_DIR / "scores" / "versa" / "qwen14b" / "complete.json").exists():
        print("[STAGE 3] VersaPRM already complete, skipping.", flush=True)
        return
    root = MODELS_DIR / "versa_root"
    if not (root / "prm_base" / "config.json").exists():
        print("[STAGE 3] Downloading VersaPRM base + adapter...", flush=True)
        snapshot_download("UW-Madison-Lee-Lab/Llama-PRM800K", revision="1973a85d64b7a00e50a278b31a6558804bf952eb", local_dir=str(root / "prm_base"), max_workers=8)
    if not (root / "prm_adapter" / "adapter_config.json").exists():
        snapshot_download("UW-Madison-Lee-Lab/VersaPRM", revision="cd537f770b8077e31b10c7dc6cfd27f582e5de51", local_dir=str(root / "prm_adapter"), max_workers=8)
    fw_assets = json.loads((JOB_DIR / "framework" / "assets.json").read_text(encoding="utf-8"))
    (root / "assets.json").write_text(json.dumps({k: fw_assets[k] for k in ("prm_base", "prm_adapter")}, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(JOB_DIR / "framework")
    subprocess.run([sys.executable, "-u", "-B", str(JOB_DIR / "code" / "collect.py"), "score", "--job", str(JOB_DIR), "--name", "versa"], env=env, check=True)
    shutil.rmtree(root, ignore_errors=True)
    print("[STAGE 3] VersaPRM DONE!", flush=True)


def run_stage4_merge_and_replay():
    out_dir = JOB_DIR / "final_12032_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    def mcnemar_exact_p(a_corr, b_corr):
        ao = sum(1 for a, b in zip(a_corr, b_corr) if a and not b)
        bo = sum(1 for a, b in zip(a_corr, b_corr) if not a and b)
        n = ao + bo
        if n == 0: return 1.0, ao, bo
        k = min(ao, bo)
        lh = -n * math.log(2.0)
        lt = [math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)+lh for i in range(k+1)]
        m = max(lt)
        return min(1.0, 2.0 * math.exp(m) * sum(math.exp(t-m) for t in lt)), ao, bo

    def is_valid(a): return a is not None and str(a).strip() != ""
    def cand_min(ss): return min(ss) if ss else 0.0
    def cand_mean(ss): return sum(ss)/len(ss) if ss else 0.0
    def sel_best(cands, fn): return max(cands, key=lambda c: fn(c["step_scores"]) if is_valid(c["answer"]) else -1e9)["answer"]
    def sel_vote(cands):
        cnt = Counter(c["answer"] for c in cands if is_valid(c["answer"]))
        if not cnt: return None
        mc = max(cnt.values())
        for c in cands:
            if is_valid(c["answer"]) and cnt[c["answer"]] == mc: return c["answer"]
        return None
    def sel_power_min(cands, gamma=3):
        w, order = defaultdict(float), []
        for c in cands:
            a = c["answer"]
            if not is_valid(a): continue
            if a not in w: order.append(a)
            w[a] += max(0.0, cand_min(c["step_scores"])) ** gamma
        return max(order, key=lambda a: w[a]) if w else None

    gold_by_id, pool_by_id = {}, defaultdict(list)
    with gzip.open(JOB_DIR / "pr72_dprm_preds.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line); gold_by_id[d["id"]] = d["gold"]
    with gzip.open(JOB_DIR / "pr72_pool.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line); pool_by_id[d["id"]].append(d)

    rem_q = json.loads(gzip.decompress((JOB_DIR / "questions.json.gz").read_bytes()))["questions"]
    for q in rem_q: gold_by_id[q["id"]] = q["answer"]
    gen_rem = {}
    for p in sorted((JOB_DIR / "generation" / "qwen14b").glob("[0-9]*/rows.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f: r = json.loads(line); gen_rem[(r["id"], r["index"])] = r
    sc_rem = {"dprm": {}, "versa": {}}
    for sc in ("dprm", "versa"):
        for p in sorted((JOB_DIR / "scores" / sc / "qwen14b").glob("[0-9]*.jsonl.gz")):
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for line in f: r = json.loads(line); sc_rem[sc][(r["id"], r["index"])] = r
    for q in rem_q:
        qid = q["id"]
        for idx in range(10):
            g = gen_rem[(qid, idx)]
            pool_by_id[qid].append({
                "id": qid, "index": idx, "seed": g["seed"], "answer": g["answer"],
                "confidence": g["confidence"], "finish_reason": g["finish_reason"],
                "input_tokens": g["input_tokens"], "output_tokens": g["output_tokens"],
                "scores": {"dprm": sc_rem["dprm"][(qid, idx)], "versa": sc_rem["versa"][(qid, idx)]},
            })

    all_ids = sorted(pool_by_id.keys())
    assert len(all_ids) == 12032, f"Expected 12032, got {len(all_ids)}"
    with gzip.open(out_dir / "qwen14b-full-12032-replay-pool.jsonl.gz", "wt", encoding="utf-8") as f:
        for qid in all_ids:
            for c in sorted(pool_by_id[qid], key=lambda x: x["index"]):
                f.write(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n")

    summary = {}
    for sc in ("dprm", "versa"):
        pols = ["e1", "fixed10-vote", "fixed10-min", "stop5-vote", "stop5-min", "stop5-mean", "stop5-agpv-g3", "stop5-wvote-min"]
        corr, toks, prms = {p: [] for p in pols}, {p: 0 for p in pols}, {p: 0 for p in pols}
        fk_corr, fk_toks, fk_prms = {k: [] for k in range(1, 11)}, {k: [] for k in range(1, 11)}, {k: [] for k in range(1, 11)}
        for qid in all_ids:
            gold = gold_by_id[qid]
            raw_c = sorted(pool_by_id[qid], key=lambda x: x["index"])[:10]
            cands = [{"answer": c["answer"], "step_scores": c["scores"][sc]["step_scores"], "gen_tok": c["input_tokens"]+c["output_tokens"], "prm_tok": c["scores"][sc]["prm_input_tokens"], "prm_call": c["scores"][sc]["prm_calls"]} for c in raw_c]
            a5 = [c["answer"] for c in cands[:5]]
            stopped = all(is_valid(a) for a in a5) and len(set(a5)) == 1
            sa = a5[0] if stopped else None
            for k in range(1, 11):
                sub = cands[:k]
                pk = sub[0]["answer"] if k == 1 else sel_best(sub, cand_min)
                fk_corr[k].append(pk == gold)
                fk_toks[k].append(sum(c["gen_tok"] for c in sub) + (0 if k == 1 else sum(c["prm_tok"] for c in sub)))
                fk_prms[k].append(0 if k == 1 else sum(c["prm_call"] for c in sub))
            g1, g5, g10 = cands[0]["gen_tok"], sum(c["gen_tok"] for c in cands[:5]), sum(c["gen_tok"] for c in cands)
            p10, pc10 = sum(c["prm_tok"] for c in cands), sum(c["prm_call"] for c in cands)
            f10_v, f10_min, f10_mean = sel_vote(cands), sel_best(cands, cand_min), sel_best(cands, cand_mean)
            f10_g3, f10_g1 = sel_power_min(cands, 3), sel_power_min(cands, 1)
            rm = {
                "e1": (cands[0]["answer"] == gold, g1, 0),
                "fixed10-vote": (f10_v == gold, g10, 0),
                "fixed10-min": (f10_min == gold, g10 + p10, pc10),
                "stop5-vote": ((sa if stopped else f10_v) == gold, g5 if stopped else g10, 0),
                "stop5-min": ((sa if stopped else f10_min) == gold, g5 if stopped else g10 + p10, 0 if stopped else pc10),
                "stop5-mean": ((sa if stopped else f10_mean) == gold, g5 if stopped else g10 + p10, 0 if stopped else pc10),
                "stop5-agpv-g3": ((sa if stopped else f10_g3) == gold, g5 if stopped else g10 + p10, 0 if stopped else pc10),
                "stop5-wvote-min": ((sa if stopped else f10_g1) == gold, g5 if stopped else g10 + p10, 0 if stopped else pc10),
            }
            for p, (ok, tk, pc) in rm.items(): corr[p].append(ok); toks[p] += tk; prms[p] += pc

        target = toks["stop5-min"]
        tot_fk = {k: sum(fk_toks[k]) for k in range(1, 11)}
        k_lo = max(k for k in range(1, 11) if tot_fk[k] <= target)
        k_hi = min(10, k_lo + 1)
        cur, best_m, best_diff = tot_fk[k_lo], 0, abs(tot_fk[k_lo] - target)
        for i in range(len(all_ids)):
            cur += fk_toks[k_hi][i] - fk_toks[k_lo][i]
            if abs(cur - target) < best_diff: best_diff, best_m = abs(cur - target), i + 1
        corr["equal-token-fixed-k"] = [fk_corr[k_hi][i] if i < best_m else fk_corr[k_lo][i] for i in range(len(all_ids))]
        toks["equal-token-fixed-k"] = sum(fk_toks[k_hi][i] if i < best_m else fk_toks[k_lo][i] for i in range(len(all_ids)))
        prms["equal-token-fixed-k"] = sum(fk_prms[k_hi][i] if i < best_m else fk_prms[k_lo][i] for i in range(len(all_ids)))

        print(f"\n=== Qwen2.5-14B + {sc.upper()} (MMLU-Pro FULL 12,032) ===", flush=True)
        rec = {}
        for p in pols + ["equal-token-fixed-k"]:
            acc = 100.0 * sum(corr[p]) / len(all_ids)
            rec[p] = {"acc": round(acc, 2), "tokens": toks[p], "prm_calls": prms[p]}
            print(f"  {p:20s}: {acc:6.2f}% | tok={toks[p]/1e6:6.2f}M | prm={prms[p]:6d}", flush=True)
        for a, b in [("stop5-agpv-g3", "equal-token-fixed-k"), ("stop5-agpv-g3", "fixed10-min"), ("stop5-min", "equal-token-fixed-k")]:
            pv, ao, bo = mcnemar_exact_p(corr[a], corr[b])
            print(f"  McNemar {a} vs {b}: {rec[a]['acc']-rec[b]['acc']:+.2f}pp (p={pv:.4g}, +{ao}/-{bo})", flush=True)
        summary[f"qwen14b-{sc}"] = rec

    (out_dir / "summary_12032.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ALL DONE] Full 12,032 results saved to {out_dir}", flush=True)


if __name__ == "__main__":
    is_80g = check_gpu()
    fetch_framework()
    prepare_questions(is_80g)
    run_stage1_generate()
    run_stage2_dprm()
    run_stage3_versa()
    run_stage4_merge_and_replay()
