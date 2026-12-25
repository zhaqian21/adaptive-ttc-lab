import gzip
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

JOB_DIR = Path("/root/autodl-tmp/adaptive-ttc-lab/mmlu-pro-1400-qwen14b-20261203")
MODEL_DIR = Path("/root/autodl-tmp/adaptive-ttc-lab/general-ttc/models-next/Qwen2.5-14B-Instruct")
OUT_DIR = JOB_DIR / "pairwise_judge_pilot"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(JOB_DIR / "framework"))
from inference import Task
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

def is_valid(a):
    return a is not None and str(a).strip() != ""

def cand_min(ss):
    return min(ss) if ss else 0.0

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

def rank_power_min(cands, gamma=3):
    w, order = defaultdict(float), []
    for c in cands:
        a = c["answer"]
        if not is_valid(a):
            continue
        if a not in w:
            order.append(a)
        w[a] += max(0.0, cand_min(c["step_scores"])) ** gamma
    ranked = sorted(order, key=lambda a: -w[a])
    return ranked, w

def format_solution(c, flag_weakest=False):
    steps = c["steps"]
    scores = c["step_scores"]
    weak_idx = None
    if flag_weakest and steps and scores and len(scores) == len(steps):
        weak_idx = min(range(len(scores)), key=lambda i: scores[i])
    lines = []
    for i, st in enumerate(steps):
        tag = "  <-- [FLAGGED: lowest verifier score; inspect carefully]" if i == weak_idx else ""
        lines.append(f"Step {i+1}: {st}{tag}")
    lines.append(f"FINAL: {c['answer']}")
    return "\n".join(lines)

def build_judge_messages(q_prompt, c_a, c_b, localized=False):
    sol_a = format_solution(c_a, flag_weakest=localized)
    sol_b = format_solution(c_b, flag_weakest=localized)
    if localized:
        sys_msg = (
            "You are a rigorous reasoning verifier. Two candidate solutions propose different final answers. "
            "An external step verifier has flagged the single most suspicious step in each solution. "
            "Carefully check both flagged steps and the overall reasoning for calculation, factual, or logical errors, "
            "then choose which solution is more likely to be correct."
        )
        usr_msg = (
            f"{q_prompt}\n\n"
            f"=== Solution A (Answer: {c_a['answer']}) ===\n{sol_a}\n\n"
            f"=== Solution B (Answer: {c_b['answer']}) ===\n{sol_b}\n\n"
            "Instructions:\n"
            "1. Inspect the flagged step in Solution A and check if it contains an error.\n"
            "2. Inspect the flagged step in Solution B and check if it contains an error.\n"
            "3. Briefly state which solution's reasoning is sound and end with a separate final line: WINNER: A or WINNER: B"
        )
    else:
        sys_msg = (
            "You are a rigorous reasoning verifier. Two candidate solutions propose different final answers. "
            "Carefully check both solutions for calculation, factual, or logical errors, "
            "then choose which solution is more likely to be correct."
        )
        usr_msg = (
            f"{q_prompt}\n\n"
            f"=== Solution A (Answer: {c_a['answer']}) ===\n{sol_a}\n\n"
            f"=== Solution B (Answer: {c_b['answer']}) ===\n{sol_b}\n\n"
            "Briefly compare both solutions, identify any error, and end with a separate final line: WINNER: A or WINNER: B"
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}]

WIN_RE = re.compile(r"WINNER\s*:\s*\*{0,2}\s*([AB])\b", re.I)
FALLBACK_RE = re.compile(r"\bSolution\s+([AB])\b", re.I)

def parse_winner(text):
    matches = WIN_RE.findall(text)
    if matches:
        return matches[-1].upper()
    fb = FALLBACK_RE.findall(text)
    if fb:
        return fb[-1].upper()
    return None

t0 = time.monotonic()
q_data = json.loads(gzip.decompress((JOB_DIR / "questions.json.gz").read_bytes()))
q_list = q_data["questions"] if isinstance(q_data, dict) else q_data
q_by_id = {q["id"]: q for q in q_list}
all_ids = [q["id"] for q in q_list]
N = len(all_ids)
print(f"[DATA] Loaded {N} questions from {JOB_DIR}", flush=True)

gen_map = {}
for sp in sorted((JOB_DIR / "generation" / "qwen14b").glob("[0-9]*/rows.jsonl.gz")):
    with gzip.open(sp, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gen_map[(r["id"], r["index"])] = r
assert len(gen_map) == N * 10, f"Gen count mismatch: {len(gen_map)}"

sc_map = {"dprm": {}, "versa": {}}
for sc in ("dprm", "versa"):
    for sp in sorted((JOB_DIR / "scores" / sc / "qwen14b").glob("[0-9]*.jsonl.gz")):
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                sc_map[sc][(r["id"], r["index"])] = r
    assert len(sc_map[sc]) == N * 10, f"{sc} count mismatch: {len(sc_map[sc])}"
print(f"[DATA] Loaded all gen + dPRM + VersaPRM shards in {time.monotonic()-t0:.1f}s", flush=True)

q_prompts = {qid: Task(q["id"], q["category"], q["question"], tuple(q["options"])).prompt() for qid, q in q_by_id.items()}

eval_data = {}
prompt_msgs = []
prompt_key_to_idx = {}

for sc in ("dprm", "versa"):
    per_q = {}
    for qid in all_ids:
        gold = q_by_id[qid]["answer"]
        cands = []
        for idx in range(10):
            g = gen_map[(qid, idx)]
            s = sc_map[sc][(qid, idx)]
            cands.append({
                "index": idx,
                "answer": g["answer"],
                "steps": g["steps"],
                "step_scores": s["step_scores"],
                "gen_tok": g["input_tokens"] + g["output_tokens"],
                "prm_tok": s["prm_input_tokens"],
                "prm_call": s["prm_calls"],
            })
        a5 = [c["answer"] for c in cands[:5]]
        stopped = all(is_valid(a) for a in a5) and len(set(a5)) == 1
        ranked, weights = rank_power_min(cands, gamma=3)
        f10_min = max(cands, key=lambda c: cand_min(c["step_scores"]) if is_valid(c["answer"]) else -1e9)["answer"]

        entry = {
            "gold": gold,
            "stopped": stopped,
            "sa": a5[0] if stopped else None,
            "f10_min": f10_min,
            "ranked": ranked,
            "g5": sum(c["gen_tok"] for c in cands[:5]),
            "g10": sum(c["gen_tok"] for c in cands),
            "p10": sum(c["prm_tok"] for c in cands),
            "pc10": sum(c["prm_call"] for c in cands),
            "ratio": None,
            "judge_keys": None,
        }
        if not stopped and len(ranked) >= 2:
            a1, a2 = ranked[0], ranked[1]
            entry["ratio"] = weights[a2] / max(1e-12, weights[a1])
            c1 = max([c for c in cands if c["answer"] == a1], key=lambda c: cand_min(c["step_scores"]))
            c2 = max([c for c in cands if c["answer"] == a2], key=lambda c: cand_min(c["step_scores"]))
            jkeys = {}
            for mode, loc in (("van", False), ("loc", True)):
                for order_name, ca, cb in (("ab", c1, c2), ("ba", c2, c1)):
                    k = (qid, mode, ca["index"], cb["index"], sc if loc else "any")
                    if k not in prompt_key_to_idx:
                        prompt_key_to_idx[k] = len(prompt_msgs)
                        prompt_msgs.append(build_judge_messages(q_prompts[qid], ca, cb, localized=loc))
                    jkeys[f"{mode}_{order_name}"] = k
            entry["judge_keys"] = jkeys
            entry["a1"] = a1
            entry["a2"] = a2
        per_q[qid] = entry
    eval_data[sc] = per_q

print(f"[JUDGE] Running {len(prompt_msgs)} unique 14B judge calls via vLLM...", flush=True)
tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompt_msgs]

t_gen = time.monotonic()
llm = LLM(
    model=str(MODEL_DIR),
    dtype="bfloat16",
    max_model_len=6144,
    gpu_memory_utilization=0.90,
    enforce_eager=False,
)
params = SamplingParams(temperature=0.0, max_tokens=512)
outputs = llm.generate(texts, params)
print(f"[JUDGE] Completed {len(outputs)} calls in {time.monotonic()-t_gen:.1f}s!", flush=True)

judge_res = []
for out in outputs:
    o = out.outputs[0]
    judge_res.append({
        "winner": parse_winner(o.text),
        "in_tok": len(out.prompt_token_ids),
        "out_tok": len(o.token_ids),
    })

summary = {"n": N, "unique_judge_calls": len(outputs)}
for sc in ("dprm", "versa"):
    per_q = eval_data[sc]
    f10_corr, agpv_corr, top2_corr = [], [], []
    f10_tok, agpv_tok, f10_prm, agpv_prm = 0, 0, 0, 0

    for qid in all_ids:
        e = per_q[qid]
        gold = e["gold"]
        f10_corr.append(e["f10_min"] == gold)
        f10_tok += e["g10"] + e["p10"]
        f10_prm += e["pc10"]
        if e["stopped"]:
            ok = (e["sa"] == gold)
            agpv_corr.append(ok); top2_corr.append(ok)
            agpv_tok += e["g5"]
        else:
            p1 = e["ranked"][0] if e["ranked"] else None
            agpv_corr.append(p1 == gold)
            top2_corr.append(gold in e["ranked"][:2])
            agpv_tok += e["g10"] + e["p10"]
            agpv_prm += e["pc10"]

    f10_acc = 100.0 * sum(f10_corr) / N
    agpv_acc = 100.0 * sum(agpv_corr) / N
    top2_acc = 100.0 * sum(top2_corr) / N

    print(f"\n================ Qwen2.5-14B + {sc.upper()} (MMLU-Pro N={N}) ================", flush=True)
    print(f"  Fixed-10 (min)   : {f10_acc:6.2f}% | tok={f10_tok/1e6:6.2f}M (1.000x) | prm={f10_prm:6d}", flush=True)
    print(f"  AGPV (m=5, g=3)  : {agpv_acc:6.2f}% | tok={agpv_tok/1e6:6.2f}M ({agpv_tok/f10_tok:.3f}x) | prm={agpv_prm:6d}", flush=True)
    print(f"  Top-2 Oracle     : {top2_acc:6.2f}% (+{top2_acc-agpv_acc:.2f}pp headroom)", flush=True)

    rec = {
        "fixed10_min": {"acc": round(f10_acc, 2), "tokens": f10_tok, "prm_calls": f10_prm},
        "agpv_g3": {"acc": round(agpv_acc, 2), "tokens": agpv_tok, "token_ratio": round(agpv_tok/f10_tok, 4), "prm_calls": agpv_prm},
        "top2_oracle": round(top2_acc, 2),
        "variants": {},
    }

    for mode, mlabel in (("van", "Vanilla"), ("loc", "Step-Loc")):
        for swap_mode in ("single", "swap"):
            for tau in (0.0, 0.1, 0.25, 0.5):
                corr, tok_sum, trig, flipped, consistent = [], 0, 0, 0, 0
                for qid in all_ids:
                    e = per_q[qid]
                    gold = e["gold"]
                    if e["stopped"]:
                        corr.append(e["sa"] == gold)
                        tok_sum += e["g5"]
                        continue
                    tok_sum += e["g10"] + e["p10"]
                    p1 = e["ranked"][0] if e["ranked"] else None
                    if e["judge_keys"] is None or e["ratio"] < tau:
                        corr.append(p1 == gold)
                        continue
                    trig += 1
                    r_ab = judge_res[prompt_key_to_idx[e["judge_keys"][f"{mode}_ab"]]]
                    tok_sum += r_ab["in_tok"] + r_ab["out_tok"]
                    w_ab = e["a1"] if r_ab["winner"] == "A" else (e["a2"] if r_ab["winner"] == "B" else None)
                    if swap_mode == "single":
                        pred = w_ab if w_ab is not None else p1
                    else:
                        r_ba = judge_res[prompt_key_to_idx[e["judge_keys"][f"{mode}_ba"]]]
                        tok_sum += r_ba["in_tok"] + r_ba["out_tok"]
                        w_ba = e["a2"] if r_ba["winner"] == "A" else (e["a1"] if r_ba["winner"] == "B" else None)
                        if w_ab is not None and w_ab == w_ba:
                            consistent += 1
                            pred = w_ab
                        else:
                            pred = p1
                    if pred != p1:
                        flipped += 1
                    corr.append(pred == gold)

                acc = 100.0 * sum(corr) / N
                pv_f10, w1, l1 = mcnemar_exact_p(corr, f10_corr)
                pv_ag, w2, l2 = mcnemar_exact_p(corr, agpv_corr)
                ratio = tok_sum / f10_tok
                key = f"{mode}_{swap_mode}_tau{tau}"
                rec["variants"][key] = {
                    "acc": round(acc, 2), "tokens": tok_sum, "token_ratio": round(ratio, 4),
                    "triggered": trig, "consistent": consistent, "flipped": flipped,
                    "delta_vs_f10": round(acc - f10_acc, 2), "p_vs_f10": pv_f10, "wins_f10": w1, "losses_f10": l1,
                    "delta_vs_agpv": round(acc - agpv_acc, 2), "p_vs_agpv": pv_ag, "wins_agpv": w2, "losses_agpv": l2,
                }
                if tau in (0.0, 0.25):
                    print(f"  {mlabel:8s} {swap_mode:6s} tau={tau:<4}: {acc:6.2f}% | tok={ratio:.3f}x | trig={trig:4d} flip={flipped:3d} | vs F10: {acc-f10_acc:+.2f}pp (p={pv_f10:.3g}) | vs AGPV: {acc-agpv_acc:+.2f}pp (p={pv_ag:.3g})", flush=True)
    summary[f"qwen14b-{sc}"] = rec

(OUT_DIR / "summary_pairwise_1400.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print("===JUDGE_JSON_START===", flush=True)
print(json.dumps(summary, indent=2), flush=True)
print("===JUDGE_JSON_END===", flush=True)
