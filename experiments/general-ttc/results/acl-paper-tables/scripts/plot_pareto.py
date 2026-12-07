"""Generate publication-quality Accuracy vs Total-Token Pareto figures (Experiment F)
from unified_pareto_curves.json and unified_replay_results.json.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ART = Path(r"C:\Users\zhaqi\.gemini\antigravity\brain\23eea200-35a4-462d-bf72-b6f3624ac3c0")
SCRATCH = ART / "scratch"
FIG_DIR = SCRATCH / "figures"
FIG_DIR.mkdir(exist_ok=True)

curves = json.loads((SCRATCH / "unified_pareto_curves.json").read_text(encoding="utf-8"))
res = json.loads((SCRATCH / "unified_replay_results.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

BENCH_LABELS = {"mmlu": "MMLU-Pro (N=12,032)", "agieval": "AGIEval (N=1,865)", "bbh": "BBH (N=6,511)"}
GEN_LABELS = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B", "qwen14b": "Qwen2.5-14B"}
PRM_LABELS = {"dprm": "dPRM (Qwen2.5-Math-PRM-7B)", "versa": "VersaPRM (8B)"}


def plot_panel(ax, key, title):
    c = curves[key]
    r = res[key]["policies"]
    f10_tok = r["fixed10-min"]["tok"]

    def xy(pts):
        xs = [p["tok"] / f10_tok * 100.0 for p in pts]
        ys = [p["acc"] for p in pts]
        return xs, ys

    # Fixed-K Vote
    xv, yv = xy(c["fixedK-vote"])
    ax.plot(xv, yv, linestyle="--", color="#7f8c8d", linewidth=1.3, marker=".", markersize=4, label="Fixed-K (Vote)")

    # Fixed-K Min
    xm, ym = xy(c["fixedK-min"])
    ax.plot(xm, ym, linestyle="-", color="#2980b9", linewidth=1.6, marker="o", markersize=3.8, label="Fixed-K (Min)")

    # Fixed-K g3
    xg, yg = xy(c["fixedK-g3"])
    ax.plot(xg, yg, linestyle="-.", color="#16a085", linewidth=1.6, marker="s", markersize=3.5, label="Fixed-K (γ=3)")

    # Stop-m + g3 (AGPV family)
    xs, ys = xy(c["stopM-g3"])
    ax.plot(xs, ys, linestyle="-", color="#c0392b", linewidth=2.0, marker="D", markersize=4.5, label="AGPV (Stop-m + γ=3)")

    # Highlight m=5 point with star
    m5_pts = [p for p in c["stopM-g3"] if p.get("m") == 5]
    if m5_pts:
        p5 = m5_pts[0]
        ax.scatter([p5["tok"] / f10_tok * 100.0], [p5["acc"]],
                   marker="*", s=160, color="#c0392b", edgecolor="white", linewidth=0.7, zorder=6,
                   label="AGPV (m=5, γ=3)")

    # ESC-w3 and ASC-0.95 points
    esc = r["esc-w3"]
    asc = r["asc-0.95"]
    ax.scatter([esc["tok_vs_f10"]], [esc["acc"]], marker="^", s=45, color="#8e44ad", zorder=5, label="ESC (w=3)")
    ax.scatter([asc["tok_vs_f10"]], [asc["acc"]], marker="v", s=45, color="#d35400", zorder=5, label="ASC (0.95)")

    ax.set_title(title, fontweight="bold")
    ax.set_xlim(15, 104)
    # Tight y-limits focusing on the upper half of the curve (k>=2)
    all_y = ym[1:] + yg[1:] + ys + [esc["acc"], asc["acc"]]
    ylo, yhi = min(all_y), max(all_y)
    pad = max(0.8, (yhi - ylo) * 0.14)
    ax.set_ylim(ylo - pad, yhi + pad)


for prm in ("dprm", "versa"):
    fig, axes = plt.subplots(3, 3, figsize=(12.2, 9.6), sharex=True)
    for i, bench in enumerate(("mmlu", "agieval", "bbh")):
        for j, gen in enumerate(("qwen", "llama", "qwen14b")):
            key = f"{bench}:{gen}-{prm}"
            title = f"{GEN_LABELS[gen]}" if i == 0 else ""
            if i > 0:
                title = f"{BENCH_LABELS[bench].split()[0]} · {GEN_LABELS[gen]}"
            else:
                title = f"MMLU-Pro · {GEN_LABELS[gen]}"
            plot_panel(axes[i, j], key, title)
            if j == 0:
                axes[i, j].set_ylabel(f"{BENCH_LABELS[bench]}\nAccuracy (%)")
            if i == 2:
                axes[i, j].set_xlabel("Total Tokens (% of Fixed-10)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True,
               facecolor="white", edgecolor="#dddddd", bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Accuracy–Compute Pareto Frontier ({PRM_LABELS[prm]})", y=1.03, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    for out in (FIG_DIR / f"pareto_{prm}_3x3.png", ART / f"pareto_{prm}_3x3.png"):
        fig.savefig(out, dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"pareto_{prm}_3x3.pdf", bbox_inches="tight")
    plt.close(fig)

# ---- Compact 1x3 Macro-Averaged Pareto Figure (Main Paper Figure) ----
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
for j, bench in enumerate(("mmlu", "agieval", "bbh")):
    ax = axes[j]
    bkeys = [f"{bench}:{gen}-{prm}" for gen in ("qwen", "llama", "qwen14b") for prm in ("dprm", "versa")]

    def macro_curve(cname):
        n_pts = len(curves[bkeys[0]][cname])
        xs, ys = [], []
        for idx in range(n_pts):
            xs.append(np.mean([curves[k][cname][idx]["tok"] / res[k]["policies"]["fixed10-min"]["tok"] * 100.0 for k in bkeys]))
            ys.append(np.mean([curves[k][cname][idx]["acc"] for k in bkeys]))
        return xs, ys

    xv, yv = macro_curve("fixedK-vote")
    xm, ym = macro_curve("fixedK-min")
    xg, yg = macro_curve("fixedK-g3")
    xs, ys = macro_curve("stopM-g3")

    ax.plot(xv, yv, "--", color="#7f8c8d", lw=1.4, marker=".", ms=4, label="Fixed-K (Vote)")
    ax.plot(xm, ym, "-", color="#2980b9", lw=1.8, marker="o", ms=4, label="Fixed-K (Min)")
    ax.plot(xg, yg, "-.", color="#16a085", lw=1.8, marker="s", ms=3.8, label="Fixed-K (γ=3)")
    ax.plot(xs, ys, "-", color="#c0392b", lw=2.2, marker="D", ms=4.8, label="AGPV (Stop-m + γ=3)")

    # Highlight m=5
    m5_idx = [idx for idx, p in enumerate(curves[bkeys[0]]["stopM-g3"]) if p.get("m") == 5][0]
    ax.scatter([xs[m5_idx]], [ys[m5_idx]], marker="*", s=180, color="#c0392b", edgecolor="white", lw=0.8, zorder=6,
               label="AGPV (m=5, γ=3)")

    esc_x = np.mean([res[k]["policies"]["esc-w3"]["tok_vs_f10"] for k in bkeys])
    esc_y = np.mean([res[k]["policies"]["esc-w3"]["acc"] for k in bkeys])
    asc_x = np.mean([res[k]["policies"]["asc-0.95"]["tok_vs_f10"] for k in bkeys])
    asc_y = np.mean([res[k]["policies"]["asc-0.95"]["acc"] for k in bkeys])
    ax.scatter([esc_x], [esc_y], marker="^", s=50, color="#8e44ad", zorder=5, label="ESC (w=3)")
    ax.scatter([asc_x], [asc_y], marker="v", s=50, color="#d35400", zorder=5, label="ASC (0.95)")

    ax.set_title(BENCH_LABELS[bench], fontweight="bold")
    ax.set_xlabel("Total Tokens (% of Fixed-10)")
    if j == 0:
        ax.set_ylabel("Macro-Avg Accuracy (%)")
    ax.set_xlim(18, 104)
    all_y = ym[1:] + yg[1:] + ys + [esc_y, asc_y]
    ylo, yhi = min(all_y), max(all_y)
    pad = max(0.6, (yhi - ylo) * 0.16)
    ax.set_ylim(ylo - pad, yhi + pad)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True,
           facecolor="white", edgecolor="#dddddd", bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=[0, 0, 1, 0.87])
for out in (FIG_DIR / "pareto_macro_1x3.png", ART / "pareto_macro_1x3.png"):
    fig.savefig(out, dpi=240, bbox_inches="tight")
fig.savefig(FIG_DIR / "pareto_macro_1x3.pdf", bbox_inches="tight")
plt.close(fig)
print("[DONE] Saved pareto_dprm_3x3, pareto_versa_3x3, pareto_macro_1x3 (.png & .pdf)")
