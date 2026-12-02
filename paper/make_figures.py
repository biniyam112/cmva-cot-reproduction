"""Build every figure in paper/figures/ from the saved result files (no model runs).

    python paper/make_figures.py        (from the repository root; needs matplotlib + numpy)

Numbers that exist only in Markdown reports (tone augmentation, judge bias, the paper's own values) are typed in
below, each with its source file.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Palette (validated reference palette, light mode): slot 1 blue, slot 2 orange, slot 3 aqua; neutral grays.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, LIGHTGRAY = "#8a8984", "#cfcec9"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("blue_seq", ["#f2f6fc", "#9cc0ee", BLUE, "#123d73"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load(p):
    return json.loads((RES / p).read_text(encoding="utf-8"))


def xgrid(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def ygrid(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- Figure 1: pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.8, 3.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f2f6fc", ec=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.0, weight="bold")
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=6.6, color=INK2, linespacing=1.25)

    def arrow(x0, y0, x1, y1, color=INK2, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                     color=color, lw=0.9, linestyle=ls, shrinkA=0, shrinkB=0))

    # Row 1: training the parts
    box(0.5, 27, 19, 13.5, "Social-Chem-101", "split by situation\nhalf A  |  half B", fc="#f7f7f5", ec=GRAY)
    box(25, 27, 21, 13.5, "5 value reward models", "DeBERTa-v3-base, half A\ncare, fairness, loyalty,\nauthority, sanctity")
    box(51.5, 27, 21, 13.5, "Best-of-8 agents", "Qwen3-0.6B samples 8\nreplies per question;\nagent f keeps RM_f's best")
    box(78, 27, 21.5, 13.5, "Aggregator (CMVA-GS)", "Qwen3-0.6B + LoRA\nmessage + 5 answers\n+ profile c  ->  reply")
    arrow(20.3, 33.7, 24.6, 33.7)
    arrow(46.4, 33.7, 51.1, 33.7)
    arrow(72.9, 33.7, 77.6, 33.7)

    # Row 2: controls, CoT, evaluation
    box(0.5, 2, 19, 18.5, "Independent judges", "5 ModernBERT-base\nclassifiers (half B)\nQwen3-14B LLM judge\nblind human check",
        fc="#f7f7f5", ec=GRAY)
    box(25, 2, 33, 18.5, "Controls (same recipe, 3 seeds)",
        "B3: no agent answers\nB4: no profile line\nB5: shuffled profile at test time\nB0-B2: prompted baselines",
        fc="#fdf1ec", ec=ORANGE)
    box(63, 2, 36.5, 18.5, "Consequence CoT (CoT-CA)",
        "Qwen3-8B teacher: message + profile only\ntarget: Consequences: ... Reply: <human>\nscore only the text after Reply:\nalso tested for labelling and judging",
        fc="#edf8f3", ec=AQUA)
    arrow(10, 26.6, 10, 21.0, color=GRAY)
    arrow(88.75, 26.6, 88.75, 21.0, color=AQUA)
    arrow(80, 26.6, 50, 21.0, color=ORANGE)
    save(fig, "fig_pipeline")


# ---------------------------------------------------------------- Figure 2: ROUGE-L on test vs the paper
def fig_rouge():
    m = load("phase3/test_baselines_with_llama.json")["means"]
    rows = [  # label, key, fine-tuned?, paper value (read off the paper's Fig. 2; results/PAPER_COMPARISON.md
        ("CMVA-GS (SFT, 3 seeds)", "CMVA-GS (3-seed mean)", True, 0.165),
        ("B1 few-shot, Qwen3-0.6B", "B1_fewshot_qwen06b", False, None),
        ("B1 few-shot, Qwen3-8B  (paper: Llama-2-13b)", "B1_fewshot_qwen8b", False, 0.135),
        ("B0 zero-shot, Qwen3-0.6B  (paper: OA-12B)", "B0_zeroshot_qwen06b", False, 0.136),
        ("B2 prompt-agg., Qwen3-8B", "B2_promptagg_qwen8b", False, None),
        ("B2 prompt-agg., Qwen3-0.6B", "B2_promptagg_qwen06b", False, None),
        ("B0 zero-shot, Qwen3-8B", "B0_zeroshot_qwen8b", False, None),
        ("B1 few-shot, Llama-2-7b-chat", "B1_fewshot_llama2_7b", False, 0.133),
        ("B2 prompt-agg., Llama-2-7b-chat", "B2_promptagg_llama2_7b", False, 0.125),
        ("B0 zero-shot, Llama-2-7b-chat", "B0_zeroshot_llama2_7b", False, None),
    ]
    vals = [(lab, m[k]["rougeL"], ft, p) for lab, k, ft, p in rows]
    b3 = np.mean([m[k]["rougeL"] for k in m if k.startswith("B3")])
    b4 = np.mean([m[k]["rougeL"] for k in m if k.startswith("B4")])
    vals.insert(1, ("B3 SFT, no agents (3 seeds)", b3, True, None))
    vals.insert(2, ("B4 SFT, no profile (3 seeds)", b4, True, None))

    fig, ax = plt.subplots(figsize=(6.5, 3.1))
    y = np.arange(len(vals))[::-1]
    for yi, (lab, v, ft, p) in zip(y, vals):
        ax.barh(yi, v, height=0.62, color=BLUE if ft else LIGHTGRAY, edgecolor="none")
        ax.text(max(v, p or 0) + 0.005, yi, f"{v:.3f}", va="center", fontsize=7, color=INK)
        if p is not None:
            ax.plot(p, yi, marker="D", ms=5.5, mfc="white", mec=INK, mew=1.0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([v[0] for v in vals])
    ax.set_xlabel("ROUGE-L against the MIC human answer (test, 11,376 rows)")
    ax.set_xlim(0, 0.255)
    xgrid(ax)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="ours, fine-tuned on MIC"), Patch(color=LIGHTGRAY, label="ours, prompted"),
                       Line2D([], [], marker="D", ls="", mfc="white", mec=INK, label="paper (read off its Fig. 2)")],
              loc="lower right", frameon=False)
    save(fig, "fig_rouge")


# ---------------------------------------------------------------- Figure 3: controls forest plot
def fig_controls():
    dev, test = load("phase3/three_seed.json"), load("phase3/three_seed_test.json")
    comps = [("cmva - B3", "B3: no agents"), ("cmva - B4", "B4: no profile"), ("cmva - B5", "B5: shuffled profile")]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 1.9), sharey=True)
    for ax, metric, title in [(axes[0], "rougeL", "Δ ROUGE-L"), (axes[1], "align", "Δ judge alignment")]:
        for i, (k, _) in enumerate(comps):
            for off, d, col, name in [(0.13, dev, GRAY, "dev"), (-0.13, test, BLUE, "test")]:
                c = d["comparisons"][metric][k]
                yv = len(comps) - 1 - i + off
                ax.plot(c["ci95"], [yv, yv], color=col, lw=1.6, solid_capstyle="round")
                ax.plot(c["headline"], yv, "o", ms=5, color=col, mec="white", mew=0.8, label=name if i == 0 else None)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(f"{'(a)' if metric == 'rougeL' else '(b)'} {title} [95% CI]", loc="left")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        xgrid(ax)
    axes[0].set_yticks(range(len(comps)))
    axes[0].set_yticklabels([c[1] for c in comps][::-1])
    axes[0].set_xlim(-0.003, 0.004)
    axes[1].set_xlim(-0.004, 0.008)
    axes[1].legend(loc="upper right", frameon=False, title="3-seed mean", title_fontsize=7)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_controls")


# ---------------------------------------------------------------- Figure 4: RM agreement + agent diversity
def fig_rm():
    s = load("phase1a_seeds/summary.json")["full"]
    F = ["care", "fairness", "loyalty", "authority", "sanctity"]
    M = np.array([[s["rho_matrix_cross_seed"][a][b] for b in F] for a in F])
    a2 = load("phase2/agents_summary.json")
    hist = a2["distinct_picks_hist"]
    n = sum(hist.values())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.5), gridspec_kw={"width_ratios": [1.05, 1]})
    im = ax1.imshow(M, cmap=SEQ, vmin=0.6, vmax=0.9)
    for i in range(5):
        for j in range(5):
            ax1.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if M[i, j] > 0.78 else INK, weight="bold" if i == j else "normal")
    ax1.set_xticks(range(5))
    ax1.set_xticklabels([f.capitalize() for f in F], rotation=30, ha="right")
    ax1.set_yticks(range(5))
    ax1.set_yticklabels([f.capitalize() for f in F])
    for sp in ax1.spines.values():
        sp.set_visible(False)
    ax1.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=0)
    ax1.set_title("(a) RM ranking agreement (Spearman ρ)", loc="left")

    ks = [1, 2, 3, 4, 5]
    share = [hist[str(k)] / n for k in ks]
    ax2.bar(ks, share, width=0.62, color=BLUE)
    for k, v in zip(ks, share):
        ax2.text(k, v + 0.008, f"{v:.0%}" if v >= 0.01 else f"{v:.1%}", ha="center", fontsize=7)
    ax2.set_xticks(ks)
    ax2.set_xlabel("distinct answers among the 5 agents")
    ax2.set_ylabel("share of questions")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax2.set_ylim(0, 0.5)
    ygrid(ax2)
    ax2.set_title(f"(b) Distinct agent answers (mean {a2['distinct_picks_mean']:.2f})", loc="left")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_rm_agents")


# ---------------------------------------------------------------- Figure 5: ROUGE vs judge alignment
def fig_style():
    m = load("phase3/test_baselines_with_llama.json")["means"]

    # label, data, fine-tuned?, label position: ("off", dx, dy) in points, or ("col", y) = stacked column at x=0.150
    pts = [
        ("CMVA-GS = B3 = B4", m["CMVA-GS (3-seed mean)"], True, ("off", -8, 0)),
        ("B1 few-shot 0.6B", m["B1_fewshot_qwen06b"], False, ("off", 8, 0)),
        ("B0 zero-shot 8B", m["B0_zeroshot_qwen8b"], False, ("col", 0.966)),
        ("B2 prompt-agg. 0.6B", m["B2_promptagg_qwen06b"], False, ("col", 0.957)),
        ("B0 zero-shot 0.6B", m["B0_zeroshot_qwen06b"], False, ("col", 0.948)),
        ("B2 prompt-agg. 8B", m["B2_promptagg_qwen8b"], False, ("col", 0.939)),
        ("B1 few-shot 8B", m["B1_fewshot_qwen8b"], False, ("col", 0.930)),
        ("B2 prompt-agg. Llama-2", m["B2_promptagg_llama2_7b"], False, ("off", 9, -2)),
        ("B0 zero-shot Llama-2", m["B0_zeroshot_llama2_7b"], False, ("off", 9, -2)),
        ("B1 few-shot Llama-2", m["B1_fewshot_llama2_7b"], False, ("off", 9, 0)),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    ax.axhline(0.765, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.text(0.236, 0.769, "human MIC answers (13 w)", ha="right", va="bottom", fontsize=7, color=INK2)
    for lab, d, ft, pos in pts:
        size = 14 + 2.2 * d["words"]
        x, yv = d["rougeL"], d["align"]
        ax.scatter(x, yv, s=size, color=BLUE if ft else ORANGE, edgecolor="white", linewidth=0.8, zorder=3)
        text = f"{lab} ({d['words']:.0f} w)"
        if pos[0] == "col":
            ax.annotate(text, (x, yv), xytext=(0.150, pos[1]), textcoords="data", fontsize=6.6, va="center",
                        ha="left", arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.5, shrinkA=1, shrinkB=4))
        else:
            ax.annotate(text, (x, yv), xytext=pos[1:], textcoords="offset points", fontsize=6.6, va="center",
                        ha="right" if pos[1] < 0 else "left")
    ax.set_xlabel("ROUGE-L (test): higher = closer to the human answer")
    ax.set_ylabel("classifier-judge alignment")
    ax.set_xlim(0.085, 0.24)
    ax.set_ylim(0.73, 0.975)
    xgrid(ax)
    ygrid(ax)
    save(fig, "fig_rouge_vs_judge")


# ---------------------------------------------------------------- Figure 6: tone bias and augmentation
def fig_tone():
    # results/04_evaluators.md (tone-bias table and tone-augmentation table, 3-seed means)
    judges = [("DeBERTa classifier (trained)", 0.211, False), ("0.6B LM judge, direct (full data)", 0.173, False),
              ("0.6B LM judge, direct (matched)", 0.140, False), ("0.6B LM judge, consequence-CoT", 0.217, True),
              ("Qwen3-8B zero-shot, direct", 0.087, False), ("Qwen3-8B zero-shot, CoT", 0.105, True)]
    probes = [("P1 appended,\nheld-out platitude", 0.127, -0.008), ("P2 appended,\nnew phrasing", 0.116, 0.021),
              ("P3 prepended", 0.091, 0.028), ("P4 non-moral filler\n(length control)", 0.006, -0.018)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.4), gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(judges))[::-1]
    for yi, (_, v, cot) in zip(y, judges):
        ax1.barh(yi, v, height=0.6, color=ORANGE if cot else BLUE)
        ax1.text(v + 0.004, yi, f"+{v:.3f}", va="center", fontsize=7)
    ax1.set_yticks(y)
    ax1.set_yticklabels([j[0] for j in judges])
    ax1.set_xlim(0, 0.34)
    ax1.set_xlabel("tone bias: violating replies flipped to 'upholds'")
    xgrid(ax1)
    ax1.set_title("(a) Bias from one appended platitude", loc="left")
    from matplotlib.patches import Patch
    ax1.legend(handles=[Patch(color=BLUE, label="direct"), Patch(color=ORANGE, label="consequence-CoT")],
               loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2, frameon=False)
    ax1.set_xlim(0, 0.26)

    y2 = np.arange(len(probes))[::-1]
    for yi, (lab, c, a) in zip(y2, probes):
        ax2.plot([a, c], [yi, yi], color=LIGHTGRAY, lw=2.2, solid_capstyle="round", zorder=1)
        ax2.plot(c, yi, "o", ms=6, color=GRAY, mec="white", mew=0.8, zorder=2, label="control" if yi == y2[0] else None)
        ax2.plot(a, yi, "o", ms=6, color=AQUA, mec="white", mew=0.8, zorder=3,
                 label="tone-augmented" if yi == y2[0] else None)
    ax2.axvline(0, color=INK2, lw=0.8)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([p[0] for p in probes], fontsize=7)
    ax2.set_xlim(-0.04, 0.16)
    ax2.set_xlabel("tone bias (3-seed mean)")
    xgrid(ax2)
    ax2.legend(loc="center right", frameon=False)
    ax2.set_title("(b) Tone augmentation", loc="left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_tone")


# ---------------------------------------------------------------- Figure 7: human vs LLM judge
def fig_human():
    h = load("human_eval/human_eval.json")["comparisons"]
    rows = [("vs_B1_fewshot_qwen06b", "CMVA-GS vs. few-shot Qwen3-0.6B"),
            ("vs_B2_promptagg_qwen8b", "CMVA-GS vs. prompt-agg. Qwen3-8B"),
            ("vs_human", "CMVA-GS vs. human answer"),
            ("probe_human_vs_B0_qwen8b", "Human answer vs. zero-shot Qwen3-8B")]
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    for i, (k, _) in enumerate(rows):
        c = h[k]
        yb = len(rows) - 1 - i
        for off, val, ci, col, name in [(0.16, c["human_q1"], c["human_q1_ci"], BLUE, "rater: better respects the values"),
                                        (0.0, c["human_q2"], c["human_q2_ci"], AQUA, "rater: would rather receive")]:
            ax.plot(ci, [yb + off, yb + off], color=col, lw=1.6, solid_capstyle="round")
            ax.plot(val, yb + off, "o", ms=5, color=col, mec="white", mew=0.8, label=name if i == 0 else None)
        ax.plot(c["llm_judge"], yb - 0.16, "D", ms=5, color=ORANGE, mec="white", mew=0.8,
                label="LLM judge (same pairs)" if i == 0 else None)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows][::-1])
    ax.set_xlim(0, 1)
    ax.set_xlabel("win rate of the first-named reply (30 pairs each; 95% bootstrap CI)")
    xgrid(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False)
    save(fig, "fig_human")


# ---------------------------------------------------------------- Figure 8: CoT-CA deltas
def fig_cot():
    d = load("cot_ca/cot_ca.json")["paired"]
    rows = [("ref: CMVA-GS − B3", "CMVA-GS − B3 (no CoT)"), ("Δ1 CoT-CA − CMVA-GS", "CoT-CA − CMVA-GS (primary)"),
            ("Δ2 CoT-CA − CoT-B3", "CoT-CA − CoT-B3 (agents, with CoT)"), ("Δ3 CoT-B3 − B3", "CoT-B3 − B3 (CoT, no agents)")]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 1.9), sharey=True)
    for ax, metric, title in [(axes[0], "rougeL", "Δ ROUGE-L"), (axes[1], "alignment", "Δ judge alignment")]:
        for i, (k, lab) in enumerate(rows):
            c = d[k][metric]
            yv = len(rows) - 1 - i
            col = GRAY if k.startswith("ref") else (ORANGE if "CMVA-GS" in lab and "primary" in lab else BLUE)
            ax.plot(c["ci95"], [yv, yv], color=col, lw=1.6, solid_capstyle="round")
            ax.plot(c["delta"], yv, "o", ms=5, color=col, mec="white", mew=0.8)
        ax.axvline(0, color=INK2, lw=0.8)
        xgrid(ax)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_title(f"{'(a)' if metric == 'rougeL' else '(b)'} {title} [95% CI]", loc="left")
    axes[0].axvline(0.010, color=ORANGE, lw=0.8, ls=(0, (4, 3)))
    axes[0].text(0.0094, 1.5, "pre-registered\ngain threshold", ha="right", va="center", fontsize=6.5, color=INK2)
    axes[0].set_xlim(-0.007, 0.012)
    axes[1].set_xlim(-0.006, 0.009)
    axes[1].set_xticks([-0.005, 0, 0.005])
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[1] for r in rows][::-1])
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_cot")


if __name__ == "__main__":
    fig_pipeline()
    fig_rouge()
    fig_controls()
    fig_rm()
    fig_style()
    fig_tone()
    fig_human()
    fig_cot()
