"""Publication figures (300 dpi PNG and vector PDF) drawn from the CSV files."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
NAMES = {"fixed": "Fixed", "overlap": "Fixed + 20% overlap", "sentence": "Sentence packing", "recursive": "Recursive",
         "paragraph": "Paragraph", "semantic": "Semantic", "parentchild": "Parent–child"}
DS = {"squad": "SQuAD-Long", "covidqa": "COVID-QA", "cuad": "CUAD"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
                     "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 300})


def save(fig, d, name):
    fig.savefig(d / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def workflow(d):
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    ax.set(xlim=(0, 100), ylim=(0, 58)); ax.axis("off")

    def box(x, y, w, h, title, body, edge=INK2, fill="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge, lw=1.1))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.2, fontweight="bold")
        ax.text(x + w / 2, y + h - 5.8, body, ha="center", va="top", fontsize=6.9, color=INK2, linespacing=1.35)

    def arrow(a, b, c=INK2):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1.1, color=c, shrinkA=0, shrinkB=0))
    box(0, 33, 19, 15, "Long documents", "SQuAD-Long\nCOVID-QA\nCUAD contracts")
    box(24, 42, 27, 13, "Chunking strategy $s$", "7 strategies, upper\nlimit $T$ = 256 tokens", BLUE, "#eef5fd")
    box(24, 20, 27, 13, "Length-matched placebo", "same chunk lengths,\nshuffled order, 5 seeds", ORANGE, "#fef2ec")
    box(56, 31, 19.5, 13, "Index and retrieve", "BGE-small (primary)\nBM25, RRF hybrid")
    box(80, 29, 20, 17, "Matched context", "ranked chunks filled to\nexactly $B$ tokens, then\nBERT or Qwen3 reader")
    arrow((19, 43), (24, 48)); arrow((37.5, 42), (37.5, 33), ORANGE)
    ax.text(38.7, 37.5, "permute lengths", fontsize=6.7, color=INK2, va="center")
    arrow((51, 48), (56, 41)); arrow((51, 27), (56, 34), ORANGE); arrow((75.5, 37.5), (80, 37.5))
    ax.add_patch(FancyBboxPatch((0, 0), 100, 14, boxstyle="round,pad=0,rounding_size=1.2", fc="#f7f7f7", ec="#cccccc", lw=.8))
    ax.text(50, 11.4, "What the design separates", ha="center", va="center", fontsize=8, fontweight="bold")
    for x, t, b in ((17, "Length effect", "placebo − fixed"), (50, "Placement effect", "strategy − placebo"), (83, "Loss stage", "cut / not retrieved / misread")):
        ax.text(x, 7.2, t, ha="center", va="center", fontsize=7.8); ax.text(x, 3.4, b, ha="center", va="center", fontsize=7.2, color=INK2)
    arrow((90, 29), (90, 14))
    save(fig, d, "fig1_workflow")


def core(d, S):
    order = ["fixed", "overlap", "sentence", "recursive", "paragraph", "semantic", "parentchild"][::-1]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for ax, met, t in zip(axs, ("f1", "coverage"), ("(a) Answer F1", "(b) Evidence coverage")):
        for k, (ds, c, mk) in enumerate((("squad", BLUE, "o"), ("covidqa", ORANGE, "s"), ("cuad", AQUA, "D"))):
            s = S[(S.metric == met) & (S.dataset == ds)].set_index("config")
            if s.empty:
                continue
            s = s.loc[order]
            y = np.arange(len(order)) + (1 - k) * .22
            ax.hlines(y, s.ci_low, s.ci_high, color=c, lw=1.6)
            ax.plot(s["mean"], y, mk, color=c, ms=5.5, mec="white", mew=.8, label=DS[ds])
            ax.axvline(s.loc["fixed", "mean"], color=c, lw=.7, ls=(0, (2, 3)), zorder=0)
        ax.set_yticks(range(len(order)), [NAMES[o] for o in order]); ax.set_title(t); ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_xlabel("mean, 95% CI")
    axs[1].legend(loc="upper center", bbox_to_anchor=(-.05, -.2), ncol=3)
    fig.subplots_adjust(wspace=.08)
    save(fig, d, "fig2_core_results")


def split(d, T, margin):
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    ss = ["sentence", "recursive", "paragraph", "semantic"][::-1]
    fam = [("total (strategy - fixed)", INK, "D", "Total"), ("length (placebo - fixed)", BLUE, "o", "Length effect"), ("placement (strategy - placebo)", ORANGE, "s", "Placement effect")]
    for ax, met, t in zip(axs, ("f1", "coverage"), ("(a) Answer F1, both QA sets", "(b) Evidence coverage, all three sets")):
        ax.axvspan(-margin * 100, margin * 100, color="#f1f1f1", zorder=0); ax.axvline(0, color=INK2, lw=.8)
        for k, (f, c, mk, lab) in enumerate(fam):
            for j, s in enumerate(ss):
                q = T[(T.metric == met) & (T.dataset == "all") & (T.family == f) & ((T.a == s) | (T.a == f"placebo-{s}"))].iloc[0]
                y = j + (1 - k) * .23
                ax.hlines(y, 100 * q.ci_low, 100 * q.ci_high, color=c, lw=1.6)
                ax.plot(100 * q["diff"], y, mk, color=c, ms=5.5, mec="white", mew=.8, label=lab if j == 0 else None)
        ax.set_yticks(range(4), [NAMES[s] for s in ss]); ax.tick_params(axis="y", length=0); ax.set_title(t)
        ax.set_xlabel("difference in points, 95% CI"); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.02, -.2), ncol=3)
    fig.subplots_adjust(wspace=.08)
    save(fig, d, "fig3_length_vs_placement")


def law(d, L):
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3))
    L = L.copy()
    L["kind"] = np.where(L.group == "placebo", "Placebo (random cuts)", np.where(L.config.str.startswith("fixed"), "Fixed", "Structure-aware or semantic"))
    for ax, u, t in zip(axs, ("answer span", "evidence sentence"), ("(a) Answer span cut", "(b) Evidence sentence cut")):
        q = L[L.unit == u]
        m = 100 * max(q.expected.max(), q.observed.max()) * 1.06
        ax.plot([0, m], [0, m], color=INK2, lw=.9, ls=(0, (4, 3)), zorder=1)
        ax.text(m * .60, m * .63, "observed = expected", ha="right", va="bottom", rotation=0, fontsize=7, color=INK2)
        for k, c, mk in (("Placebo (random cuts)", ORANGE, "o"), ("Fixed", BLUE, "s"), ("Structure-aware or semantic", AQUA, "D")):
            w = q[q.kind == k]
            ax.plot(100 * w.expected, 100 * w.observed, mk, color=c, ms=5, mec="white", mew=.6, label=k, ls="", alpha=.9, zorder=3)
        ax.set(xlim=(0, m), ylim=(-m * .02, m), xlabel="expected under random cuts (%)", ylabel="observed (%)"); ax.set_title(t); ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.1, -.2), ncol=3, handletextpad=.2)
    fig.subplots_adjust(wspace=.25)
    save(fig, d, "fig4_boundary_law")


def losses(d, W):
    order = ["fixed", "overlap", "sentence", "recursive", "paragraph", "semantic", "parentchild"][::-1]
    st = [("answered", BLUE, "Answered (F1 ≥ 0.5)", "white"), ("reader failure", ORANGE, "Evidence present, misread", "white"), ("not retrieved", AQUA, "Intact but not retrieved", "white"), ("severed by a cut", YELLOW, "Severed by a cut", "#0b0b0b")]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
    for ax, ds in zip(axs, ("squad", "covidqa")):
        q, left = W[W.dataset == ds].set_index("unit").reindex(order), np.zeros(len(order))
        for k, c, lab, tc in st:
            v = 100 * q[k].values if k in q else np.zeros(len(order))
            ax.barh(range(len(order)), v, left=left, color=c, height=.62, edgecolor="white", lw=1.4, label=lab)
            for y, (a, b) in enumerate(zip(left, v)):
                if b >= 7:
                    ax.text(a + b / 2, y, f"{b:.0f}", ha="center", va="center", fontsize=7.2, color=tc)
            left += v
        ax.set_yticks(range(len(order)), [NAMES[o] for o in order]); ax.tick_params(axis="y", length=0)
        ax.set(xlim=(0, 100), xlabel="share of questions (%)"); ax.set_title(DS[ds])
    axs[0].legend(loc="upper center", bbox_to_anchor=(.95, -.22), ncol=4, fontsize=7.6, columnspacing=1.1, handlelength=1.1)
    fig.subplots_adjust(wspace=.13)
    save(fig, d, "fig5_loss_stages")


def sweeps(d, A):
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.0))
    fam = (("fixed", BLUE, "o"), ("sentence", ORANGE, "s"), ("recursive", AQUA, "D"))
    for col, met, lab in ((0, "f1", "answer F1"), (1, "coverage", "evidence coverage")):
        for row, study, xl in ((0, "chunk size", "chunk limit T (tokens, log scale)"), (1, "context budget", "context budget B (tokens, log scale)")):
            ax, q = axs[row, col], A[A.study == study].copy()
            q["value"] = q.value.astype(float)
            q = q[q.dataset != "cuad"].dropna(subset=[met])
            f = fam if row == 0 else (("fixed", BLUE, "o"), ("paragraph", ORANGE, "s"), ("semantic", AQUA, "D"))
            for s, c, mk in f:
                v = q[q.strategy == s].groupby("value")[met].mean()
                ax.plot(v.index, v.values, "-", marker=mk, color=c, lw=1.8, ms=5.5, mec="white", mew=.8, label=NAMES[s])
            ax.set_xscale("log", base=2); t = sorted(q.value.unique()); ax.set_xticks(t, [f"{int(x)}" for x in t]); ax.minorticks_off()
            ax.set(xlabel=xl, ylabel=lab); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
            ax.set_title(f"({'abcd'[row * 2 + col]}) {study.capitalize()}")
            if col == 0:
                ax.legend(fontsize=7.8, loc="best")
    fig.subplots_adjust(hspace=.45, wspace=.27)
    save(fig, d, "fig6_sweeps")


def run(cfg, log=print):
    out = Path(cfg["paths"]["results"])
    d = out / "figures"
    d.mkdir(exist_ok=True)
    r = lambda n: pd.read_csv(out / f"{n}.csv")
    workflow(d)
    core(d, r("summary_results"))
    split(d, r("statistical_tests"), cfg["equivalence_margin"])
    law(d, r("boundary_law"))
    losses(d, r("loss_stages"))
    sweeps(d, r("ablation_results"))
    log("figures written to " + str(d))
