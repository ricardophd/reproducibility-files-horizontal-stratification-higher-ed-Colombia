"""
Publication figures for the disaggregated and selection analyses.

Input : 03_Results/Tables/disaggregated/*.csv, 03_Results/Tables/selection/*.csv
Output: 03_Results/Figures/disaggregated/*, 03_Results/Figures/selection/*

Run from the Supplementary_Materials root:
    python 02_Code/Python/04_make_figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.family"] = "serif"
rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
rcParams["font.size"] = 9

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TAB = os.path.join(ROOT, "03_Results", "Tables")
FIG = os.path.join(ROOT, "03_Results", "Figures")
os.makedirs(os.path.join(FIG, "disaggregated"), exist_ok=True)
os.makedirs(os.path.join(FIG, "selection"), exist_ok=True)

Q = ["Q1", "Q2", "Q3", "Q4", "Q5"]
ORDER = ["Engineering, architecture and urbanism", "Mathematics and natural sciences",
         "Agronomy and veterinary sciences", "Health sciences",
         "Economics, business and accounting", "Social sciences and humanities",
         "Education", "Fine arts"]
SUBS = ["Mathematics", "Natural sciences", "Language"]


def save(fig, folder, name, **kw):
    fig.savefig(os.path.join(FIG, folder, name + ".png"), dpi=320, bbox_inches="tight", **kw)
    fig.savefig(os.path.join(FIG, folder, name + ".pdf"), bbox_inches="tight", **kw)
    plt.close(fig)


def fig_gap_by_field():
    c = pd.read_csv(os.path.join(TAB, "disaggregated", "04_field_gender_contrasts_same_quintile.csv"))
    fig, axes = plt.subplots(len(ORDER), 3, figsize=(7.5, 13), sharex=True)
    for i, f in enumerate(ORDER):
        for j, s in enumerate(SUBS):
            ax = axes[i, j]
            d = c[(c.field_label == f) & (c.subject_label == s)].set_index("quintile").reindex(Q)
            ax.axhline(0, color="0.45", lw=0.7)
            ax.errorbar(range(5), d.diff_pp, yerr=[d.diff_pp - d.lo_pp, d.hi_pp - d.diff_pp],
                        fmt="o", ms=3.4, color="black", ecolor="0.3", elinewidth=0.8, capsize=1.8)
            ax.set_xticks(range(5)); ax.set_xticklabels(Q, fontsize=7.5)
            ax.set_ylim(-26, 14); ax.tick_params(labelsize=7.5)
            ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            if i == 0: ax.set_title(s, fontsize=9, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f.replace(", ", ",\n").replace(" and ", " and\n"),
                              fontsize=7.2, rotation=0, ha="right", va="center", labelpad=6)
    fig.supxlabel("High school performance quintile", fontsize=9, fontweight="bold", y=0.012)
    fig.supylabel("Difference in predicted enrolment probability (women minus men, pp)",
                  fontsize=9, fontweight="bold", x=0.005)
    fig.tight_layout(rect=[0.035, 0.02, 1, 1])
    save(fig, "disaggregated", "fig01_gender_gap_by_field")


def fig_predicted_stem():
    p = pd.read_csv(os.path.join(TAB, "disaggregated", "03_field_predicted_probabilities.csv"))
    stem4 = ORDER[:4]
    fig, axes = plt.subplots(4, 3, figsize=(7.5, 8), sharex=True)
    for i, f in enumerate(stem4):
        for j, s in enumerate(SUBS):
            ax = axes[i, j]
            for g, mk, co in (("Men", "s", "0.15"), ("Women", "o", "0.55")):
                d = p[(p.field_label == f) & (p.subject_label == s) & (p.gender == g)] \
                    .set_index("quintile").reindex(Q)
                ax.plot(range(5), d["median"], marker=mk, ms=3.4, lw=1.0, color=co, label=g)
                ax.fill_between(range(5), d.lo, d.hi, color=co, alpha=0.16, lw=0)
            ax.set_xticks(range(5)); ax.set_xticklabels(Q, fontsize=7.5)
            ax.tick_params(labelsize=7.5); ax.grid(axis="y", color="0.9", lw=0.5)
            ax.set_axisbelow(True)
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            if i == 0: ax.set_title(s, fontsize=9, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f.replace(", ", ",\n").replace(" and ", " and\n"),
                              fontsize=7.2, rotation=0, ha="right", va="center", labelpad=6)
            if i == 0 and j == 2: ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.supxlabel("High school performance quintile", fontsize=9, fontweight="bold", y=0.015)
    fig.supylabel("Predicted enrolment probability (%)", fontsize=9, fontweight="bold", x=0.005)
    fig.tight_layout(rect=[0.035, 0.025, 1, 1])
    save(fig, "disaggregated", "fig02_predicted_probability_stem_fields")


def fig_selection():
    m = pd.read_csv(os.path.join(TAB, "selection", "01_selection_rate_by_gender_quintile.csv"))
    o = pd.read_csv(os.path.join(TAB, "selection", "02_ipw_vs_unweighted_contrasts.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))

    ax = axes[0]
    mm = m[m.subject == "math"]
    for g, mk, co in (("Men", "s", "0.15"), ("Women", "o", "0.55")):
        d = mm[mm.gender == g].set_index("quintile").reindex(Q)
        ax.plot(range(5), d.selection_rate_pct, marker=mk, ms=4, lw=1.1, color=co, label=g)
    ax.set_xticks(range(5)); ax.set_xticklabels(Q)
    ax.set_xlabel("Mathematics quintile", fontweight="bold")
    ax.set_ylabel("Percentage reaching degree completion", fontweight="bold", fontsize=8)
    ax.set_title("Composition of the analytic population", fontsize=9, fontweight="bold")
    ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

    ax = axes[1]
    e = o[(o.field_id == "engineering") & (o.subject == "math")]
    for spec, mk, co in (("unweighted", "s", "0.15"), ("IPW", "o", "0.55")):
        d = e[e.spec == spec].set_index("quintile").reindex(Q)
        ax.errorbar(np.arange(5) + (0.06 if spec == "IPW" else -0.06), d.diff_pp,
                    yerr=[d.diff_pp - d.lo_pp, d.hi_pp - d.diff_pp], fmt=mk, ms=4,
                    color=co, ecolor=co, elinewidth=0.8, capsize=2,
                    label="Primary" if spec == "unweighted" else "Reweighted")
    ax.axhline(0, color="0.45", lw=0.7)
    ax.set_xticks(range(5)); ax.set_xticklabels(Q)
    ax.set_xlabel("Mathematics quintile", fontweight="bold")
    ax.set_ylabel("Gender difference (pp)", fontweight="bold", fontsize=8)
    ax.set_title("Engineering, primary and\nreweighted estimates", fontsize=9, fontweight="bold")
    ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

    fig.tight_layout()
    save(fig, "selection", "fig03_population_and_reweighting")


if __name__ == "__main__":
    fig_gap_by_field(); print("fig01 written")
    fig_predicted_stem(); print("fig02 written")
    fig_selection(); print("fig03 written")
