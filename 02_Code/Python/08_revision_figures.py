"""Figures for version 2: sample flow, absolute and relative gender differences."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, NullLocator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multinomial import ROOT, FIELDS, Q, data_file

TAB = os.path.join(ROOT, "03_Results", "Tables", "revision")
FIG = os.path.join(ROOT, "03_Results", "Figures", "revision")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "axes.unicode_minus": True})
SERIES = [("math_q", "Mathematics", "#2a78d6", "o"), ("science_q", "Natural sciences", "#eb6834", "s"),
          ("language_q", "Language", "#1baf7a", "^")]
ORDER = ["engineering", "health", "math_natsci", "agronomy", "economics", "social_sci", "education", "fine_arts"]
LABEL = {f[1]: f[2] for f in FIELDS}
LABEL.update(engineering="Engineering, architecture,\nurbanism", math_natsci="Mathematics and\nnatural sciences",
             agronomy="Agronomy and\nveterinary sciences", economics="Economics, business,\naccounting",
             social_sci="Social sciences and\nhumanities", health="Health sciences")


def save(fig, name):
    for ext in ("png", "pdf", "tiff"):
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=400, bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)


def panels(ratio, tag="ses"):
    d = pd.read_csv(os.path.join(TAB, f"same_quintile_{tag}.csv"))
    col, lo, hi = ("rr", "rr_lo", "rr_hi") if ratio else ("diff", "lo", "hi")
    fig, axes = plt.subplots(4, 2, figsize=(5.9, 7.6), sharex=True, sharey=True)
    for ax, f in zip(axes.flat, ORDER):
        if ratio:
            ax.axhspan(0.8, 1.25, color="#e6e6e3", zorder=0)
        ax.axhline(1 if ratio else 0, color="#52514e", lw=0.7, zorder=1)
        for j, (s, lab, c, m) in enumerate(SERIES):
            x = d[(d.field == f) & (d.subject == s)].set_index("quintile").loc[Q]
            pos = np.arange(5) + (j - 1) * 0.18
            ax.errorbar(pos, x[col], yerr=[x[col] - x[lo], x[hi] - x[col]], fmt=m, ms=3.6, color=c,
                        elinewidth=0.9, lw=0, label=lab, zorder=3)
        ax.set_title(LABEL[f], fontsize=8, pad=3)
        ax.set_xticks(range(5), Q)
        ax.grid(axis="y", color="#ececea", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    if ratio:
        axes.flat[0].set_yscale("log")
        axes.flat[0].yaxis.set_major_locator(FixedLocator([0.4, 0.6, 0.8, 1, 1.25, 1.75, 2.5]))
        axes.flat[0].yaxis.set_minor_locator(NullLocator())
        axes.flat[0].yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, title="Achievement quintile defined on")
    fig.supylabel("Ratio of probabilities, women / men (log scale)" if ratio
                  else "Difference in probability, women − men (percentage points)", fontsize=8)
    fig.supxlabel("Achievement quintile (Q1 lowest, Q5 highest)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, ("fig3_ratios" if ratio else "fig2_differences") + ("" if tag == "ses" else "_noses"))


def flow():
    v = dict(pd.read_csv(os.path.join(TAB, "sample_flow.csv"))[["step", "n"]].values)
    pop = pd.read_csv(data_file("selection_cell_counts"))
    g = pop.groupby("gender")[["N_pop", "n_linked"]].sum()
    c = lambda k: f"{int(v[k]):,}"
    N, n = c("Saber 11 population with valid gender and achievement"), int(v["Analytic sample"])
    fig, ax = plt.subplots(figsize=(5.9, 6.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 12); ax.axis("off")

    def box(x, y, w, h, text):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12",
                                    lw=0.9, ec="#52514e", fc="white"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, linespacing=1.4)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#52514e"))

    L, R, W = 0.1, 5.3, 4.6
    box(L, 10.6, W, 1.2, f"Saber 11, 2014-2 to 2018-2\n{c('Saber 11 records, nine administrations')} records")
    box(R, 10.6, W, 1.2, f"Saber Pro 2022\n{c('Saber Pro 2022 rows in the released files')} rows\n"
        f"{c('Saber Pro 2022 distinct records')} distinct records")
    box(L, 8.2, W, 1.7, f"Excluded: no valid gender\n{c('Excluded: no valid gender')}\n"
        f"missing achievement score: {c('Excluded: missing achievement score')}")
    box(R, 8.2, W, 1.7, f"Excluded\nno Saber 11 link: {c('Saber Pro 2022 records without any link')}\n"
        f"Saber 11 outside the nine\nadministrations: {c('Linked only to Saber 11 outside 2014-2 to 2018-2')}")
    box(L, 5.9, W, 1.6, f"Population with valid gender\nand achievement: {N}\n"
        f"men {int(g.N_pop['Men']):,}; women {int(g.N_pop['Women']):,}")
    box(R, 5.9, W, 1.6, f"Linked within the nine\nadministrations\n{c('Linked records inside the window')} records")
    box(L, 3.3, 9.8, 1.6, f"Matched on the Icfes anonymised key, one row per student: "
        f"{c('Distinct linked students (one row each)')}\n"
        f"not matched to valid gender and scores: {c('Excluded: linked record without valid Saber 11 gender or score')}\n"
        f"knowledge area unavailable (excluded next): {c('Excluded: knowledge area unavailable')}")
    pm = 100 * g.n_linked["Men"] / g.N_pop["Men"]
    pw = 100 * g.n_linked["Women"] / g.N_pop["Women"]
    box(L, 0.3, 9.8, 2.0, f"Analytic sample: {n:,} students\n"
        f"men {c('Analytic sample: men')}; women {c('Analytic sample: women')}\n"
        f"{100 * n / int(v['Saber 11 population with valid gender and achievement']):.2f}% of the population "
        f"(men {pm:.2f}%; women {pw:.2f}%)")
    for x in (2.4, 7.6):
        arrow((x, 10.55), (x, 9.98)); arrow((x, 8.15), (x, 7.58)); arrow((x, 5.85), (x, 4.98))
    arrow((5, 3.25), (5, 2.38))
    save(fig, "fig1_sample_flow")


flow()
for tag in ("ses", "noses"):
    panels(False, tag); panels(True, tag)
print("figures written to", FIG)
