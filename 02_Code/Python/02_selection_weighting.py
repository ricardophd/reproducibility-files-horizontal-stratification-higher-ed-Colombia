"""
Population benchmarking and inverse probability weighting.

Uses cell-level counts from the full secondary examination cohort to
(a) describe the composition of the analytic population relative to that
cohort, and (b) re-estimate the field models weighted to the full cohort.

Input : 01_Data/analytic_model_field_data.csv
        01_Data/selection_cell_counts.csv
Output: 03_Results/Tables/selection/*.csv

Run from the Supplementary_Materials root:
    python 02_Code/Python/02_selection_weighting.py
"""
import os, sys, unicodedata
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bayes_model import (QUINTILES, SUBJECTS, build_design, prior_sd_vector,
                         fit_laplace, draw_posterior, aggregate_cells,
                         make_newdata, predict_draws, summarise_contrasts)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA = os.path.join(ROOT, "01_Data", "analytic_model_field_data.csv")
CELLS = os.path.join(ROOT, "01_Data", "selection_cell_counts.csv")
OUT = os.path.join(ROOT, "03_Results", "Tables", "selection")
os.makedirs(OUT, exist_ok=True)

SEED = int(os.environ.get("STEM_SEED", "20260616"))
DRAWS = int(os.environ.get("STEM_DRAWS", "8000"))
TRIM = float(os.environ.get("STEM_WEIGHT_TRIM", "99"))

CELL_KEY = ["gender", "math_q", "science_q", "language_q", "sb11_period"]

FIELDS = [
    ("INGENIERIA, ARQUITECTURA, URBANISMO Y AFINES", "engineering",
     "Engineering, architecture and urbanism"),
    ("CIENCIAS DE LA SALUD", "health", "Health sciences"),
    ("MATEMATICAS Y CIENCIAS NATURALES", "math_natsci",
     "Mathematics and natural sciences"),
    ("AGRONOMIA, VETERINARIA Y AFINES", "agronomy",
     "Agronomy and veterinary sciences"),
]


def norm(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).upper().strip()


def main():
    df = pd.read_csv(DATA, dtype={"sb11_period": str})
    df["area_key"] = df["area_conocimiento"].map(norm)
    cells = pd.read_csv(CELLS, dtype={"sb11_period": str})
    cells["p_sel"] = cells.n_linked / cells.N_pop

    # --- composition of the analytic population, by subject ---
    marg = []
    for sub in ["math_q", "science_q", "language_q"]:
        g = cells.groupby(["gender", sub], as_index=False).agg(
            N_pop=("N_pop", "sum"), n_linked=("n_linked", "sum"))
        g = g.rename(columns={sub: "quintile"})
        g["subject"] = sub.replace("_q", "")
        g["selection_rate_pct"] = 100 * g.n_linked / g.N_pop
        marg.append(g)
    marg = pd.concat(marg, ignore_index=True)
    marg.to_csv(os.path.join(OUT, "01_selection_rate_by_gender_quintile.csv"), index=False)

    mm = marg[marg.subject == "math"].pivot(index="quintile", columns="gender",
                                            values="selection_rate_pct")
    print("Probability of entering the analytic population, mathematics quintile (%):")
    print(mm.round(2).to_string())
    print("ratio women/men:", (mm.Women / mm.Men).round(2).to_dict())

    # --- inverse probability weights ---
    df = df.merge(cells[CELL_KEY + ["p_sel"]], on=CELL_KEY, how="left")
    missing = df.p_sel.isna().sum()
    df = df[df.p_sel.notna() & (df.p_sel > 0)].copy()
    df["w"] = 1.0 / df.p_sel
    cap = np.percentile(df.w, TRIM)
    df["w"] = np.minimum(df.w, cap)
    df["w"] = df.w * len(df) / df.w.sum()
    print(f"\nweights: {missing} records without a population cell; "
          f"trim at p{TRIM:.0f} = {cap:.1f}; mean {df.w.mean():.3f}; max {df.w.max():.2f}")

    levels = {"nse_model": sorted(df.nse_model.dropna().unique().tolist()),
              "sb11_period": sorted(df.sb11_period.dropna().unique().tolist())}

    rows = []
    for key, fid, flab in FIELDS:
        d = df.copy()
        d["outcome"] = (d.area_key == key).astype(int)
        for tag, wcol in (("unweighted", None), ("IPW", "w")):
            cl = aggregate_cells(d, "outcome", weight=wcol)
            X, names = build_design(cl, levels)
            beta, vcov, iters = fit_laplace(X, cl.hits.values.astype(float),
                                            cl.n.values.astype(float),
                                            prior_sd_vector(names))
            rng = np.random.default_rng(SEED)
            draws = draw_posterior(beta, vcov, DRAWS, rng)
            for sid, scol, slab in SUBJECTS:
                nd = make_newdata(d, scol)
                P = predict_draws(nd, levels, names, draws)
                same, _ = summarise_contrasts(P, fid, flab, sid, slab)
                for r in same:
                    r["spec"] = tag
                    rows.append(r)
            print(f"  {flab[:40]:42s} {tag:11s} steps={iters}")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "02_ipw_vs_unweighted_contrasts.csv"), index=False)

    print("\nMean same-quintile difference, unweighted versus reweighted (pp):")
    p = out.pivot_table(index=["field_label", "subject_label"], columns="spec", values="diff_pp")
    p["shift"] = p["IPW"] - p["unweighted"]
    print(p.round(2).to_string())
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
