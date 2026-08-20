"""
Field-specific Bayesian logistic models.

Fits one model per knowledge area (that area versus all other areas) and
writes predicted probabilities, same-quintile gender contrasts, and
one-quintile offset contrasts.

Input : 01_Data/analytic_model_field_data.csv
Output: 03_Results/Tables/disaggregated/*.csv

Run from the Supplementary_Materials root:
    python 02_Code/Python/01_fit_disaggregated.py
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
OUT = os.path.join(ROOT, "03_Results", "Tables", "disaggregated")
os.makedirs(OUT, exist_ok=True)

SEED = int(os.environ.get("STEM_SEED", "20260616"))
DRAWS = int(os.environ.get("STEM_DRAWS", "8000"))
ROPE = float(os.environ.get("STEM_ROPE", "0.01"))


def norm(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).upper().strip()


FIELDS = [
    ("INGENIERIA, ARQUITECTURA, URBANISMO Y AFINES", "engineering",
     "Engineering, architecture and urbanism", True),
    ("CIENCIAS DE LA SALUD", "health", "Health sciences", True),
    ("MATEMATICAS Y CIENCIAS NATURALES", "math_natsci",
     "Mathematics and natural sciences", True),
    ("AGRONOMIA, VETERINARIA Y AFINES", "agronomy",
     "Agronomy and veterinary sciences", True),
    ("ECONOMIA, ADMINISTRACION, CONTADURIA Y AFINES", "economics",
     "Economics, business and accounting", False),
    ("CIENCIAS SOCIALES Y HUMANAS", "social_sci",
     "Social sciences and humanities", False),
    ("CIENCIAS DE LA EDUCACION", "education", "Education", False),
    ("BELLAS ARTES", "fine_arts", "Fine arts", False),
]


def main():
    df = pd.read_csv(DATA, dtype={"sb11_period": str})
    df["area_key"] = df["area_conocimiento"].map(norm)
    print(f"analytic sample: {len(df):,} students")

    levels = {"nse_model": sorted(df.nse_model.dropna().unique().tolist()),
              "sb11_period": sorted(df.sb11_period.dropna().unique().tolist())}

    # descriptive shares
    ct = pd.crosstab(df.area_conocimiento, df.gender)
    sh = pd.crosstab(df.area_conocimiento, df.gender, normalize="columns") * 100
    desc = ct.join(sh, rsuffix="_pct")
    desc["gap_pp"] = desc["Women_pct"] - desc["Men_pct"]
    desc.sort_values("gap_pp").to_csv(os.path.join(OUT, "01_field_shares_by_gender.csv"))

    preds, contrasts, offsets, status = [], [], [], []
    for key, fid, flab, is_stem in FIELDS:
        d = df.copy()
        d["outcome"] = (d.area_key == key).astype(int)
        n_field = int(d.outcome.sum())
        if n_field == 0:
            print(f"  skipping {flab}: no observations")
            continue

        cells = aggregate_cells(d, "outcome")
        X, names = build_design(cells, levels)
        beta, vcov, iters = fit_laplace(X, cells.hits.values.astype(float),
                                        cells.n.values.astype(float),
                                        prior_sd_vector(names))
        rng = np.random.default_rng(SEED)
        draws = draw_posterior(beta, vcov, DRAWS, rng)

        for sid, scol, slab in SUBJECTS:
            nd = make_newdata(d, scol)
            P = predict_draws(nd, levels, names, draws)
            for i in range(len(nd)):
                preds.append(dict(field_id=fid, field_label=flab, is_stem=is_stem,
                                  subject=sid, subject_label=slab,
                                  gender=nd.gender[i], quintile=nd.quintile[i],
                                  median=100 * np.median(P[i]),
                                  lo=100 * np.percentile(P[i], 2.5),
                                  hi=100 * np.percentile(P[i], 97.5)))
            s, o = summarise_contrasts(P, fid, flab, sid, slab, rope=ROPE)
            for r in s: r["is_stem"] = is_stem
            for r in o: r["is_stem"] = is_stem
            contrasts += s
            offsets += o

        status.append(dict(field_id=fid, field_label=flab, is_stem=is_stem,
                           n_in_field=n_field, base_rate_pct=100 * d.outcome.mean(),
                           newton_steps=iters, n_parameters=len(names)))
        print(f"  {flab:42s} n={n_field:>6,}  base={100*d.outcome.mean():5.2f}%  steps={iters}")

    pd.DataFrame(preds).to_csv(os.path.join(OUT, "03_field_predicted_probabilities.csv"), index=False)
    pd.DataFrame(contrasts).to_csv(os.path.join(OUT, "04_field_gender_contrasts_same_quintile.csv"), index=False)
    pd.DataFrame(offsets).to_csv(os.path.join(OUT, "05_field_offset_contrasts.csv"), index=False)
    pd.DataFrame(status).to_csv(os.path.join(OUT, "06_field_fit_status.csv"), index=False)
    pd.DataFrame([{"item": "seed", "value": SEED},
                  {"item": "posterior_draws", "value": DRAWS},
                  {"item": "rope_probability_points", "value": ROPE},
                  {"item": "analytic_n", "value": len(df)},
                  {"item": "fields_fitted", "value": len(status)}]
                 ).to_csv(os.path.join(OUT, "08_run_info.csv"), index=False)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
