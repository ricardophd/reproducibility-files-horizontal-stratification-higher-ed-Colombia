"""
Sensitivity analyses (Laplace approximation around the mode, validated against NUTS):
  Laplace vs NUTS, prior scale, repeated records, inverse probability weighting,
  and a tipping-point analysis for selection on the outcome.
Output: 03_Results/Tables/revision/sens_*.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multinomial import *

OUT = os.path.join(ROOT, "03_Results", "Tables", "revision")
SEED = 20260616
SHOW = ["engineering", "math_natsci", "agronomy", "health"]
df = load(); levels = get_levels(df)


def ame(data, ses, beta):
    """Same-quintile mathematics differences, standardised to the unweighted data."""
    S = Standardiser(data, ses, levels, beta)
    rows = []
    for q in Q:
        keep = lambda p, q=q: p.math_q == q
        d = 100 * (S.mean("Women", keep) - S.mean("Men", keep))
        for f in SHOW:
            x = d[:, FID.index(f)]
            rows.append(dict(field=f, quintile=q, diff=np.median(x),
                             lo=np.percentile(x, 2.5), hi=np.percentile(x, 97.5)))
    return pd.DataFrame(rows)


def fit(data, ses, scale=1.0, weight=None, ndraw=2000):
    c, Y = cells_of(data, ses, weight); X, names = design(c, ses, levels)
    mode, cov = laplace(X, Y, prior_sd(names, scale))
    return mode, (laplace_draws(mode, cov, ndraw, SEED) if ndraw else mode[None, :])


out = []
for tag, ses in (("ses", True), ("noses", False)):
    nutsb = np.load(os.path.join(ROOT, "04_Model", f"multinomial_draws_{tag}.npz"))["beta"].astype(float)
    out.append(ame(df, ses, nutsb).assign(check="primary (NUTS)", model=tag))
    out.append(ame(df, ses, fit(df, ses)[1]).assign(check="Laplace approximation", model=tag))
for tag, ses in (("ses", True), ("noses", False)):
    for scale in (0.5, 2.0):
        out.append(ame(df, ses, fit(df, ses, scale)[1]).assign(check=f"prior SD x {scale}", model=tag))

    K = ["gender", "math_q", "science_q", "language_q", "sb11_period"]
    pop = pd.read_csv(data_file("selection_cell_counts"), dtype={"sb11_period": str})
    # the version 1 analytic file kept 2,024 repeated Saber Pro records
    v1 = pd.read_csv(os.path.join(ROOT, "01_Data", "analytic_model_field_data.csv"), dtype={"sb11_period": str})
    assert len(v1) == 126366
    v1 = prepare(v1)
    out.append(ame(v1, ses, fit(v1, ses, ndraw=0)[1]).assign(check="version 1 file with repeated records", model=tag))

    # inverse probability weighting (compositional sensitivity; point estimates only)
    pop["p"] = pop.n_linked / pop.N_pop
    dw = df.merge(pop[K + ["p"]], on=K, how="left")
    raw = 1.0 / dw.p
    diag = []
    for label, cap in (("trimmed at p99", np.percentile(raw, 99)), ("trimmed at p95", np.percentile(raw, 95)),
                       ("untrimmed", raw.max())):
        w = np.minimum(raw, cap)
        w = w * len(w) / w.sum()
        dw["w"] = w
        mode = fit(dw, ses, weight="w", ndraw=0)[0]
        out.append(ame(df, ses, mode[None, :]).assign(check=f"IPW, {label}", model=tag))
        if ses:
            diag.append(dict(spec=label, n=len(w), kish_ess=w.sum() ** 2 / (w ** 2).sum(), min=w.min(),
                         p25=np.percentile(w, 25), median=np.median(w), p75=np.percentile(w, 75),
                         p99=np.percentile(w, 99), max=w.max(), share_trimmed=float(np.mean(raw > cap))))
    if ses:
        pd.DataFrame(diag).to_csv(os.path.join(OUT, "sens_weight_diagnostics.csv"), index=False)
    pd.concat(out).to_csv(os.path.join(OUT, "sens_math_quintile.csv"), index=False)

# tipping point: how unequal would observation have to be to explain the adjusted odds ratio away?
for tag in ("ses", "noses"):
    tip = []
    t = pd.read_csv(os.path.join(OUT, f"same_quintile_{tag}.csv"))
    for _, r in t[(t.field == "engineering")].iterrows():
        orr = (r.women / (100 - r.women)) / (r.men / (100 - r.men))
        tip.append(dict(subject=r.subject, quintile=r.quintile, odds_ratio=orr, differential_needed=1 / orr))
    pd.DataFrame(tip).to_csv(os.path.join(OUT, f"sens_tipping_point_{tag}.csv"), index=False)
print("done")
