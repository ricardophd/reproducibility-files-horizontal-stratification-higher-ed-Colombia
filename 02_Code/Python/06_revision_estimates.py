"""
Average marginal effects, equivalence, offsets, decomposition, calibration.
Input : 01_Data/, 04_Model/multinomial_draws_*.npz
Output: 03_Results/Tables/revision/*.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multinomial import *

OUT = os.path.join(ROOT, "03_Results", "Tables", "revision")
STEM_IX = [i for i, f in enumerate(FIELDS) if f[3]]
OUTCOMES = [(f[1], [i]) for i, f in enumerate(FIELDS)] + [
    ("stem_pooled", STEM_IX), ("stem_excl_health", [i for i in STEM_IX if FIELDS[i][1] != "health"])]
MARGINS = {"rr_090_111": (0.90, 1 / 0.90), "rr_080_125": (0.80, 1.25), "rr_067_150": (1 / 1.5, 1.5)}


def pct(a):
    return np.median(a), np.percentile(a, 2.5), np.percentile(a, 97.5)


def contrast(pm, pw):
    rows = []
    for name, ix in OUTCOMES:
        m, w = pm[:, ix].sum(1), pw[:, ix].sum(1)
        d, rr = 100 * (w - m), w / m
        r = dict(field=name, men=100 * np.median(m), women=100 * np.median(w))
        r["diff"], r["lo"], r["hi"] = pct(d)
        r["rr"], r["rr_lo"], r["rr_hi"] = pct(rr)
        r["pr_w_gt_m"] = np.mean(d > 0)
        r["pr_abs_1pp"] = np.mean(np.abs(d) < 1)
        for k, (a, b) in MARGINS.items():
            r["pr_" + k] = np.mean((rr > a) & (rr < b))
        rows.append(r)
    return rows


df = load(); levels = get_levels(df)
for tag, ses in (("ses", True), ("noses", False)):
    beta = np.load(os.path.join(ROOT, "04_Model", f"multinomial_draws_{tag}.npz"))["beta"].astype(float)
    S = Standardiser(df, ses, levels, beta)
    same, off, over, prof = [], [], [], []

    for r in contrast(S.mean("Men"), S.mean("Women")):
        over.append(r)
    for s in SUBJ:
        for i, q in enumerate(Q):
            keep = lambda p, s=s, q=q: p[s] == q
            n = df[df[s] == q].gender.value_counts()
            for r in contrast(S.mean("Men", keep), S.mean("Women", keep)):
                same.append(dict(subject=s, quintile=q, n_men=n["Men"], n_women=n["Women"], **r))
            if i < 4:
                hi = Q[i + 1]
                keep2 = lambda p, s=s, q=q, hi=hi: p[s].isin([q, hi])
                for r in contrast(S.mean("Men", keep2, {s: q}), S.mean("Women", keep2, {s: hi})):
                    off.append(dict(subject=s, comparison=f"Women {hi} vs Men {q}", **r))
    rank = {q: i for i, q in enumerate(Q)}
    for label, f in (("mathematics above language", lambda d: d > 0),
                     ("mathematics equal to language", lambda d: d == 0),
                     ("mathematics below language", lambda d: d < 0)):
        keep = lambda p, f=f: f(p.math_q.map(rank) - p.language_q.map(rank))
        sub = df[f(df.math_q.map(rank) - df.language_q.map(rank))].gender.value_counts()
        for r in contrast(S.mean("Men", keep), S.mean("Women", keep)):
            prof.append(dict(profile=label, n_men=sub["Men"], n_women=sub["Women"], **r))

    for nm, tab in (("overall", over), ("same_quintile", same), ("offsets", off), ("math_vs_language", prof)):
        pd.DataFrame(tab).to_csv(os.path.join(OUT, f"{nm}_{tag}.csv"), index=False)

    if ses:
        bys = []
        for lv in levels["nse_model"]:
            n = df[df.nse_model == lv].gender.value_counts()
            keep = lambda p, lv=lv: p.nse_model == lv
            for r in contrast(S.mean("Men", keep), S.mean("Women", keep)):
                bys.append(dict(ses=lv, n_men=n["Men"], n_women=n["Women"], **r))
        pd.DataFrame(bys).to_csv(os.path.join(OUT, "by_ses_level.csv"), index=False)

    cond = []
    # conditional profile (other subjects at Q3, modal cohort and SES), as reported in version 1
    base = dict(math_q="Q3", science_q="Q3", language_q="Q3",
                nse_model=df.nse_model.mode()[0], sb11_period=df.sb11_period.mode()[0])
    for s_ in SUBJ:
        for q in Q:
            nd = pd.DataFrame([dict(base, gender=g, **{s_: q}) for g in ("Men", "Women")])
            X1, _ = design(nd, ses, levels)
            p1 = probs(X1, beta)
            for r in contrast(p1[:, 0, :], p1[:, 1, :]):
                cond.append(dict(subject=s_, quintile=q, **r))

    pd.DataFrame(cond).to_csv(os.path.join(OUT, f"conditional_profile_{tag}.csv"), index=False)

    # calibration / posterior predictive check by gender x mathematics quintile
    c, Y = cells_of(df, ses); X, names = design(c, ses, levels)
    thin = beta[::8]
    P = np.concatenate([probs(X, thin[i:i + 50]) for i in range(0, len(thin), 50)])
    rng = np.random.default_rng(20260616)
    n = Y.sum(1).astype(int)
    rep = np.stack([rng.multinomial(n, p / p.sum(1, keepdims=True)) for p in P])
    cal = []
    for (g, q), idx in c.groupby(["gender", "math_q"]).indices.items():
        tot = Y[idx].sum()
        for k, fid in enumerate(FID):
            r = 100 * rep[:, idx, k].sum(1) / tot
            obs = 100 * Y[idx, k].sum() / tot
            cal.append(dict(gender=g, math_q=q, field=fid, n=int(tot), observed=obs,
                            predicted=r.mean(), lo=np.percentile(r, 2.5), hi=np.percentile(r, 97.5)))
    pd.DataFrame(cal).to_csv(os.path.join(OUT, f"calibration_{tag}.csv"), index=False)
    print("done", tag)
