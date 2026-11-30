"""
Extended sensitivity analyses on individual records (n = 124,342).

 M1  primary specification, individual level (check against the Bayesian fit)
 M2  M1 + school ownership, school calendar, department, age at Saber 11
 M3  M1 with continuous scores (restricted cubic splines x gender)
 M4  M3 + the covariates of M2
M1-M4: multinomial logit, penalised by the prior SDs of the primary model;
average marginal effects with delta-method intervals; standard errors that are
model-based, clustered by school, and clustered by higher-education institution.
 FE  linear probability models with school or institution fixed effects.

Input : 01_Data/restricted/extended.csv (09_extract_extended.py; not public)
Output: 03_Results/Tables/revision/sens_extended.csv, sens_fixed_effects.csv
"""
import os, sys
import numpy as np, pandas as pd
from scipy import sparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multinomial import ROOT, FIELDS, FID, Q, SUBJ, prepare

OUT = os.path.join(ROOT, "03_Results", "Tables", "revision")
J = len(FIELDS)
REF = FID.index("economics")
NONREF = [k for k in range(J) if k != REF]
STEM = [i for i, f in enumerate(FIELDS) if f[3]]
OUTCOMES = [(f[1], [i]) for i, f in enumerate(FIELDS)] + [
    ("stem_pooled", STEM), ("stem_excl_health", [i for i in STEM if FIELDS[i][1] != "health"])]


def dummies(s, name, ref=None):
    d = pd.get_dummies(s.astype(str), prefix=name, dtype=float)
    return d.drop(columns=f"{name}_{ref}" if ref is not None else d.sum().idxmax())


def rcs(x, name):
    """Restricted cubic spline, four knots (Harrell), columns scaled to unit SD."""
    k = np.quantile(x, [.05, .35, .65, .95])
    cube = lambda u: np.clip(u, 0, None) ** 3
    cols = [x]
    for j in range(2):
        cols.append((cube(x - k[j]) - cube(x - k[2]) * (k[3] - k[j]) / (k[3] - k[2])
                     + cube(x - k[3]) * (k[2] - k[j]) / (k[3] - k[2])) / (k[3] - k[0]) ** 2)
    return pd.DataFrame({f"{name}_s{i}": (c - c.mean()) / c.std() for i, c in enumerate(cols)})


def blocks(d, continuous, covariates, ses=True):
    if continuous:
        A = pd.concat([rcs(d[s.replace("_q", "_z")].values, s[:-2]) for s in SUBJ], axis=1)
    else:
        A = pd.concat([dummies(d[s], s, "Q1") for s in SUBJ], axis=1)
    Z = [pd.DataFrame({"intercept": np.ones(len(d))}), A,
         dummies(d.sb11_period, "cohort")] + ([dummies(d.nse_model, "nse")] if ses else [])
    if covariates:
        age = d.age.where(d.age.between(14, 60))
        group = pd.cut(age, [13, 15, 16, 17, 18, 20, 60],
                       labels=["14-15", "16", "17", "18", "19-20", "21+"]).astype(object).fillna("unknown")
        Z += [dummies(d.school_type, "school_type"), dummies(d.calendar, "calendar"),
              dummies(d.department, "department"), dummies(group, "age")]
    Z = pd.concat([z.reset_index(drop=True) for z in Z], axis=1)
    return Z, A.reset_index(drop=True)


def design_g(Z, A, g):
    g = np.broadcast_to(np.asarray(g, float), (len(Z),))[:, None]
    return np.hstack([Z.values, g, g * A.values])


def softmax(X, B):
    eta = np.zeros((len(X), J))
    eta[:, NONREF] = X @ B.T
    eta -= eta.max(1, keepdims=True)
    p = np.exp(eta)
    return p / p.sum(1, keepdims=True)


def fit(X, Y, sd):
    p_, m = X.shape[1], J - 1
    prec = np.tile(1 / sd ** 2, m)
    B = np.zeros((m, p_))
    B[:, 0] = np.log(Y.mean(0)[NONREF] / Y.mean(0)[REF])

    def value(B):
        p = softmax(X, B)
        return np.sum(Y * np.log(p + 1e-300)) - 0.5 * np.sum(prec * B.ravel() ** 2)

    v = value(B)
    for _ in range(60):
        P = softmax(X, B)[:, NONREF]
        grad = ((Y[:, NONREF] - P).T @ X).ravel() - prec * B.ravel()
        H = np.empty((m * p_, m * p_))
        for a in range(m):
            for b in range(a, m):
                w = P[:, a] * ((a == b) - P[:, b])
                h = X.T @ (X * w[:, None])
                H[a * p_:(a + 1) * p_, b * p_:(b + 1) * p_] = h
                H[b * p_:(b + 1) * p_, a * p_:(a + 1) * p_] = h.T
        H[np.diag_indices_from(H)] += prec
        step = np.linalg.solve(H, grad)
        t = 1.0
        while True:
            new = B + t * step.reshape(m, p_)
            vn = value(new)
            if vn >= v - 1e-9 or t < 1e-4:
                break
            t /= 2
        B, done, v = new, np.abs(t * step).max() < 1e-6, vn
        if done:
            break
    return B, np.linalg.inv(H), done


def sandwich(X, Y, B, Hi, groups):
    R = (Y - softmax(X, B))[:, NONREF]
    codes = pd.factorize(groups)[0]
    G = codes.max() + 1
    C = sparse.csr_matrix((np.ones(len(X)), (codes, np.arange(len(X)))), shape=(G, len(X)))
    S = np.hstack([C @ (X * R[:, a:a + 1]) for a in range(J - 1)])
    return Hi @ (S.T @ S) @ Hi * G / (G - 1)


def effects(Z, A, B, covs, subsets):
    rows = []
    Xm, Xw = design_g(Z, A, 0), design_g(Z, A, 1)
    Pm, Pw = softmax(Xm, B), softmax(Xw, B)
    for label, mask in subsets:
        for name, ix in OUTCOMES:
            vals, grads = [], []
            for X, P in ((Xm[mask], Pm[mask]), (Xw[mask], Pw[mask])):
                q = P[:, ix].sum(1)
                grads.append(np.concatenate(
                    [((P[:, k] * ((k in ix) - q)) @ X) / len(X) for k in NONREF]))
                vals.append(q.mean())
            d, lrr = vals[1] - vals[0], np.log(vals[1] / vals[0])
            gd, gr = grads[1] - grads[0], grads[1] / vals[1] - grads[0] / vals[0]
            for se_type, V in covs.items():
                sd, sr = np.sqrt(gd @ V @ gd), np.sqrt(gr @ V @ gr)
                rows.append(dict(subset=label, field=name, se=se_type, men=100 * vals[0], women=100 * vals[1],
                                 diff=100 * d, lo=100 * (d - 1.96 * sd), hi=100 * (d + 1.96 * sd),
                                 rr=np.exp(lrr), rr_lo=np.exp(lrr - 1.96 * sr), rr_hi=np.exp(lrr + 1.96 * sr)))
    return rows


def fixed_effects(d, Z, A, Y):
    rows = []
    g = (d.gender == "Women").values.astype(float)
    X = np.hstack([design_g(Z, A, g)[:, 1:]])          # drop intercept
    names = list(Z.columns[1:]) + ["women"] + ["women x " + c for c in A.columns]
    gi = names.index("women")
    L = np.zeros(len(names)); L[gi] = 1; L[gi + 1:] = A.values.mean(0)
    for by in (None, "school", "institution"):
        codes = np.zeros(len(d), int) if by is None else pd.factorize(d[by])[0]
        G = codes.max() + 1
        C = sparse.csr_matrix((np.ones(len(d)), (codes, np.arange(len(d)))), shape=(G, len(d)))
        n = np.asarray(C.sum(1)).ravel()
        Xd = X - (C @ X / n[:, None])[codes]
        XtXi = np.linalg.pinv(Xd.T @ Xd)
        for name, ix in OUTCOMES:
            y = Y[:, ix].sum(1)
            yd = y - (C @ y / n)[codes]
            b = XtXi @ (Xd.T @ yd)
            e = yd - Xd @ b
            cl = pd.factorize(d.school)[0] if by is None else codes
            Gc = cl.max() + 1
            Cc = sparse.csr_matrix((np.ones(len(d)), (cl, np.arange(len(d)))), shape=(Gc, len(d)))
            S = Cc @ (Xd * e[:, None])
            V = XtXi @ (S.T @ S) @ XtXi * Gc / (Gc - 1)
            est, se = 100 * L @ b, 100 * np.sqrt(L @ V @ L)
            rows.append(dict(fixed_effects=by or "none", groups=G if by else 0, field=name,
                             diff=est, lo=est - 1.96 * se, hi=est + 1.96 * se))
    return rows


def main():
    raw = pd.read_csv(os.path.join(ROOT, "01_Data", "restricted", "extended.csv"))
    d = prepare(raw).reset_index(drop=True)
    assert len(d) == 124342, len(d)
    Y = np.zeros((len(d), J))
    Y[np.arange(len(d)), pd.Categorical(d.field, categories=FID).codes] = 1
    subsets = [("all", np.ones(len(d), bool))] + [(f"math {q}", (d.math_q == q).values) for q in Q]
    g = (d.gender == "Women").values.astype(float)
    for tag, ses in (("", True), ("_noses", False)):
        out = []
        for model, cont, cov in (("M1 primary specification", False, False), ("M2 + context covariates", False, True),
                                 ("M3 continuous scores", True, False), ("M4 continuous + covariates", True, True)):
            Z, A = blocks(d, cont, cov, ses)
            X = design_g(Z, A, g)
            sd = np.r_[2.5, np.full(Z.shape[1] - 1, 1.5), 1.5, np.full(A.shape[1], 1.0)]
            B, Hi, ok = fit(X, Y, sd)
            covs = {"model": Hi, "school": sandwich(X, Y, B, Hi, d.school),
                    "institution": sandwich(X, Y, B, Hi, d.institution)}
            out += [dict(model=model, parameters=B.size, **r) for r in effects(Z, A, B, covs, subsets)]
            print(model, "converged" if ok else "NOT CONVERGED", B.size, flush=True)
        pd.DataFrame(out).to_csv(os.path.join(OUT, f"sens_extended{tag}.csv"), index=False)
        Z, A = blocks(d, False, False, ses)
        pd.DataFrame(fixed_effects(d, Z, A, Y)).to_csv(os.path.join(OUT, f"sens_fixed_effects{tag}.csv"), index=False)
    print("clusters: schools", d.school.nunique(), "institutions", d.institution.nunique())


if __name__ == "__main__":
    main()
