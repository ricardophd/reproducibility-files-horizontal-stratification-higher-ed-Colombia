"""
Bayesian logistic regression with a Laplace approximation.

Implements the model used throughout the paper:

    logit(p) = b0 + b1*Women
               + sum_k b_k  MathQ_k  + sum_k b_k SciQ_k + sum_k b_k LangQ_k
               + sum   b    NSE      + sum   b   Cohort
               + sum_k g_k (Women x MathQ_k)
               + sum_k g_k (Women x SciQ_k)
               + sum_k g_k (Women x LangQ_k)

Priors: Normal(0, 2.5) intercept, Normal(0, 1.5) main effects,
        Normal(0, 1.0) interactions.

The posterior mode is found by penalised Newton-Raphson using the analytic
Hessian, and the posterior is approximated by a multivariate normal centred
at the mode with covariance equal to the inverse Hessian. This is the same
Laplace approximation used in the R implementation and reproduces it to
within Monte Carlo error.

Reference-level conventions match R's model.matrix with treatment contrasts:
gender reference "Men", quintile reference "Q1", and the first sorted level
for socioeconomic index and cohort.
"""
import numpy as np
import pandas as pd

QUINTILES = ["Q1", "Q2", "Q3", "Q4", "Q5"]
SUBJECTS = [("math", "math_q", "Mathematics"),
            ("science", "science_q", "Natural sciences"),
            ("language", "language_q", "Language")]

MODEL_KEY = ["gender", "math_q", "science_q", "language_q", "nse_model", "sb11_period"]


def build_design(cells, levels):
    """Construct the design matrix and coefficient names."""
    cols, names = [], []
    n = len(cells)
    cols.append(np.ones(n)); names.append("(Intercept)")

    g = (cells["gender"].values == "Women").astype(float)
    cols.append(g); names.append("genderWomen")

    for _, col, _ in SUBJECTS:
        for q in QUINTILES[1:]:
            cols.append((cells[col].values == q).astype(float))
            names.append(f"{col}{q}")

    for lv in levels["nse_model"][1:]:
        cols.append((cells["nse_model"].values == lv).astype(float))
        names.append(f"nse_model{lv}")

    for lv in levels["sb11_period"][1:]:
        cols.append((cells["sb11_period"].values == lv).astype(float))
        names.append(f"sb11_period{lv}")

    for _, col, _ in SUBJECTS:
        for q in QUINTILES[1:]:
            cols.append(g * (cells[col].values == q).astype(float))
            names.append(f"genderWomen:{col}{q}")

    return np.column_stack(cols), names


def prior_sd_vector(names):
    sd = np.full(len(names), 1.5)
    for i, nm in enumerate(names):
        if nm == "(Intercept)":
            sd[i] = 2.5
        elif ":" in nm:
            sd[i] = 1.0
    return sd


def _expit(eta):
    return np.where(eta >= 0, 1.0 / (1.0 + np.exp(-eta)),
                    np.exp(eta) / (1.0 + np.exp(eta)))


def fit_laplace(X, y, n, prior_sd, tol=1e-10, maxit=300):
    """Posterior mode and covariance for binomial logistic with normal priors.

    X : design matrix (cells x parameters)
    y : successes per cell
    n : trials per cell
    """
    beta = np.zeros(X.shape[1])
    prior_prec = 1.0 / prior_sd ** 2
    iters = 0
    for iters in range(1, maxit + 1):
        eta = X @ beta
        mu = _expit(eta)
        w = np.maximum(n * mu * (1 - mu), 1e-12)
        grad = X.T @ (y - n * mu) - beta * prior_prec
        H = (X * w[:, None]).T @ X + np.diag(prior_prec)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(H) @ grad
        new = beta + step
        if not np.all(np.isfinite(new)):
            break
        shift = np.max(np.abs(new - beta))
        beta = new
        if shift < tol:
            break

    eta = X @ beta
    mu = _expit(eta)
    w = np.maximum(n * mu * (1 - mu), 1e-12)
    H = (X * w[:, None]).T @ X + np.diag(prior_prec)
    try:
        vcov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        vcov = np.linalg.pinv(H)
    return beta, vcov, iters


def draw_posterior(beta, vcov, ndraws, rng):
    """Draw from the multivariate normal posterior approximation."""
    S = (vcov + vcov.T) / 2.0
    vals, vecs = np.linalg.eigh(S)
    vals = np.maximum(vals, 1e-8)
    L = np.linalg.cholesky(vecs @ np.diag(vals) @ vecs.T)
    return beta + rng.standard_normal((ndraws, len(beta))) @ L.T


def aggregate_cells(df, outcome, weight=None):
    """Collapse individual records to binomial cells, optionally weighted."""
    if weight is None:
        return (df.groupby(MODEL_KEY, observed=True)
                  .agg(hits=(outcome, "sum"), n=(outcome, "size"))
                  .reset_index())
    d = df.copy()
    d["_h"] = d[outcome] * d[weight]
    return (d.groupby(MODEL_KEY, observed=True)
              .agg(hits=("_h", "sum"), n=(weight, "sum"))
              .reset_index())


def make_newdata(df, subject_col):
    """Counterfactual profile: focal subject varies Q1..Q5, others held at Q3,
    socioeconomic index and cohort held at their modal values."""
    modal_nse = df["nse_model"].value_counts().idxmax()
    modal_per = df["sb11_period"].value_counts().idxmax()
    rows = []
    for gender in ["Men", "Women"]:
        for q in QUINTILES:
            r = {"gender": gender, "math_q": "Q3", "science_q": "Q3",
                 "language_q": "Q3", "nse_model": modal_nse,
                 "sb11_period": modal_per, "quintile": q}
            r[subject_col] = q
            rows.append(r)
    return pd.DataFrame(rows)


def predict_draws(newdata, levels, names, beta_draws):
    """Posterior draws of predicted probability for each row of newdata."""
    Xn, nm = build_design(newdata, levels)
    idx = {a: i for i, a in enumerate(nm)}
    Xa = np.zeros((len(newdata), len(names)))
    for j, a in enumerate(names):
        if a in idx:
            Xa[:, j] = Xn[:, idx[a]]
    return _expit(Xa @ beta_draws.T)


def summarise_contrasts(P, field_id, field_label, subject, subject_label, rope=0.01):
    """Same-quintile and one-quintile-offset gender contrasts from draws.

    P has 10 rows: men Q1..Q5 then women Q1..Q5.
    """
    same, offset = [], []
    for qi, q in enumerate(QUINTILES):
        d = P[5 + qi] - P[qi]
        same.append(dict(field_id=field_id, field_label=field_label,
                         subject=subject, subject_label=subject_label, quintile=q,
                         diff_pp=100 * np.median(d),
                         lo_pp=100 * np.percentile(d, 2.5),
                         hi_pp=100 * np.percentile(d, 97.5),
                         pr_women_higher=float(np.mean(d > 0)),
                         pr_rope=float(np.mean(np.abs(d) < rope))))
    for k in range(4):
        d = P[5 + k + 1] - P[k]
        offset.append(dict(field_id=field_id, field_label=field_label,
                           subject=subject, subject_label=subject_label,
                           comparison=f"Women {QUINTILES[k+1]} vs Men {QUINTILES[k]}",
                           diff_pp=100 * np.median(d),
                           lo_pp=100 * np.percentile(d, 2.5),
                           hi_pp=100 * np.percentile(d, 97.5),
                           pr_women_higher=float(np.mean(d > 0))))
    return same, offset
