"""
Bayesian multinomial logistic regression for field of study (eight areas).

One coherent model replaces the eight separate binary models of version 1, so
predicted probabilities sum to one. Fitted with the No-U-Turn Sampler (NumPyro);
the sampler is preconditioned with the posterior mode and curvature.

Priors: Normal(0, 2.5) intercepts, Normal(0, 1.5) main effects, Normal(0, 1.0)
gender-by-quintile interactions, on 0/1 indicator predictors.
"""
import os, unicodedata
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.diagnostics import summary

jax.config.update("jax_enable_x64", True)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
Q = ["Q1", "Q2", "Q3", "Q4", "Q5"]
SUBJ = ["math_q", "science_q", "language_q"]
# (stored label stripped of accents, short id, English label, STEM). First = reference.
FIELDS = [
    ("ECONOMIA, ADMINISTRACION, CONTADURIA Y AFINES", "economics", "Economics, business, accounting", False),
    ("INGENIERIA, ARQUITECTURA, URBANISMO Y AFINES", "engineering", "Engineering, architecture, urbanism", True),
    ("MATEMATICAS Y CIENCIAS NATURALES", "math_natsci", "Mathematics and natural sciences", True),
    ("AGRONOMIA, VETERINARIA Y AFINES", "agronomy", "Agronomy and veterinary sciences", True),
    ("CIENCIAS DE LA SALUD", "health", "Health sciences", True),
    ("CIENCIAS SOCIALES Y HUMANAS", "social_sci", "Social sciences and humanities", False),
    ("CIENCIAS DE LA EDUCACION", "education", "Education", False),
    ("BELLAS ARTES", "fine_arts", "Fine arts", False),
]
FID = [f[1] for f in FIELDS]


def norm(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).upper().strip()


def data_file(stem):
    """Prefer the de-duplicated file written by 00_sample_flow.py when it exists."""
    d = os.path.join(ROOT, "01_Data", stem + "_dedup.csv")
    return d if os.path.exists(d) else os.path.join(ROOT, "01_Data", stem + ".csv")


def prepare(df):
    m = {f[0]: f[1] for f in FIELDS}
    df["field"] = df.area_conocimiento.map(norm).map(m)
    assert df.field.notna().all()
    return df


def load():
    return prepare(pd.read_csv(data_file("analytic_model_field_data"), dtype={"sb11_period": str}))


def keys(ses):
    return ["gender"] + SUBJ + (["nse_model"] if ses else []) + ["sb11_period"]


def cells_of(df, ses, weight=None):
    k = keys(ses)
    d = df.assign(_w=1.0 if weight is None else df[weight])
    t = d.pivot_table(index=k, columns="field", values="_w", aggfunc="sum", fill_value=0.0)
    t = t.reindex(columns=FID, fill_value=0.0)
    return t.index.to_frame(index=False), t.values.astype(float)


def design(c, ses, levels):
    g = (c.gender.values == "Women").astype(float)
    cols, names = [np.ones(len(c)), g], ["intercept", "women"]
    for s in SUBJ:
        for q in Q[1:]:
            cols.append((c[s].values == q).astype(float)); names.append(f"{s}:{q}")
    if ses:
        for lv in levels["nse_model"][1:]:
            cols.append((c.nse_model.values == lv).astype(float)); names.append(f"ses:{lv}")
    for lv in levels["sb11_period"][1:]:
        cols.append((c.sb11_period.values == lv).astype(float)); names.append(f"cohort:{lv}")
    for s in SUBJ:
        for q in Q[1:]:
            cols.append(g * (c[s].values == q)); names.append(f"women x {s}:{q}")
    return np.column_stack(cols), names


def get_levels(df):
    return {"nse_model": ["NSE1", "NSE2", "NSE3", "NSE4", "NO INFO"],
            "sb11_period": sorted(df.sb11_period.unique())}


def prior_sd(names, scale=1.0):
    return scale * np.array([2.5 if n == "intercept" else 1.0 if " x " in n else 1.5 for n in names])


def make_logpost(X, Y, sd):
    X, Y, sd = jnp.array(X), jnp.array(Y), jnp.array(sd)
    P, K = X.shape[1], Y.shape[1]

    def lp(b):
        B = b.reshape(P, K - 1)
        eta = jnp.concatenate([jnp.zeros((X.shape[0], 1)), X @ B], axis=1)
        ll = jnp.sum(Y * jax.nn.log_softmax(eta, axis=1))
        return ll - 0.5 * jnp.sum((B / sd[:, None]) ** 2)
    return lp, P * (K - 1)


def laplace(X, Y, sd, maxit=60):
    """Posterior mode (Newton) and covariance of the multinomial model."""
    lp, D = make_logpost(X, Y, sd)
    P, K1 = X.shape[1], Y.shape[1] - 1
    Xj = jnp.array(X); n = jnp.array(Y.sum(1)); grad = jax.jit(jax.grad(lp))

    @jax.jit
    def neghess(b):
        p = jax.nn.softmax(jnp.concatenate([jnp.zeros((Xj.shape[0], 1)), Xj @ b.reshape(P, K1)], axis=1), axis=1)[:, 1:]
        blocks = [[(Xj * (n * (p[:, a] * (a == c) - p[:, a] * p[:, c]))[:, None]).T @ Xj for c in range(K1)] for a in range(K1)]
        H = jnp.block([[blocks[a][c] for c in range(K1)] for a in range(K1)])
        # reorder from (category, predictor) to (predictor, category)
        idx = jnp.arange(P * K1).reshape(K1, P).T.reshape(-1)
        H = H[idx][:, idx]
        return H + jnp.diag(jnp.repeat(1.0 / jnp.array(sd) ** 2, K1))

    lpj = jax.jit(lp)
    b = jnp.zeros(D)
    for _ in range(maxit):
        step = jnp.linalg.solve(neghess(b), grad(b))
        t, cur = 1.0, lpj(b)
        while lpj(b + t * step) < cur - 1e-9 and t > 1e-4:
            t /= 2
        b = b + t * step
        if np.max(np.abs(t * step)) < 1e-8:
            break
    cov = jnp.linalg.inv(neghess(b))
    return np.array(b), np.array((cov + cov.T) / 2)


def laplace_draws(mode, cov, n, seed):
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(len(mode)))
    return mode + np.random.default_rng(seed).standard_normal((n, len(mode))) @ L.T


def nuts(X, Y, sd, seed=20260616, warmup=400, draws=1000, chains=4):
    lp, D = make_logpost(X, Y, sd)
    mode, cov = laplace(X, Y, sd)
    L = jnp.array(np.linalg.cholesky(cov + 1e-12 * np.eye(D)))
    m = jnp.array(mode)

    def model():
        z = numpyro.sample("z", dist.ImproperUniform(dist.constraints.real_vector, (), (D,)))
        numpyro.factor("lp", lp(m + L @ z))

    mc = MCMC(NUTS(model, target_accept_prob=0.9, max_tree_depth=8), num_warmup=warmup,
              num_samples=draws, num_chains=chains, chain_method="vectorized", progress_bar=False)
    rng = np.random.default_rng(seed)
    init = {"z": jnp.array(rng.normal(0, 0.5, (chains, D)))}
    mc.run(jax.random.PRNGKey(seed), init_params=init, extra_fields=("diverging",))
    z = np.array(mc.get_samples(group_by_chain=True)["z"])
    beta = mode + z @ np.array(L).T
    s = summary({"b": beta})["b"]
    diag = dict(max_rhat=float(np.max(s["r_hat"])), min_ess=float(np.min(s["n_eff"])),
                divergences=int(np.sum(mc.get_extra_fields()["diverging"])),
                chains=chains, warmup=warmup, draws_per_chain=draws)
    return beta.reshape(-1, D), diag, (mode, cov)


def probs(X, beta, K=8):
    """Predicted probabilities, shape (draws, rows, K)."""
    P = X.shape[1]
    B = beta.reshape(len(beta), P, K - 1)
    eta = np.einsum("ip,dpk->dik", X, B, optimize=True)
    eta = np.concatenate([np.zeros(eta.shape[:2] + (1,)), eta], axis=2)
    e = np.exp(eta - eta.max(2, keepdims=True))
    return e / e.sum(2, keepdims=True)


class Standardiser:
    """Average predicted probabilities over the observed covariate distribution."""

    def __init__(self, df, ses, levels, beta):
        c, Y = cells_of(df, ses)
        c["n"] = Y.sum(1)
        self.k = [x for x in keys(ses) if x != "gender"]
        self.pop = c.groupby(self.k, as_index=False)["n"].sum()
        self.ses, self.levels, self.beta = ses, levels, beta
        self.gender_n = df

    def mean(self, gender, keep=None, setting=None):
        pop = self.pop if keep is None else self.pop[keep(self.pop)]
        new = pop.copy()
        new["gender"] = gender
        for col, val in (setting or {}).items():
            new[col] = val
        X, _ = design(new, self.ses, self.levels)
        w = pop.n.values / pop.n.values.sum()
        out = 0.0
        for i in range(0, len(self.beta), 100):           # chunks keep memory low
            p = probs(X, self.beta[i:i + 100])
            part = np.einsum("dik,i->dk", p, w)
            out = part if i == 0 else np.vstack([out, part])
        return out                                          # (draws, K)
