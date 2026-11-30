"""Fit the multinomial model with and without socioeconomic level (NUTS).
Output: 04_Model/multinomial_draws_{ses,noses}.npz and 03_Results/Tables/revision/mcmc_diagnostics.csv
Run: python 02_Code/Python/05_fit_multinomial.py"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multinomial import *

OUT = os.path.join(ROOT, "03_Results", "Tables", "revision")
MOD = os.path.join(ROOT, "04_Model")
os.makedirs(OUT, exist_ok=True); os.makedirs(MOD, exist_ok=True)
df = load(); levels = get_levels(df); rows = []
for tag, ses in (("ses", True), ("noses", False)):
    c, Y = cells_of(df, ses); X, names = design(c, ses, levels)
    beta, diag, (mode, cov) = nuts(X, Y, prior_sd(names))
    np.savez_compressed(os.path.join(MOD, f"multinomial_draws_{tag}.npz"), beta=beta.astype(np.float32), mode=mode)
    rows.append(dict(model=tag, cells=len(c), predictors=X.shape[1], parameters=beta.shape[1], **diag))
    print(rows[-1])
pd.DataFrame(rows).to_csv(os.path.join(OUT, "mcmc_diagnostics.csv"), index=False)
