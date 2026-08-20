"""
Construction of the population denominators (requires authorized raw data).

This script documents how 01_Data/selection_cell_counts.csv was produced from
the raw secondary examination files. It is included for transparency and is
NOT required to reproduce any result in the paper: the aggregate cell counts
it produces are already supplied in 01_Data/.

It reads all secondary examination cohort files from 2014-2 through 2018-2,
computes within-cohort achievement quintiles on the full examinee population,
flags which examinees appear in the linked higher education file, and
aggregates to cell counts containing no individual records.

Requires the raw ICFES directories described in README.md under
"Rebuilding from raw records". Delimiters vary across cohort files and are
detected from the header line.
"""
import os, pickle
import numpy as np
import pandas as pd

RAW = os.environ.get("ICFES_RAW_ROOT", "")   # folder holding dataSaber11/ etc.
OUT = os.environ.get("SCAN_OUT", "./selection_cell_counts.csv")
Q = ["Q1", "Q2", "Q3", "Q4", "Q5"]

SPECS = [("20142", "SB11_20142.txt"), ("20151", "SB11_20151.txt"),
         ("20152", "SB11_20152.txt"), ("20161", "SB11_20161.txt"),
         ("20162", "SB11_20162.txt"), ("20171", "SB11_20171.TXT"),
         ("20172", "SB11_20172.TXT"), ("20181", "SB11_20181.TXT"),
         ("20182", "SB11_20182.TXT")]

WANT = ["ESTU_CONSECUTIVO", "ESTU_GENERO", "PUNT_MATEMATICAS",
        "PUNT_C_NATURALES", "PUNT_LECTURA_CRITICA", "PUNT_LENGUAJE"]


def read_cols(path):
    """Delimiter-agnostic reader for the columns needed."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\r\n")
        cands = {c: header.count(c) for c in ["|", "\xac", ";", "\t", ","]}
        sep = max(cands, key=cands.get)
        names = [c.upper().strip() for c in header.split(sep)]
        idx = {w: names.index(w) for w in WANT if w in names}
        if "PUNT_LENGUAJE" not in idx and "PUNT_LECTURA_CRITICA" in idx:
            idx["PUNT_LENGUAJE"] = idx["PUNT_LECTURA_CRITICA"]
        keys = [k for k in ["ESTU_CONSECUTIVO", "ESTU_GENERO", "PUNT_MATEMATICAS",
                            "PUNT_C_NATURALES", "PUNT_LENGUAJE"] if k in idx]
        pos = [idx[k] for k in keys]
        mx = max(pos)
        out = [[] for _ in keys]
        for line in fh:
            p = line.rstrip("\r\n").split(sep)
            if len(p) <= mx:
                continue
            for j, i in enumerate(pos):
                out[j].append(p[i])
    return pd.DataFrame(dict(zip(keys, out))), sep


def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def quintile(x):
    """Within-cohort quintiles matching R's quantile type 7 and cut()."""
    out = np.array([None] * len(x), dtype=object)
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return out
    br = np.unique(np.quantile(x[ok], [0, .2, .4, .6, .8, 1.0]))
    if len(br) == 6:
        out[ok] = pd.cut(x[ok], bins=br, labels=Q, include_lowest=True,
                         right=True).astype(object)
    return out


def clean_gender(s):
    y = s.astype(str).str.upper().str.strip()
    return np.where(y.isin(["M", "MASCULINO", "HOMBRE", "MALE"]), "Men",
           np.where(y.isin(["F", "FEMENINO", "MUJER", "FEMALE"]), "Women", None))


def build_linked_ids(raw_root):
    """SB11 identifiers linked to a 2022 higher education record."""
    a = pd.read_csv(os.path.join(raw_root, "cruces-SB11-SBPRO",
                                 "llaveSB112006_SBPro2019.txt"), sep=",", dtype=str)
    a = a.rename(columns={"estu_consecutivo_11": "sb11"})[["sb11", "estu_consecutivo_PRO"]]
    b = pd.read_csv(os.path.join(raw_root, "cruces-SB11-SBPRO",
                                 "Llave_Saber11_SaberPro.txt"), sep=";", dtype=str)
    b = b.rename(columns={"estu_consecutivo_sb11": "sb11",
                          "estu_consecutivo_sbpro": "estu_consecutivo_PRO"})
    b = b[["sb11", "estu_consecutivo_PRO"]]
    k = pd.concat([a, b], ignore_index=True).dropna().drop_duplicates()
    k["year"] = k.estu_consecutivo_PRO.str.extract(r"^EK(\d{4})")
    return set(k.loc[k.year == "2022", "sb11"].unique())


def main():
    if not RAW:
        raise SystemExit("Set ICFES_RAW_ROOT to the folder containing "
                         "dataSaber11/ and cruces-SB11-SBPRO/.")
    linked = build_linked_ids(RAW)
    print(f"linked identifiers: {len(linked):,}")

    frames = []
    for per, fn in SPECS:
        d, sep = read_cols(os.path.join(RAW, "dataSaber11", fn))
        d["gender"] = clean_gender(d["ESTU_GENERO"])
        for src, dst in [("PUNT_MATEMATICAS", "math_q"),
                         ("PUNT_C_NATURALES", "science_q"),
                         ("PUNT_LENGUAJE", "language_q")]:
            d[dst] = quintile(to_num(d[src]).values) if src in d.columns else None
        d["linked"] = d["ESTU_CONSECUTIVO"].isin(linked).astype(int)
        k = d[["gender", "math_q", "science_q", "language_q", "linked"]].copy()
        k["sb11_period"] = per
        frames.append(k)
        print(f"{per}: {len(d):>8,} examinees, sep={sep!r}, linked={int(d.linked.sum()):>7,}")

    pop = pd.concat(frames, ignore_index=True).dropna(
        subset=["gender", "math_q", "science_q", "language_q"])
    cells = (pop.groupby(["gender", "math_q", "science_q", "language_q", "sb11_period"],
                         observed=True)
                .agg(N_pop=("linked", "size"), n_linked=("linked", "sum"))
                .reset_index())
    cells.to_csv(OUT, index=False)
    print(f"\n{len(cells)} cells covering {int(cells.N_pop.sum()):,} examinees -> {OUT}")


if __name__ == "__main__":
    main()
