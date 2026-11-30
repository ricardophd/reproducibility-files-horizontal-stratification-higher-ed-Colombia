"""
Rebuild the linked sample from the raw ICFES files, one record per student,
and count every step of the data flow (requires authorised raw data).

    ICFES_RAW_ROOT=<folder holding dataSaber11/ dataSaberPro/ cruces-SB11-SBPRO/> \
        python 02_Code/Python/00_sample_flow.py

Writes:
  03_Results/Tables/revision/sample_flow.csv        counts at every step
  01_Data/analytic_model_field_data_dedup.csv       de-duplicated analytic file (no identifiers)
  01_Data/selection_cell_counts_dedup.csv           matching population denominators

Rules: one row per Saber Pro 2022 record. The 2022-2 file lists 2,735 records
twice (identical area and gender); version 1 kept both copies, which is why its
analytic file had 126,366 rows instead of 124,342. If a record were linked to
several Saber 11 attempts inside the window, the most recent would be kept (this
does not occur in the 2022 crosswalk).
"""
import os, sys, unicodedata, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RAW = os.environ.get("ICFES_RAW_ROOT", "")
Q = ["Q1", "Q2", "Q3", "Q4", "Q5"]
FILES = {"20142": "SB11_20142.txt", "20151": "SB11_20151.txt", "20152": "SB11_20152.txt",
         "20161": "SB11_20161.txt", "20162": "SB11_20162.txt", "20171": "SB11_20171.TXT",
         "20172": "SB11_20172.TXT", "20181": "SB11_20181.TXT", "20182": "SB11_20182.TXT"}
flow = []


def count(step, n, note=""):
    flow.append(dict(step=step, n=int(n), note=note))
    print(f"{int(n):>11,}  {step}  {note}")


def read(path, want):
    with open(path, "rb") as fh:
        head = fh.read(4000).split(b"\n")[0]
    enc = "latin-1" if (b"\xac" in head and b"\xc2\xac" not in head) else "utf-8"
    with open(path, "r", encoding=enc, errors="replace") as fh:
        header = fh.readline().rstrip("\r\n").lstrip("﻿")
        sep = max(["|", "\xac", ";", "\t", ","], key=header.count)
        names = [c.upper().strip().strip('"') for c in header.split(sep)]
        pos = {w: names.index(w) for w in want if w in names}
        out = {w: [] for w in pos}
        for line in fh:
            p = line.rstrip("\r\n").split(sep)
            for w, i in pos.items():
                out[w].append(p[i].strip().strip('"') if i < len(p) else "")
    return pd.DataFrame(out)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).upper().strip()


def gender(s):
    y = s.astype(str).str.upper().str.strip()
    return np.where(y.isin(["M", "MASCULINO", "HOMBRE", "MALE"]), "Men",
                    np.where(y.isin(["F", "FEMENINO", "MUJER", "FEMALE"]), "Women", None))


def quintile(x):
    x = pd.to_numeric(x.astype(str).str.replace(",", ".", regex=False), errors="coerce").values
    out = np.array([None] * len(x), dtype=object)
    ok = np.isfinite(x)
    br = np.unique(np.quantile(x[ok], [0, .2, .4, .6, .8, 1.0]))
    if len(br) != 6:                       # ties: fall back to average ranks, as in the R code
        x = pd.Series(x).rank().values
        br = np.unique(np.quantile(x[ok], [0, .2, .4, .6, .8, 1.0]))
    out[ok] = pd.cut(x[ok], bins=br, labels=Q[:len(br) - 1], include_lowest=True).astype(object)
    return out


CACHE = os.environ.get("ICFES_CACHE", "")


def cached(name, fn):
    """Optional on-disk cache (ICFES_CACHE) so a long run can be resumed."""
    if not CACHE:
        return fn()
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, name + ".pkl")
    if os.path.exists(p):
        return pd.read_pickle(p)
    if time.time() - T0 > BUDGET:
        raise SystemExit("PAUSE: time budget reached; run again to resume")
    x = fn()
    pd.to_pickle(x, p)
    return x


T0 = time.time()
BUDGET = float(os.environ.get("ICFES_BUDGET", "1e9"))


def load_pro():
    want = ["ESTU_CONSECUTIVO", "ESTU_SNIES_PRGMACADEMICO", "ESTU_GENERO"]
    return pd.concat([read(os.path.join(RAW, "dataSaberPro", f"SaberPro_Genericas_{p}.TXT"), want)
                      for p in ("20221", "20222")], ignore_index=True)


def load_s11(per, fn):
    want = ["ESTU_CONSECUTIVO", "ESTU_GENERO", "ESTU_NSE_INDIVIDUAL", "PUNT_MATEMATICAS",
            "PUNT_C_NATURALES", "PUNT_LECTURA_CRITICA", "PUNT_LENGUAJE"]
    d = read(os.path.join(RAW, "dataSaber11", fn), want)
    lang = "PUNT_LECTURA_CRITICA" if "PUNT_LECTURA_CRITICA" in d else "PUNT_LENGUAJE"
    d["gender"] = gender(d.ESTU_GENERO)
    d["math_q"] = quintile(d.PUNT_MATEMATICAS)
    d["science_q"] = quintile(d.PUNT_C_NATURALES)
    d["language_q"] = quintile(d[lang])
    nse = d.get("ESTU_NSE_INDIVIDUAL", pd.Series("", index=d.index)).str.upper().str.strip()
    d["nse_model"] = nse.replace("", "NO INFO")
    d["sb11_period"] = per
    d = d[["ESTU_CONSECUTIVO", "gender", "math_q", "science_q", "language_q", "nse_model", "sb11_period"]]
    for c in d.columns[1:]:
        d[c] = d[c].astype("category")
    return d


def main():
    if not RAW:
        raise SystemExit("Set ICFES_RAW_ROOT.")
    pro = cached("pro", load_pro)
    count("Saber Pro 2022 rows in the released files", len(pro))
    multiplicity = pro.ESTU_CONSECUTIVO.value_counts()
    pro = pro.drop_duplicates("ESTU_CONSECUTIVO")
    count("Saber Pro 2022 distinct records", len(pro))
    count("Saber Pro 2022 without valid gender", pd.isna(gender(pro.ESTU_GENERO)).sum())

    frames = [cached("s11_" + per, lambda: load_s11(per, fn)) for per, fn in FILES.items()]
    s11 = pd.concat(frames, ignore_index=True)
    del frames
    for c in s11.columns[1:]:
        s11[c] = s11[c].astype(str).replace({"nan": None, "None": None}).astype("category")
    count("Saber 11 records, nine administrations", len(s11))
    s11 = s11.drop_duplicates("ESTU_CONSECUTIVO")
    count("Saber 11 distinct records", len(s11))
    count("Excluded: no valid gender", s11.gender.isna().sum())
    s11 = s11[s11.gender.notna()]
    count("Excluded: missing achievement score", s11[["math_q", "science_q", "language_q"]].isna().any(axis=1).sum())
    s11 = s11.dropna(subset=["math_q", "science_q", "language_q"])
    count("Saber 11 population with valid gender and achievement", len(s11))

    # crosswalks
    a = pd.read_csv(os.path.join(RAW, "cruces-SB11-SBPRO", "llaveSB112006_SBPro2019.txt"), sep=",", dtype=str,
                    usecols=["estu_consecutivo_11", "estu_consecutivo_PRO"])
    a = a[a.estu_consecutivo_PRO.str.startswith("EK2022", na=False)]
    b = pd.read_csv(os.path.join(RAW, "cruces-SB11-SBPRO", "Llave_Saber11_SaberPro.txt"), sep=";", dtype=str)
    a = a.rename(columns={"estu_consecutivo_11": "sb11", "estu_consecutivo_PRO": "pro"})
    b = b.rename(columns={"estu_consecutivo_sb11": "sb11", "estu_consecutivo_11": "sb11",
                          "estu_consecutivo_sbpro": "pro", "estu_consecutivo_PRO": "pro"})
    key = pd.concat([a[["sb11", "pro"]], b[["sb11", "pro"]]]).dropna().drop_duplicates()
    key = key[key.pro.str.startswith("EK2022") & key.pro.isin(set(pro.ESTU_CONSECUTIVO))]
    count("Saber Pro 2022 records with a Saber 11 link", key.pro.nunique())
    count("Saber Pro 2022 records without any link", len(pro) - key.pro.nunique())
    key = key.copy()
    key["period"] = key.sb11.str.extract(r"^(?:SABER11|SB11)(\d{5})")[0]
    win = key[key.period.isin(FILES)]
    count("Linked only to Saber 11 outside 2014-2 to 2018-2", key.pro.nunique() - win.pro.nunique())
    count("Linked records inside the window", win.pro.nunique())
    count("Records with more than one Saber 11 link in window", (win.pro.value_counts() > 1).sum())

    # link, one row per student
    m = win.merge(s11, left_on="sb11", right_on="ESTU_CONSECUTIVO")
    count("Excluded: linked record without valid Saber 11 gender or score", win.pro.nunique() - m.pro.nunique())
    count("Linked records with valid gender and achievement", m.pro.nunique())
    all_pairs = m[["pro", "sb11", "gender"]].copy()
    m = m.sort_values(["pro", "period", "sb11"]).drop_duplicates("pro", keep="last")
    m = m.sort_values("pro").drop_duplicates("sb11", keep="first")
    count("Excluded: Saber 11 record shared by two Saber Pro records", all_pairs.pro.nunique() - len(m))
    count("Distinct linked students (one row each)", len(m))

    # programme to knowledge area
    sn = pd.read_excel(os.path.join(RAW, "dataSaberPro", "programas_SNIES.xlsx"), sheet_name="Programas", dtype=str)
    cols = {norm(c).replace(" ", "_"): c for c in sn.columns}
    code = next(v for k, v in cols.items() if k.startswith("CODIGO_SNIES_DEL_PROGRAMA"))
    area = next(v for k, v in cols.items() if k.startswith("AREA_DE_CONOCIMIENTO"))
    clean = lambda s: s.astype(str).str.strip().str.replace(r"\.0+$", "", regex=True)
    sn = pd.DataFrame({"snies": clean(sn[code]), "area_conocimiento": sn[area]}).drop_duplicates("snies")
    pro["snies"] = clean(pro.ESTU_SNIES_PRGMACADEMICO)
    m = m.merge(pro[["ESTU_CONSECUTIVO", "snies"]].rename(columns={"ESTU_CONSECUTIVO": "pro"}), on="pro")
    m = m.merge(sn, on="snies", how="left")
    bad = m.area_conocimiento.isna() | m.area_conocimiento.map(norm).eq("SIN INFORMACION")
    count("Excluded: knowledge area unavailable", bad.sum())
    m = m[~bad].copy()
    count("Analytic sample", len(m))
    count("Check: rows if repeated records are kept (version 1)", m.pro.map(multiplicity).sum(),
          "version 1 file had 126,366")
    count("Analytic sample: men", (m.gender == "Men").sum())
    count("Analytic sample: women", (m.gender == "Women").sum())

    stem = ["INGENIERIA, ARQUITECTURA, URBANISMO Y AFINES", "MATEMATICAS Y CIENCIAS NATURALES",
            "AGRONOMIA, VETERINARIA Y AFINES", "CIENCIAS DE LA SALUD"]
    m["STEM_AREA"] = m.area_conocimiento.map(norm).isin(stem).astype(int)
    m[["gender", "nse_model", "sb11_period", "math_q", "science_q", "language_q", "STEM_AREA",
       "area_conocimiento"]].astype(str).assign(STEM_AREA=m.STEM_AREA.values).sample(frac=1, random_state=1).to_csv(
        os.path.join(ROOT, "01_Data", "analytic_model_field_data_dedup.csv"), index=False)
    # identifiers for 09_extended_sensitivity (restricted: never commit or share)
    os.makedirs(os.path.join(ROOT, "01_Data", "restricted"), exist_ok=True)
    m[["pro", "sb11", "gender", "nse_model", "sb11_period", "math_q", "science_q", "language_q",
       "area_conocimiento"]].astype(str).to_csv(
        os.path.join(ROOT, "01_Data", "restricted", "linked_ids.csv"), index=False)
    K = ["gender", "math_q", "science_q", "language_q", "sb11_period"]
    s11["linked"] = s11.ESTU_CONSECUTIVO.isin(set(m.sb11)).astype(int)
    s11.groupby(K, observed=True).agg(N_pop=("linked", "size"), n_linked=("linked", "sum")).reset_index().to_csv(
        os.path.join(ROOT, "01_Data", "selection_cell_counts_dedup.csv"), index=False)
    out = os.path.join(ROOT, "03_Results", "Tables", "revision")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(flow).to_csv(os.path.join(out, "sample_flow.csv"), index=False)


if __name__ == "__main__":
    main()
