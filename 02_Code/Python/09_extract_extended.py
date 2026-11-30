"""
Collect, for the linked students only, the extra variables used in the extended
sensitivity analyses: continuous scores (standardised within each Saber 11
administration over all examinees), school ownership, calendar, department,
age at Saber 11, school and higher-education institution (as arbitrary integers).

Requires the raw files and 01_Data/restricted/linked_ids.csv (00_sample_flow.py).
Writes 01_Data/restricted/extended.csv. The restricted folder is git-ignored:
institution and school codes could help re-identify students.
"""
import importlib.util, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("flow", os.path.join(HERE, "00_sample_flow.py"))
flow = importlib.util.module_from_spec(spec); spec.loader.exec_module(flow)
OUT = os.path.join(flow.ROOT, "01_Data", "restricted")
SCORES = {"math_z": "PUNT_MATEMATICAS", "science_z": "PUNT_C_NATURALES", "language_z": "PUNT_LECTURA_CRITICA"}
SCHOOL = ["COLE_NATURALEZA", "COLE_CALENDARIO", "COLE_DEPTO_UBICACION", "COLE_COD_DANE_ESTABLECIMIENTO",
          "ESTU_FECHANACIMIENTO"]


def one(per, fn, ids):
    d = flow.read(os.path.join(flow.RAW, "dataSaber11", fn), ["ESTU_CONSECUTIVO"] + list(SCORES.values()) + SCHOOL)
    for z, c in SCORES.items():
        x = pd.to_numeric(d[c].str.replace(",", ".", regex=False), errors="coerce")
        d[z] = ((x - x.mean()) / x.std()).astype("float32")
    d = d[d.ESTU_CONSECUTIVO.isin(ids)].drop(columns=list(SCORES.values()))
    year = pd.to_numeric(d.ESTU_FECHANACIMIENTO.str.extract(r"(\d{4})")[0], errors="coerce")
    d["age"] = int(per[:4]) - year
    return d.drop(columns="ESTU_FECHANACIMIENTO")


def main():
    L = pd.read_csv(os.path.join(OUT, "linked_ids.csv"), dtype=str)
    ids = set(L.sb11)
    s = pd.concat([flow.cached("x_" + p, lambda: one(p, f, ids)) for p, f in flow.FILES.items()])
    s = s.drop_duplicates("ESTU_CONSECUTIVO")

    def load_inst():
        return pd.concat([flow.read(os.path.join(flow.RAW, "dataSaberPro", f"SaberPro_Genericas_{p}.TXT"),
                                    ["ESTU_CONSECUTIVO", "INST_COD_INSTITUCION", "INST_ORIGEN"])
                          for p in ("20221", "20222")]).drop_duplicates("ESTU_CONSECUTIVO")

    inst = flow.cached("inst", load_inst)
    d = L.merge(s, left_on="sb11", right_on="ESTU_CONSECUTIVO", how="left")
    d = d.merge(inst.rename(columns={"ESTU_CONSECUTIVO": "pro"}), on="pro", how="left")
    d["school"] = pd.factorize(d.COLE_COD_DANE_ESTABLECIMIENTO)[0]
    d["institution"] = pd.factorize(d.INST_COD_INSTITUCION)[0]
    d = d.rename(columns={"COLE_NATURALEZA": "school_type", "COLE_CALENDARIO": "calendar",
                          "COLE_DEPTO_UBICACION": "department", "INST_ORIGEN": "institution_origin"})
    keep = ["gender", "nse_model", "sb11_period", "math_q", "science_q", "language_q", "area_conocimiento",
            "math_z", "science_z", "language_z", "school_type", "calendar", "department", "age",
            "school", "institution", "institution_origin"]
    d[keep].sample(frac=1, random_state=2).to_csv(os.path.join(OUT, "extended.csv"), index=False)
    print(len(d), d[keep].isna().sum().to_dict())
    print(d.school_type.value_counts(dropna=False).to_dict(), d.institution.nunique(), d.school.nunique())
    print(d.age.describe().to_dict())


if __name__ == "__main__":
    main()
