"""Cohort manifest: harmonized labels, patient grouping, Cristiano crosswalk, selection and study x label tables."""
import re

import pandas as pd

from . import meta
from .config import cfg, out, path

STUDIES = {1: "Snyder2016", 3: "Burnham2018", 4: "Rabinowitz2019", 6: "Jiang2015", 7: "Sun2019",
           8: "Cristiano2019", 9: "Adalsteinsson2017"}
# Plasma WGS cancer cohorts with reference controls processed in this campaign; reasons for the rest.
EXCLUDED_STUDIES = {3: "urine cfDNA", 4: "prenatal (NIPT) plasma/WXS, no cancer labels",
                    9: "ULP-WGS (~0.05x), breast/prostate only, no healthy controls, serial draws"}

LABELS = {"Breast cancer": "Breast", "Colorectal cancer": "Colorectal", "Lung cancer": "Lung",
          "Ovarian cancer": "Ovarian", "Pancreatic cancer": "Pancreatic", "Gastric cancer": "Gastric",
          "Bile duct cancer": "Cholangiocarcinoma", "Duodenal cancer": "Duodenal", "Liver cancer": "Liver",
          "Bladder cancer": "Bladder", "Esophageal cancer": "Esophageal", "Head and neck cancer": "HeadNeck",
          "Kidney cancer": "Kidney", "Prostate cancer": "Prostate", "Skin cancer": "Skin",
          "Testicular cancer": "Testicular", "Uterine cancer": "Uterine", "Healthy": "Healthy",
          "Hepatitis B": "HBV", "Cirrhosis": "Cirrhosis", "Inflammatory bowel disease": "IBD",
          "Systemic lupus erythematosus": "SLE", "Liver transplant": "LiverTransplant"}
NONCANCER = {"HBV", "Cirrhosis", "IBD", "SLE", "LiverTransplant"}
ARTEMIS_TOO = "code/cfDNA_Models/Multi_Cancer_TissueOfOrigin/Cohorts/Cristiano_Train.csv"
MANIFEST = out("metadata", "manifest.csv")


def group_of(label: str) -> str:
    return "healthy" if label == "Healthy" else "noncancer" if label in NONCANCER else "cancer"


def cristiano_crosswalk() -> pd.DataFrame:
    """FinaleDB entry -> PGDX specimen and DELFI patient (audit map + ARTEMIS lung-monitoring by patient/day)."""
    idm = pd.read_csv(path("id_map"))[["EE", "PGDX", "Patient"]].dropna(subset=["EE"])
    idm.columns = ["entry", "pgdx", "patient"]
    runs = meta.runs().query("pub_id == 8")
    dyn = pd.read_csv(path("artemis") / "data/Lung_Monitoring/dynamics.csv")
    dyn["sample_name"] = dyn.Patient + "_D" + dyn["Days from Treatment"].map("{:g}".format)
    lung = runs.merge(dyn[["sample_name", "sample", "Patient"]], on="sample_name")
    lung = lung.rename(columns={"sample": "pgdx", "Patient": "patient"})[["entry", "pgdx", "patient"]]
    xw = pd.concat([idm.assign(xw_source="audit_id_map"), lung.assign(xw_source="dynamics_patient_day")])
    assert not xw.entry.duplicated().any()  # pgdx may repeat: CGPLPA95 has two runs of PGDX17740P
    return xw


def patient_of(row) -> str:
    name = row.sample_name
    if row.pub_id == 8 and isinstance(row.xw_patient, str):
        return row.xw_patient
    if not isinstance(name, str):
        return f"UNRESOLVED_{row.entry}"
    if row.pub_id == 8:
        return re.sub(r"(_Rep|_D-?[\d.]+)$", "", name)
    if row.pub_id == 7:
        return re.sub(r"\.rep\d+$", "", name)
    return name


def build() -> pd.DataFrame:
    r = meta.runs()
    r["study"] = r.pub_id.map(STUDIES)
    xw = cristiano_crosswalk().rename(columns={"patient": "xw_patient"})
    r = r.merge(xw, on="entry", how="left")
    r["patient"] = [f"{s}:{p}" for s, p in zip(r.study, r.apply(patient_of, axis=1))]
    r["label"] = r.disease.map(LABELS)
    unresolved_label = r.label.isna() & (r.pub_id == 8)
    r.loc[unresolved_label, "label"] = "Unknown"
    r["group"] = r.label.map(lambda x: "unknown" if x == "Unknown" or pd.isna(x) else group_of(x))
    r["timepoint"] = r.sample_name.str.extract(r"_D(-?[\d.]+)$")[0]
    r["replicate"] = r.sample_name.str.contains(r"_Rep$|\.rep\d+$", na=False)
    artemis = set(pd.read_csv(path("artemis") / ARTEMIS_TOO, usecols=["id"]).id)
    delfi = set(pd.read_csv(path("delfi_reference"))["WGS ID"])
    r["in_delfi423"] = r.pgdx.isin(delfi)
    r["in_artemis_too"] = r.pgdx.isin(artemis)
    r["exclusion"] = r.pub_id.map(EXCLUDED_STUDIES)
    r.loc[r.exclusion.isna() & r.key_hg19.isna(), "exclusion"] = "no hg19 fragment file"
    r.loc[r.exclusion.isna() & ~r.tissue.eq("blood plasma") & (r.pub_id != 8), "exclusion"] = "not plasma"
    r["selected"] = r.exclusion.isna()
    r["url"] = cfg()["finaledb"]["files"] + "/" + r.key_hg19
    r["priority"] = (r.pub_id != 8) * 4 + (~r.in_delfi423 & ~r.in_artemis_too) * 2 + r.frags_hg19.gt(2e8) * 8
    cols = ["entry", "study", "pub_id", "run_alt_id", "sample_name", "patient", "pgdx", "xw_source", "label", "group",
            "disease", "timepoint", "replicate", "in_delfi423", "in_artemis_too", "instrument", "readlen",
            "frags_hg19", "bytes_hg19", "url", "selected", "exclusion", "priority"]
    m = r[cols].sort_values(["priority", "study", "entry"]).reset_index(drop=True)
    m.to_csv(MANIFEST, index=False)
    return m


def manifest() -> pd.DataFrame:
    return pd.read_csv(MANIFEST)


def tables(m: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    m = manifest() if m is None else m
    agg = dict(runs=("entry", "size"), patients=("patient", "nunique"), GB=("bytes_hg19", lambda x: round(x.sum() / 1e9, 1)))
    by_study = m.groupby(["study", "selected"]).agg(**agg, median_frags_M=("frags_hg19", lambda x: round(x.median() / 1e6, 1)))
    sel = m[m.selected]
    label = sel.groupby(["label", "study"]).patient.nunique().unstack(fill_value=0)
    label["n_studies"] = (label > 0).sum(axis=1)
    return {"by_study": by_study, "study_x_label_patients": label,
            "study_x_label_runs": sel.groupby(["label", "study"]).size().unstack(fill_value=0)}
