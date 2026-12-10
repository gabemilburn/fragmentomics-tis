"""Specimen tables: id, patient, label and the FinaleDB run (entry) or source rows each benchmark draws from."""
import json
import re

import numpy as np
import pandas as pd
from p1 import data as p1data
from p2 import cohorts as p2cohorts
from p2.meta import RAW

from .config import path


def finaledb() -> pd.DataFrame:
    return p2cohorts.manifest()


def cristiano() -> pd.DataFrame:
    """ARTEMIS tissue-of-origin specimens with a FinaleDB run; the deepest run per specimen (Phase II rule)."""
    m = finaledb()
    runs = m.sort_values("frags_hg19", ascending=False).drop_duplicates("pgdx")
    cols = ["pgdx", "entry", "study", "url", "bytes_hg19", "frags_hg19"]
    return p1data.patient_map().merge(runs[cols], left_on="id", right_on="pgdx").drop(columns=["pgdx", "source"])


def bie() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bie cancer specimens (TEANA release): 96-column matrix and specimens with the released test flag."""
    d = path("bie")
    x = pd.read_csv(d / "Bie.matrix", sep="\t", index_col="sid")
    meta = pd.read_csv(d / "Bie.metadata", sep="\t", index_col="sid")
    test = set((d / "Bie.testing.list").read_text().split())
    x = x[x.pop("Type") == "cancer"]
    s = pd.DataFrame({"id": x.index, "patient": x.index, "label": meta.loc[x.index, "Group"].to_numpy(),
                      "stage": meta.loc[x.index, "stage"].to_numpy(), "test": x.index.isin(test)})
    return x, s


ULP = re.compile(r"^(?P<patient>(MBC|CRPC)_\d+)(?:_(?P<draw>\d+)|\.(?P<kind>ctDNA(?:_T2)?))?$")
LABEL = {"Breast cancer": "Breast", "Prostate cancer": "Prostate"}
SUPP_TYPE = {"MBC": "Breast", "CRPC": "Prostate"}


def adalsteinsson_runs() -> pd.DataFrame:
    """Every FinaleDB Adalsteinsson run joined to its SRA run (dbGaP subject, library) and the paper's per-sample table
    (Supplementary Data 1: patient, QC status, ichorCNA tumour fraction, first time point). Every join is verified."""
    src = path("adalsteinsson")
    raw = [json.loads(line) for line in open(RAW)]
    srr = {f"EE{r['id']}": r["altId"]["SRA"] for r in raw if r["publication"]["id"] == 9}
    m = finaledb().query("study == 'Adalsteinsson2017'").assign(srr=lambda d: d.entry.map(srr))
    sra = pd.read_csv(src / "runinfo_PRJNA396639.csv").set_index("Run")
    supp = pd.read_excel(src / "supp/41467_2017_965_MOESM3_ESM.xlsx").set_index("sample_id")
    r = m.join(sra[["SampleName", "Subject_ID", "LibraryName", "Model"]], on="srr")
    assert (r.SampleName == r.sample_name).all(), "FinaleDB and SRA sample names disagree"
    name = r.sample_name.str.extract(ULP)
    assert name.patient.notna().all(), "unparsed sample names"
    r = r.join(supp, on="sample_name")
    r["patient"] = r.patient_id.fillna(name.patient)
    assert (r.patient == name.patient).all(), "Supplementary Data 1 patient disagrees with the sample name"
    assert (r.groupby("patient").Subject_ID.nunique() == 1).all() and (r.groupby("Subject_ID").patient.nunique() == 1).all()
    r["label"] = r.disease.map(LABEL)
    assert (r.cancer_type.isna() | (r.cancer_type.map(SUPP_TYPE) == r.label)).all()
    draw = name.draw.astype(float).fillna(name.kind.map({"ctDNA": 0.5, "ctDNA_T2": 1000.0})).fillna(0.0)
    out = pd.DataFrame({
        "entry": r.entry, "srr": r.srr, "sample": r.sample_name, "patient": r.patient, "subject": r.Subject_ID,
        "label": r.label, "library": np.where(r.LibraryName.str.endswith("_ULP"), "ULP", "deepWGS"),
        "status": r.Status, "tumor_fraction": r.tumor_fraction, "ulp_wgs_coverage": r.ulp_wgs_coverage,
        "first_time_point": r["First.time.point"].eq(1), "draw_order": draw, "instrument": r.Model,
        "readlen": r.readlen, "frags_hg19": r.frags_hg19, "bytes_hg19": r.bytes_hg19, "url": r.url, "study": r.study})
    return out.assign(primary=_primary(out)).sort_values(["label", "patient", "draw_order"]).reset_index(drop=True)


def _primary(runs: pd.DataFrame) -> pd.Series:
    """One prespecified ULP draw per patient: the paper's first time point, else the lowest draw index."""
    ulp = runs[runs.library == "ULP"].sort_values(["first_time_point", "draw_order", "entry"],
                                                  ascending=[False, True, True])
    return runs.entry.isin(ulp.drop_duplicates("patient").entry)


def adalsteinsson() -> pd.DataFrame:
    r = adalsteinsson_runs()
    return r[r.primary].rename(columns={"sample": "id"}).reset_index(drop=True)
