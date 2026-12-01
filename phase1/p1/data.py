"""Dataset loading, feature manifest, patient mapping and integrity checks."""
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

RATIONALE = {
    "cov": "GC-corrected short+long fragment counts in 5 Mb bins; computable from fragment coordinates given matching bins, GC model and masks",
    "ratio": "short/long fragment ratio in 5 Mb bins; computable from fragment coordinates and lengths",
    "zscore": "chromosome-arm coverage z-scores; coordinates plus a healthy reference panel for normalisation",
    "states": "GC-corrected coverage in 1 Mb bins chosen by external chromatin-state annotation (05_epi_pipeline); inferred regional summary, not sample-specific epigenetic measurement",
    "histone": "GC-corrected coverage in 1 Mb bins chosen by external GM12878 histone-mark annotation (05_epi_pipeline); inferred regional summary",
    "repeat": "ARTEMIS repeat k-mer family counts; require read sequence, not recoverable from deidentified fragment coordinates",
}


@cache
def config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def path(key: str) -> Path:
    cfg = config()["paths"]
    p = Path(cfg[key])
    if p.is_absolute():
        return p
    base = ROOT if key in ("id_map", "out") else Path(cfg["artemis"])
    return (base / p).resolve()


def out(*parts: str) -> Path:
    p = path("out").joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@cache
def raw_matrix() -> pd.DataFrame:
    return pd.read_csv(path("matrix"), index_col=0)


def repeat_families() -> pd.DataFrame:
    """Repeat k-mer families used by ARTEMIS (Expected.csv, total_kmers > 1000) with the R script's family rules."""
    e = pd.read_csv(path("kmer_expected"), index_col=0)
    e = e[e.total_kmers > 1000].copy()
    fam = e.feature.str.split("#").str[1].str.split("_").str[0].fillna("Satellite")
    rna_dna = {"rRNA", "snRNA", "scRNA", "tRNA", "srpRNA", "DNA", "DNA?", "RC", "Retroposon"}
    e["family"] = fam.where(~fam.isin(rna_dna), "RNA/DNA Elements")
    return e[["feature", "family"]]


def feature_manifest() -> pd.DataFrame:
    cfg = config()
    cols = raw_matrix().columns.drop([cfg["id"], cfg["target"]])
    fam = repeat_families().set_index("feature").family
    modality = pd.Series(pd.NA, index=cols, dtype="object")
    for prefix in ("cov", "ratio", "zscore", "states"):
        modality[cols.str.startswith(prefix + "_")] = prefix
    modality[cols.str.match(r"^(H3K|H4K)\d")] = "histone"
    modality[cols.isin(fam.index)] = "repeat"
    if modality.isna().any():
        raise ValueError(f"unassigned feature columns: {list(cols[modality.isna()])}")
    m = pd.DataFrame({"column": cols, "modality": modality.values})
    m["repeat_family"] = m.column.map(fam)
    for name, mods in cfg["feature_sets"].items():
        m[name] = m.modality.isin(mods)
    m["minimal_group"] = next(iter(cfg["feature_sets"]))
    for name in reversed(list(cfg["feature_sets"])):
        m.loc[m[name], "minimal_group"] = name
    m["rationale"] = m.modality.map(RATIONALE)
    return m


def feature_columns(feature_set: str) -> list[str]:
    m = feature_manifest()
    return m.column[m[feature_set]].tolist()


def patient_map() -> pd.DataFrame:
    """Specimen -> biological patient. Cristiano specimens via DELFI sample_reference; lung-monitoring via ARTEMIS dynamics."""
    cfg = config()
    d = raw_matrix()[[cfg["id"], cfg["target"]]]
    ref = pd.read_csv(path("delfi_reference"))[["Patient", "WGS ID", "Patient Type"]]
    ref.columns = ["patient", "id", "source_label"]
    ref["source"] = "delfi_sample_reference"
    lung = pd.read_csv(path("lung_monitoring"))[["sample", "Patient"]].rename(columns={"sample": "id", "Patient": "patient"})
    lung["source_label"] = "Lung Cancer"
    lung["source"] = "artemis_lung_monitoring"
    links = pd.concat([ref, lung[~lung.id.isin(ref.id)]], ignore_index=True)
    if links.id.duplicated().any():
        raise ValueError(f"specimen linked twice: {links.id[links.id.duplicated()].tolist()}")
    pm = d.merge(links, on="id", how="left", validate="one_to_one")
    if pm.patient.isna().any():
        raise ValueError(f"unresolved specimens: {pm.id[pm.patient.isna()].tolist()}")
    label_ok = pm.source_label.str.split().str[0].str.lower() == pm[cfg["target"]].str.lower()
    if not label_ok.all():
        raise ValueError(f"label disagreement: {pm[~label_ok].to_dict('records')}")
    if pm.groupby("patient")[cfg["target"]].nunique().max() > 1:
        raise ValueError("inconsistent labels within patient")
    return pm.rename(columns={cfg["target"]: "label"})[["id", "patient", "label", "source"]]


def cross_check_id_map(pm: pd.DataFrame) -> pd.DataFrame:
    """Agreement of the patient map with the audit crosswalk (FinaleDB-derived)."""
    audit = pd.read_csv(path("id_map"))[["PGDX", "Patient"]].drop_duplicates()
    x = pm.merge(audit, left_on="id", right_on="PGDX", how="left")
    return x[x.Patient.notna() & (x.Patient != x.patient)]


def load(feature_set: str = "B3") -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return X (float64), y (int codes in config class order) and the specimen table (id, patient, label)."""
    cfg = config()
    d = raw_matrix()
    pm = patient_map()
    X = d[feature_columns(feature_set)].to_numpy(np.float64)
    y = pd.Categorical(d[cfg["target"]], categories=cfg["classes"]).codes.astype(int)
    assert (pm.id.to_numpy() == d[cfg["id"]].to_numpy()).all()
    return X, y, pm


def audit() -> dict:
    cfg = config()
    d = raw_matrix()
    m = feature_manifest()
    X = d[m.column].to_numpy()
    pm = patient_map()
    sizes = m.groupby("modality").size().to_dict()
    nest = [set(feature_columns(a)) < set(feature_columns(b)) for a, b in zip(cfg["feature_sets"], list(cfg["feature_sets"])[1:])]
    report = {
        "n_specimens": len(d),
        "n_patients": pm.patient.nunique(),
        "max_specimens_per_patient": int(pm.patient.value_counts().max()),
        "unique_ids": bool(d[cfg["id"]].is_unique),
        "n_features": int(m.shape[0]),
        "all_numeric_finite": bool(np.issubdtype(X.dtype, np.number) and np.isfinite(X).all()),
        "constant_columns": int((d[m.column].nunique() == 1).sum()),
        "class_counts": d[cfg["target"]].value_counts().to_dict(),
        "modality_counts": sizes,
        "feature_set_sizes": {k: int(m[k].sum()) for k in cfg["feature_sets"]},
        "nested": all(nest),
        "patient_sources": pm.source.value_counts().to_dict(),
        "id_map_disagreements": len(cross_check_id_map(pm)),
    }
    problems = []
    if report["class_counts"] != cfg["expected_class_counts"]:
        problems.append("class counts")
    if sizes != cfg["expected_modality_counts"]:
        problems.append("modality counts")
    if not (report["unique_ids"] and report["all_numeric_finite"] and report["nested"]):
        problems.append("ids/finite/nesting")
    if report["id_map_disagreements"]:
        problems.append("patient map disagrees with audit crosswalk")
    if problems:
        raise ValueError(f"audit failed: {problems}\n{report}")
    return report
