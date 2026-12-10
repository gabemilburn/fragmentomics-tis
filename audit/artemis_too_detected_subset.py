"""Rebuild the ARTEMIS-DELFI tissue-of-origin evaluation subset of Annapragada et al. 2024 (Table 2, n = 211).

Python port of artemis2024/code/Table2.Rmd:
  1. Detection model ARTEMIS_single_DELFI_SSLs_Ensemble, out-of-fold scores on the 423-sample Cristiano cohort.
     Threshold = pROC coords(): lowest threshold with specificity >= 0.90; a cancer is "detected" if score > threshold.
  2. TOO set = detected cancers  OR  the baseline sample of each of the 19 lung-monitoring patients
     (these are not in the detection cohort, so they are added WITHOUT any detection gate).
  3. TOO scores: model ARTEMIS_DELFI_raw_Ensemble (LOO) from Cristiano_TOO/Results/Cross_Validation_scores.csv.

Note: the R code dedupes lung-monitoring patients after dplyr::right_join, whose row order follows meta2.csv. A pandas
right merge follows dynamics.csv instead and picks a day-259 post-treatment draw for CGPLLU271 (PGDX17778P10, not in the
TOO matrix), giving n = 210. Emulating dplyr's order picks the baseline PGDX17778P6 and gives n = 211, matching Table 2.

Usage (from the repo root):  ../.venv/bin/python -I audit/artemis_too_detected_subset.py
Writes audit/artemis_too_detected_subset.csv (one row per TOO-matrix sample, 226 rows).
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("/home/ubuntu/fragmentomics/data/artemis2024/data")
OUT = Path(__file__).resolve().parent / "artemis_too_detected_subset.csv"
IDMAP = Path(__file__).resolve().parent / "cristiano_id_map.csv"
# The audit crosswalk covers only the 423 DELFI patients; the Phase II manifest also maps the lung-monitoring draws.
P2_MANIFEST = Path(__file__).resolve().parent.parent / "phase2/metadata/manifest.csv"
CLASSES = ["Breast", "Cholangiocarcinoma", "Colorectal", "Gastric", "Lung", "Ovarian", "Pancreatic"]
SPEC = 0.90


def proc_threshold(controls: np.ndarray, cases: np.ndarray, spec: float) -> float:
    """pROC roc(levels=c(control, case)) + coords() + first threshold with specificity >= spec (direction '<')."""
    assert np.median(cases) > np.median(controls), "pROC would pick direction '>'"
    u = np.unique(np.concatenate([controls, cases]))
    thr = np.concatenate([[-np.inf], (u[:-1] + u[1:]) / 2, [np.inf]])
    sp = np.array([(controls < t).mean() for t in thr])
    return float(thr[np.argmax(sp >= spec)])


def lung_monitoring_baselines() -> pd.DataFrame:
    """right_join(meta2, dynamics, by Patient Timepoint = Timepoint ID) in dplyr row order, then first row per Patient."""
    meta = pd.read_csv(DATA / "Lung_Monitoring/meta2.csv").reset_index()
    dyn = pd.read_csv(DATA / "Lung_Monitoring/dynamics.csv").drop(columns=["Patient"]).reset_index()
    j = meta.merge(dyn, left_on="Patient Timepoint", right_on="Timepoint ID", how="inner", suffixes=("_m", "_d"))
    unmatched = dyn[~dyn["Timepoint ID"].isin(meta["Patient Timepoint"])]
    assert unmatched.empty, "unmatched dynamics rows would enter with Patient = NA"
    j = j.sort_values(["index_m", "index_d"])
    return j[~j["Patient"].duplicated()][["Patient", "sample", "Patient Timepoint", "Timepoint Significance"]]


def main() -> None:
    det = pd.read_csv(DATA / "Cristiano_Detection/Results/Cross_Validation_scores.csv")
    det = det[det.model == "ARTEMIS_single_DELFI_SSLs_Ensemble"]
    assert len(det) == 423 and det.id.is_unique
    t = proc_threshold(det.loc[det.type == "healthy", "score"].values, det.loc[det.type == "cancer", "score"].values, SPEC)
    detected = set(det.loc[(det.type == "cancer") & (det.score > t), "id"])
    fp = int(((det.type == "healthy") & (det.score > t)).sum())
    print(f"threshold {t:.6f}: {len(detected)}/208 cancers detected, {fp}/215 healthy above threshold "
          f"(specificity {1 - fp / 215:.3f})")

    lm = lung_monitoring_baselines()
    assert len(lm) == 19

    too = pd.read_csv(DATA / "Cristiano_TOO/Results/Cross_Validation_scores.csv")
    too = too[too.model == "ARTEMIS_DELFI_raw_Ensemble"].reset_index(drop=True)
    assert len(too) == 226 and too.id.is_unique

    P = too[CLASSES].to_numpy()
    order = np.argsort(-P, axis=1)
    top1 = np.array(CLASSES)[order[:, 0]]
    top2 = np.array(CLASSES)[order[:, 1]]
    assert (top1 == too.pred.to_numpy()).all()

    out = pd.DataFrame({
        "id": too.id,
        "tumor_type": too.Tumor_Type,
        "detection_score": too.id.map(det.set_index("id").score),
        "in_detection_cohort": too.id.isin(det.id),
        "detected_90spec": too.id.isin(detected),
        "lung_monitoring_baseline": too.id.isin(lm["sample"]),
    })
    out["in_published_subset"] = out.detected_90spec | out.lung_monitoring_baseline
    out["published_pred"] = top1
    out["published_pred2"] = top2
    out["published_top1_correct"] = out.tumor_type == top1
    out["published_top2_correct"] = out.published_top1_correct | (out.tumor_type == top2)

    # One PGDX can have two FinaleDB runs (CGPLPA95: EE88323, EE88324); keep both, ';'-joined.
    idmap = pd.read_csv(IDMAP).groupby("PGDX").agg(Patient=("Patient", "first"), EE=("EE", lambda s: ";".join(s.dropna())))
    out["patient"] = out.id.map(idmap["Patient"]).fillna(out.id.map(lm.set_index("sample")["Patient"]))
    p2 = pd.read_csv(P2_MANIFEST)
    p2ee = p2[p2.in_artemis_too].groupby("pgdx").entry.agg(lambda s: ";".join(sorted(s)))
    out["finaledb_ee"] = out.id.map(idmap["EE"]).fillna(out.id.map(p2ee))  # blank = not in FinaleDB
    out.to_csv(OUT, index=False)

    s = out[out.in_published_subset]
    print(f"subset n = {len(s)} ({s.detected_90spec.sum()} detected + {s.lung_monitoring_baseline.sum()} lung monitoring)")
    print(f"published top-1 {s.published_top1_correct.sum()}/{len(s)} = {s.published_top1_correct.mean():.1%}, "
          f"top-2 {s.published_top2_correct.sum()}/{len(s)} = {s.published_top2_correct.mean():.1%}")
    print(s.groupby("tumor_type").agg(n=("id", "size"), top1=("published_top1_correct", "sum"),
                                      top2=("published_top2_correct", "sum")).to_string())
    print("excluded:", out.loc[~out.in_published_subset, "tumor_type"].value_counts().to_dict())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
