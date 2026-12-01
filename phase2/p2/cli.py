"""Stages: meta | cohorts | reference | extract | assemble | validate (run from phase2/)."""
import argparse

import pandas as pd

from . import assemble, cohorts, meta, pipeline, reference

PILOT = "metadata/pilot.csv"


def pilot_entries(m: pd.DataFrame) -> pd.DataFrame:
    """One ARTEMIS-TOO specimen per cancer class (alternating shallowest/deepest) plus 3 DELFI healthy controls."""
    c = m[m.in_artemis_too & m.pgdx.str.endswith(("P", "P1"))].sort_values("frags_hg19")
    picks = [g.iloc[0 if i % 2 else -1] for i, (_, g) in enumerate(c.groupby("label"))]
    h = m[m.in_delfi423 & (m.label == "Healthy")].sort_values("frags_hg19")
    return pd.DataFrame(picks + [h.iloc[0], h.iloc[len(h) // 2], h.iloc[-1]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["meta", "cohorts", "reference", "extract", "assemble", "validate", "classify"])
    ap.add_argument("--set", default="selected", help="pilot | selected | study name | comma-separated entries")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--keep", action="store_true", help="keep fragment files after extraction")
    a = ap.parse_args()
    match a.stage:
        case "meta":
            meta.build()
        case "cohorts":
            for k, v in cohorts.tables(cohorts.build()).items():
                v.to_csv(f"metadata/{k}.csv")
                print(k, v.to_string(), sep="\n")
        case "reference":
            reference.build_genome()
            reference.write_manifest()
        case "extract":
            m = cohorts.manifest()
            rows = (pilot_entries(m) if a.set == "pilot" else m[m.selected] if a.set == "selected"
                    else m[m.entry.isin(a.set.split(","))] if a.set.startswith("EE") else m[m.selected & (m.study == a.set)])
            if a.set == "pilot":
                rows.to_csv(PILOT, index=False)
            pipeline.run(rows.head(a.limit) if a.limit else rows, workers=a.workers, keep=a.keep or None)
        case "assemble":
            m = cohorts.manifest()
            entries = [e for e in m[m.selected].entry if pipeline.done(e)]
            print(f"assembling {len(entries)} cached samples")
            assemble.build_all(entries, workers=a.workers or 8)
            assemble.derive()
            m.set_index("entry").loc[entries].to_csv("features/rows.csv")
        case "validate":
            from . import validate
            print(validate.compare().T.to_string())
        case "classify":
            from . import validate
            summ, diff = validate.classification()
            print(summ.to_string(), diff.to_string(), sep="\n")
            for g in ("cov", "ratio", "zscore"):                       # per-group TabPFN diagnostic
                summ, diff = validate.classification(models=("tabpfn",), groups=(g,), tag=f"_{g}")
                print(g, summ.to_string(), diff.to_string(), sep="\n")


if __name__ == "__main__":
    main()
