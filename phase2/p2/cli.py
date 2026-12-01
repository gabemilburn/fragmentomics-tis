"""Stages: meta | cohorts | reference | extract | assemble | validate (run from phase2/)."""
import argparse

import pandas as pd

from . import cohorts, meta, pipeline, reference

PILOT = "metadata/pilot.csv"


def pilot_entries(m: pd.DataFrame) -> pd.DataFrame:
    """One ARTEMIS-TOO specimen per cancer class (alternating shallowest/deepest) plus 3 DELFI healthy controls."""
    c = m[m.in_artemis_too & m.pgdx.str.endswith(("P", "P1"))].sort_values("frags_hg19")
    picks = [g.iloc[0 if i % 2 else -1] for i, (_, g) in enumerate(c.groupby("label"))]
    h = m[m.in_delfi423 & (m.label == "Healthy")].sort_values("frags_hg19")
    return pd.DataFrame(picks + [h.iloc[0], h.iloc[len(h) // 2], h.iloc[-1]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["meta", "cohorts", "reference", "extract"])
    ap.add_argument("--set", default="selected", help="pilot | selected | study name")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--keep", action="store_true", help="keep fragment files after extraction")
    a = ap.parse_args()
    match a.stage:
        case "meta":
            meta.build()
        case "cohorts":
            for k, v in cohorts.tables(cohorts.build()).items():
                print(k, v.to_string(), sep="\n")
        case "reference":
            reference.build_genome()
            reference.write_manifest()
        case "extract":
            m = cohorts.manifest()
            rows = (pilot_entries(m) if a.set == "pilot" else m[m.selected] if a.set == "selected"
                    else m[m.selected & (m.study == a.set)])
            if a.set == "pilot":
                rows.to_csv(PILOT, index=False)
            pipeline.run(rows.head(a.limit) if a.limit else rows, workers=a.workers, keep=a.keep or None)


if __name__ == "__main__":
    main()
