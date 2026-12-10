import numpy as np
import pandas as pd
import pytest

from p4 import cohorts, data, features, pfn, thin


def test_thinning_sample_is_uniform_exact_and_reproducible():
    idx = thin.rows_to_keep(10_000, 777, 1, "EE87786")
    assert len(np.unique(idx)) == 777 and (np.diff(idx) > 0).all()
    assert (thin.rows_to_keep(10_000, 777, 1, "EE87786") == idx).all()
    assert not np.array_equal(thin.rows_to_keep(10_000, 777, 2, "EE87786"), idx)
    assert (thin.rows_to_keep(500, 777, 1, "EE1") == np.arange(500)).all()
    hits = sum(np.bincount(thin.rows_to_keep(100, 10, s, "EE1"), minlength=100) for s in range(2000))
    assert hits.min() > 120 and hits.max() < 280          # each row kept with p = 0.1 (mean 200 of 2000)


def test_batch_slicing_partitions_the_sample():
    idx = thin.rows_to_keep(10_000, 777, 3, "EE5")
    got = np.concatenate([thin.in_batch(idx, o, 1234) + o for o in range(0, 10_000, 1234)])
    assert (got == idx).all()


def test_context_blocks_are_stratified_and_cover_all_rows():
    y = np.repeat(np.arange(7), [54, 34, 28, 27, 27, 27, 25])
    b = pfn.blocks(y, 200)
    assert sorted(np.concatenate(b)) == list(range(len(y))) and len(b) == 2
    assert max(len(i) for i in b) <= 200
    counts = np.array([np.bincount(y[i], minlength=7) for i in b])
    assert (np.abs(counts[0] - counts[1]) <= 1).all()
    assert len(pfn.blocks(y[:150], 200)) == 1


def test_permutations_identity_first_and_exhaustive_for_small_k():
    p = pfn.permutations(2, 32, 0)
    assert p.tolist() == [[0, 1], [1, 0]]
    p = pfn.permutations(7, 32, 0)
    assert p.shape == (32, 7) and p[0].tolist() == list(range(7))


@pytest.mark.parametrize("entry", ["EE87786", "EE88323"])
def test_b2_reproduces_phase2_at_full_depth(entry):
    from p2 import assemble
    from p2.config import ROOT
    ref = pd.concat([pd.read_parquet(ROOT / "features/b1_ref54.parquet"),
                     pd.read_parquet(ROOT / "features/b2_epi.parquet")], axis=1)
    x = features.b2(assemble.load(entry))
    assert np.allclose(x.to_numpy(), ref.loc[entry, list(features.columns())].to_numpy(), rtol=0, atol=1e-12)


def test_sparse_bins_become_missing():
    from p2 import assemble
    a = assemble.load("EE87786")
    a["delfi"][::10] = 0
    x = features.b2(a)
    cov, ratio = x.filter(regex="^cov_").isna().to_numpy(), x.filter(regex="^ratio_").isna().to_numpy()
    assert 0 < cov.sum() <= 54 and (cov == ratio).all()
    assert x.filter(regex="^zscore_").notna().all() and x.iloc[985:].notna().all()


def test_cristiano_splits_are_phase1_partitions():
    s = data.load("cristiano_full").splits
    p1 = pd.read_csv(data.P1_SPLITS)
    m = s.merge(p1, on=["id", "repeat", "fold"], suffixes=("", "_p1"))
    assert len(m) == len(s) and (m.split == m.split_p1).all()


def test_adalsteinsson_one_primary_ulp_draw_per_patient():
    r = cohorts.adalsteinsson_runs()
    p = r[r.primary]
    assert p.patient.is_unique and set(p.patient) == set(r.patient) and (p.library == "ULP").all()
    flagged = r[r.first_time_point & (r.library == "ULP")].patient
    assert flagged.is_unique and set(flagged) <= set(p[p.first_time_point].patient)
