import itertools

import numpy as np
import pandas as pd
import pytest

from p2 import assemble, extract
from p2.reference import chrom_offsets

KMERS = ["".join(p) for p in itertools.product("ACGT", repeat=4)]


def test_r_round_matches_r4():
    # R 4.x: round(0.125,2)=0.12 (tie->even), round(0.15,1)-style representation cases, round(27/200,2)=0.14
    gcn = np.array([1, 27, 3, 50, 0, 7])
    w = np.array([8, 200, 120, 100, 150, 9])
    assert extract.r_round_gc(gcn.astype(float), w.astype(float)).tolist() == [12, 14, 3, 50, 0, 78]


def test_bin_index_within_and_layers():
    bins = pd.DataFrame({"cidx": [0, 0, 0], "start": [1, 101, 51], "end": [100, 200, 150]})   # 1-based closed
    idx = extract.BinIndex(bins)
    assert len(idx.layers) == 2                                   # third bin overlaps both others
    off = chrom_offsets()[0]
    s = np.array([0, 0, 99, 100, 50, 60]) + off                    # 0-based half-open fragments
    e = np.array([100, 101, 101, 200, 150, 120]) + off
    hits = {i: set() for i in range(len(s))}
    for ok, b in idx.assign(s, e):
        for i, bb in zip(np.flatnonzero(ok), b):
            hits[i].add(int(bb))
    assert hits == {0: {0}, 1: set(), 2: {2}, 3: {1}, 4: {2}, 5: {2}}


def test_motif_ends_and_revcomp():
    acc = extract.Accumulator()
    acc.a["motif"][:] = 0
    acc.a["motif_invalid"][:] = 0
    seq = "CCCAGTTTTTTTTTTGGAT" + "N" * 3 + "ACGTAC"
    code = np.frombuffer(seq.encode(), np.uint8)
    from p2.reference import LUT
    code = LUT[code]
    s, e = np.array([0, 1, 20]), np.array([19, 15, 26])
    acc.motifs(0, code, s, e)
    m = acc.a["motif"].reshape(-1, 256)[0]
    got = {KMERS[i]: int(c) for i, c in enumerate(m) if c}
    # forward ends: CCCA, CCAG, (s=20 hits N); reverse ends: rc(GGAT)=ATCC, rc(TTTT)=AAAA, rc(ACGT)=ACGT
    assert got == {"CCCA": 1, "CCAG": 1, "ATCC": 1, "AAAA": 1, "ACGT": 1}
    assert acc.a["motif_invalid"].tolist() == [1, 0, 0, 0]


def test_gc_weights_drop_untargeted_strata():
    n = np.zeros((23, 101, 1000), np.uint32)
    n[0, 40, 160] = 10
    n[0, 10, 160] = 5
    t = np.full((23, 101), np.nan)
    t[0, 40] = 20
    w = assemble.gc_weights(n, t)
    assert w[0, 40] == 2 and np.isnan(w[0, 10])
    counts = np.zeros((1, 5, 101))
    counts[0, 1, 40], counts[0, 1, 10], counts[0, 2, 40] = 3, 4, 1
    rc = assemble.region_counts(counts, np.array([0]), w).iloc[0]
    assert (rc.short, rc.short_cor, rc.long, rc.long_cor, rc.dropped_gc) == (3, 6, 1, 2, 4)


@pytest.mark.parametrize("width,cls", [(99, 0), (100, 1), (150, 1), (151, 2), (220, 2), (221, 3), (250, 3), (251, 4)])
def test_length_class_endpoints(width, cls):
    assert extract.WIDTH_CLASS[width] == cls
