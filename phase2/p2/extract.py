"""Per-sample extraction: one streaming pass over a FinaleDB fragment file -> sufficient statistics.

Input rows: chrom (no 'chr'), start (0-based), end (exclusive), mapq, strand. A fragment is 0-based [s, e), width e - s.
Retained fragments: chrom in chr1-22,X; mapq >= 30; width <= 999 (PlasmaTools.lucas 01-bed_to_granges.r).

Cached arrays (uint32 counts unless noted):
  n_cgw     [chrom 23, gc 101, width 1000]  retained fragments by chromosome x GC% x width (GC weights, length hist)
  delfi     [532 bins, 5 length classes, 101 gc]  fragments *within* each 5 Mb bin (binFrags foverlaps type="within")
  epi       [559 bins, 5, 101]                    same for ARTEMIS epigenetic 1 Mb bins (bins may overlap)
  motif     [6087 fine bins, 256]   reference 4-mer at each 5' end; forward end G[s:s+4] binned at s,
                                    reverse end revcomp(G[e-4:e]) binned at e-1
  motif_invalid [2 ends, 2 reasons]  (non-ACGT base, out of chromosome bounds)
  mapq_hist [256] int64 (all rows on chr1-22,X before the mapq filter), contig_counts (all contigs)
"""
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pcsv

from . import reference as ref
from .config import cfg

VERSION = "1"
NCHR = len(ref.CHROMS)
F = cfg()["filters"]
MAXW = F["max_width"]
NGC = cfg()["gc_strata"]
LCLASS = list(cfg()["length_classes"].values())
WIDTH_CLASS = np.full(MAXW + 1, -1, np.int8)
for i, (lo, hi) in enumerate(LCLASS):
    WIDTH_CLASS[lo:hi + 1] = i
NLC = len(LCLASS)
K = cfg()["motif_k"]
POW = 4 ** np.arange(K - 1, -1, -1)


def config_hash() -> str:
    c = cfg()
    keys = {k: c[k] for k in ("assembly", "filters", "length_classes", "gc_strata", "motif_k", "motif_bin")}
    assets = json.load(open(ref.out("config", "asset_manifest.json")))
    keys["assets"] = {k: v["md5"] for k, v in assets.items() if isinstance(v, dict)}
    keys["version"] = VERSION
    return hashlib.sha1(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:12]


def r_round_gc(gcn: np.ndarray, w: np.ndarray) -> np.ndarray:
    """GC% index matching R >= 4.0 round(gc_count / width, 2) on doubles (nearest candidate, ties to even)."""
    x = gcn / w
    x10 = x * 100
    lo, hi = np.floor(x10), np.ceil(x10)
    du, dd = hi / 100 - x, x - lo / 100
    up = (du < dd) | ((du == dd) & (lo % 2 == 1))
    return np.where(up, hi, lo).astype(np.int64)


class BinIndex:
    """Assign fragments to bins they lie entirely within; overlapping bins are split into non-overlapping layers."""

    def __init__(self, bins):
        off = ref.chrom_offsets()
        gs = off[bins.cidx.to_numpy()] + bins.start.to_numpy() - 1    # 1-based closed -> 0-based half-open
        ge = off[bins.cidx.to_numpy()] + bins.end.to_numpy()
        order = np.argsort(gs, kind="stable")
        layers, ends = [], []
        for i in order:
            for li, last in enumerate(ends):
                if gs[i] >= last:
                    layers[li].append(i); ends[li] = ge[i]
                    break
            else:
                layers.append([i]); ends.append(ge[i])
        self.layers = [(gs[l], ge[l], np.array(l)) for l in map(np.array, layers)]

    def assign(self, s: np.ndarray, e: np.ndarray):
        """Yield (fragment mask, bin index) per layer for global coordinates [s, e)."""
        for gs, ge, idx in self.layers:
            i = np.searchsorted(gs, s, side="right") - 1
            ok = (i >= 0) & (e <= ge[np.maximum(i, 0)])
            yield ok, idx[i[ok]]


class Accumulator:
    def __init__(self):
        self.delfi_index, self.epi_index = BinIndex(ref.delfi_bins()), BinIndex(ref.epi_bins())
        self.n_delfi, self.n_epi = len(ref.delfi_bins()), len(ref.epi_bins())
        self.mb_off, self.n_mb = ref.motif_bins()
        self.off = ref.chrom_offsets()
        self.a = {"n_cgw": np.zeros(NCHR * NGC * (MAXW + 1), np.int64),
                  "delfi": np.zeros(self.n_delfi * NLC * NGC, np.int64),
                  "epi": np.zeros(self.n_epi * NLC * NGC, np.int64),
                  "motif": np.zeros(self.n_mb * 256, np.int64),
                  "motif_invalid": np.zeros(4, np.int64), "mapq_hist": np.zeros(256, np.int64)}
        self.contigs: dict[str, int] = {}
        self.excluded = {"noncanonical_contig": 0, "mapq_lt_min": 0, "width_gt_max": 0, "width_le_0": 0}

    def add(self, a: str, x: np.ndarray, minlength: int):
        self.a[a] += np.bincount(x, minlength=minlength)

    def chunk(self, batch: pa.RecordBatch):
        chrom = batch.column(0)
        names = ["chr" + n if n != "MT" else "chrM" for n in chrom.dictionary.to_pylist()]
        codes = chrom.indices.to_numpy(zero_copy_only=False)
        for n, c in zip(names, np.bincount(codes, minlength=len(names))):
            if c:
                self.contigs[n] = self.contigs.get(n, 0) + int(c)
        cidx = np.array([ref.CHR_IDX.get(n, -1) for n in names], np.int64)[codes]
        s = batch.column(1).to_numpy().astype(np.int64)
        e = batch.column(2).to_numpy().astype(np.int64)
        mapq = batch.column(3).to_numpy().astype(np.int64)
        canon = cidx >= 0
        self.excluded["noncanonical_contig"] += int((~canon).sum())
        self.add("mapq_hist", np.minimum(mapq[canon], 255), 256)
        w = e - s
        keep = canon & (mapq >= F["min_mapq"])
        self.excluded["mapq_lt_min"] += int((canon & ~keep).sum())
        self.excluded["width_le_0"] += int((keep & (w <= 0)).sum())
        self.excluded["width_gt_max"] += int((keep & (w > MAXW)).sum())
        keep &= (w > 0) & (w <= MAXW)
        for c in np.unique(cidx[keep]):
            m = keep & (cidx == c)
            self.fragments(int(c), s[m], e[m])

    def fragments(self, c: int, s: np.ndarray, e: np.ndarray):
        code, cum = ref.genome(ref.CHROMS[c])
        w = e - s
        gc = r_round_gc((cum[e] - cum[s]).astype(np.float64), w.astype(np.float64))
        self.add("n_cgw", (c * NGC + gc) * (MAXW + 1) + w, self.a["n_cgw"].size)
        lc = WIDTH_CLASS[w].astype(np.int64)
        gs, ge = self.off[c] + s, self.off[c] + e
        for key, index, n in (("delfi", self.delfi_index, self.n_delfi), ("epi", self.epi_index, self.n_epi)):
            for ok, b in index.assign(gs, ge):
                self.add(key, (b * NLC + lc[ok]) * NGC + gc[ok], n * NLC * NGC)
        self.motifs(c, code, s, e)

    def motifs(self, c: int, code: np.ndarray, s: np.ndarray, e: np.ndarray):
        L = code.shape[0]
        for end, (start, pos) in enumerate(((s, s), (e - K, e - 1))):
            inb = (start >= 0) & (start + K <= L)
            st = start[inb]
            bases = np.stack([code[st + j] for j in range(K)], axis=1).astype(np.int64)
            if end == 1:
                bases = 3 - bases[:, ::-1]
            valid = (bases >= 0).all(1) & (bases <= 3).all(1)
            kmer = bases[valid] @ POW
            fine = self.mb_off[c] + pos[inb][valid] // cfg()["motif_bin"]
            self.add("motif", fine * 256 + kmer, self.a["motif"].size)
            self.a["motif_invalid"][end * 2] += int((~valid).sum())
            self.a["motif_invalid"][end * 2 + 1] += int((~inb).sum())

    def arrays(self) -> dict[str, np.ndarray]:
        shapes = {"n_cgw": (NCHR, NGC, MAXW + 1), "delfi": (self.n_delfi, NLC, NGC), "epi": (self.n_epi, NLC, NGC),
                  "motif": (self.n_mb, 256), "motif_invalid": (2, 2), "mapq_hist": (256,)}
        out = {}
        for k, v in self.a.items():
            assert v.max(initial=0) < 2 ** 32
            out[k] = v.reshape(shapes[k]).astype(np.uint32 if k != "mapq_hist" else np.int64)
        return out


def read_batches(path: Path, block_mb: int = 64):
    opts = pcsv.ReadOptions(column_names=["chrom", "start", "end", "mapq", "strand"], block_size=block_mb << 20)
    conv = pcsv.ConvertOptions(column_types={"chrom": pa.dictionary(pa.int32(), pa.string()), "start": pa.int64(),
                                             "end": pa.int64(), "mapq": pa.int32(), "strand": pa.string()},
                               include_columns=["chrom", "start", "end", "mapq"])
    with pcsv.open_csv(pa.input_stream(str(path), compression="gzip"), read_options=opts,
                       parse_options=pcsv.ParseOptions(delimiter="\t"), convert_options=conv) as reader:
        yield from reader


def extract(frag_path: Path, out_dir: Path, sample: str, provenance: dict | None = None) -> dict:
    t0 = time.time()
    acc, rows = Accumulator(), 0
    for batch in read_batches(frag_path):
        rows += batch.num_rows
        acc.chunk(batch)
    return write(acc, rows, out_dir, sample, t0, provenance)


def write(acc: Accumulator, rows: int, out_dir: Path, sample: str, t0: float, provenance: dict | None = None) -> dict:
    """Atomically write an accumulator's arrays (stats.npz) and its meta.json; `rows` = rows streamed into it."""
    arrays = acc.arrays()
    n_retained = int(arrays["n_cgw"].sum(dtype=np.int64))
    meta = {"sample": sample, "rows": rows, "retained": n_retained, "excluded": acc.excluded,
            "contig_counts": acc.contigs, "config_hash": config_hash(), "extract_version": VERSION,
            "runtime_s": round(time.time() - t0, 1),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1), **(provenance or {})}
    assert rows == n_retained + sum(acc.excluded.values())
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "stats.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_dir / "stats.npz")
    meta["stats_md5"] = ref.md5(out_dir / "stats.npz")
    (out_dir / "meta.tmp.json").write_text(json.dumps(meta, indent=1))
    os.replace(out_dir / "meta.tmp.json", out_dir / "meta.json")
    return meta
