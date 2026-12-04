"""Fast loess (fastlo) on sparse Hi-C pixels.

fastlo adjusts every pixel individually, so unlike cyclic loess it cannot be
collapsed to per-distance aggregates.  It is still tractable:

* chromosomes are processed one at a time,
* each chromosome's pixels are read directly from cooler's pixel table,
* samples are aligned on the union of their pixel sets (R's full join),
* fastlo's ``M ~ A`` smoother is evaluated on quantile bins of A and
  interpolated back, which removes the per-pixel loess cost.

The final result is a sparse additive delta per sample, stored as CSR so a
256x256 tile can be corrected by reading only the pixel entries that fall in
that tile.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import Grid, close_cooler, open_cooler
from .loess import fit_loess
from .stats import LevelStats

MIN_POOL_ROWS = 500


@dataclass
class PixelDelta:
    indptr: np.ndarray  # int64, length n_bins + 1
    indices: np.ndarray  # int32, bin2
    data: np.ndarray  # float32, additive delta in log2(IF+1)


class PixelSource:
    """Read-only access to one dataset's pixel table at one level."""

    def __init__(self, coolfile, level: int):
        self.cooler = open_cooler(coolfile, level)
        pixels = self.cooler.root["pixels"]
        self.bin1 = pixels["bin1_id"]
        self.bin2 = pixels["bin2_id"]
        self.count = pixels["count"]
        self.n = int(self.bin1.shape[0])

    def close(self) -> None:
        close_cooler(self.cooler)

    def _lower_bound(self, value: int) -> int:
        lo, hi = 0, self.n
        while lo < hi:
            mid = (lo + hi) // 2
            if int(self.bin1[mid]) < value:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def chromosome(self, grid: Grid, chrom: int):
        """Return (intra bins, intra counts, trans bins, trans counts).

        Since cooler sorts pixels by bin1 then bin2, the rows for one chromosome
        are contiguous.  Rows whose bin2 leaves the chromosome are this
        chromosome's trans interactions (each trans pair is stored once).
        """
        start = self._lower_bound(int(grid.offsets[chrom]))
        end = self._lower_bound(int(grid.offsets[chrom + 1]))
        b1 = np.asarray(self.bin1[start:end], dtype=np.int64)
        b2 = np.asarray(self.bin2[start:end], dtype=np.int64)
        cnt = np.asarray(self.count[start:end], dtype=np.int64)
        keep = cnt > 0
        if not np.all(keep):
            b1, b2, cnt = b1[keep], b2[keep], cnt[keep]
        intra = b2 < int(grid.offsets[chrom + 1])
        return (
            b1[intra],
            b2[intra],
            cnt[intra],
            b1[~intra],
            b2[~intra],
            cnt[~intra],
        )


def _keys(bin1: np.ndarray, bin2: np.ndarray, total_bins: int) -> np.ndarray:
    return bin1 * np.int64(total_bins) + bin2


def _align(
    union_keys: np.ndarray,
    bin1: np.ndarray,
    bin2: np.ndarray,
    count: np.ndarray,
    total_bins: int,
) -> np.ndarray:
    keys = _keys(bin1, bin2, total_bins)
    pos = np.searchsorted(union_keys, keys)
    if len(pos) and (pos.max() >= len(union_keys) or np.any(union_keys[pos] != keys)):
        raise RuntimeError("Pixel alignment failed: union keys are incomplete")
    out = np.zeros(len(union_keys), dtype=np.int64)
    out[pos] = count
    return out


def _union_keys(key_arrays: list[np.ndarray]) -> np.ndarray:
    if len(key_arrays) == 1:
        return key_arrays[0]
    # Fast path: identical pixel sets (common for replicate pipelines).
    first = key_arrays[0]
    if all(len(k) == len(first) and np.array_equal(k, first) for k in key_arrays[1:]):
        return first
    result = first
    for keys in key_arrays[1:]:
        result = np.union1d(result, keys)
    return result


def _pools_for_distances(dist: np.ndarray, max_pool: float) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce multiHiCcompare's progressive distance pooling."""
    unique_d, inverse = np.unique(dist, return_inverse=True)
    n_unique = len(unique_d)
    if n_unique == 0:
        return unique_d, inverse

    m = int(np.ceil((np.sqrt(8 * n_unique + 1) - 1) / 2))
    m = min(m, n_unique)
    labels = np.repeat(unique_d[:m], np.arange(1, m + 1))[:n_unique]

    # R: dist_max <- ceiling(max.pool * nrow(id.df)); pool_max <- id.df[dist_max, 2]
    index = int(np.ceil(max_pool * n_unique)) - 1
    index = min(max(index, 0), n_unique - 1)
    pool_max = labels[index]
    labels = np.where(labels >= pool_max, pool_max, labels)
    return labels, inverse


def _merge_small_pools(
    sorted_pool_labels: np.ndarray, min_rows: int = MIN_POOL_ROWS
) -> list[tuple[int, int]]:
    """Return (start, end) slices into a row order sorted by pool label.

    Mirrors ``.check_tables``: pools below ``min_rows`` are merged with a
    neighbour, always growing forward from the first/D=0 pool.
    """
    labels, starts, counts = np.unique(
        sorted_pool_labels, return_index=True, return_counts=True
    )
    slices = [[int(l), int(s), int(s + c)] for l, s, c in zip(labels, starts, counts)]

    while True:
        small = next((i for i, sl in enumerate(slices) if sl[2] - sl[1] < min_rows), None)
        if small is None:
            break
        if len(slices) == 1:
            break
        if small == len(slices) - 1 and small != 0:
            # R gives up if the final table is still too small.
            break
        if small == 0:
            nxt = slices[small + 1]
            slices[small + 1] = [nxt[0], slices[small][1], nxt[2]]
            del slices[small]
        else:
            prev = slices[small - 1]
            slices[small - 1] = [prev[0], prev[1], slices[small][2]]
            del slices[small]

    return [(s, e) for _, s, e in slices]


def _fastlo_pool(
    L0: np.ndarray,
    counts: np.ndarray,
    iterations: int,
    span: float,
    loess_bins: int,
) -> np.ndarray:
    """Run fastlo on one pool.  Returns the additive delta per row/sample."""
    L = L0.astype(np.float32, copy=True)
    shift = np.zeros_like(L)
    n_samples = L.shape[1]

    for _ in range(iterations):
        A = L.mean(axis=1)

        if loess_bins > 0 and len(A) > loess_bins:
            edges = np.quantile(A, np.linspace(0.0, 1.0, loess_bins + 1))
            bin_id = np.clip(np.searchsorted(edges, A, side="right") - 1, 0, loess_bins - 1)
            bin_count = np.bincount(bin_id, minlength=loess_bins).astype(np.float64)
            sum_a = np.bincount(bin_id, weights=A, minlength=loess_bins)
            keep = bin_count > 0
            bx = sum_a[keep] / bin_count[keep]
            bw = bin_count[keep]
            order = np.argsort(bx, kind="mergesort")
            bx, bw = bx[order], bw[order]

            for j in range(n_samples):
                M = L[:, j] - A
                sum_m = np.bincount(bin_id, weights=M, minlength=loess_bins)
                by = (sum_m[keep] / bin_count[keep])[order]

                # Collapse duplicate bin centres before np.interp (ties in A
                # can put several quantile bins at the same x).
                unique_bx, inverse_bins = np.unique(bx, return_inverse=True)
                if len(unique_bx) != len(bx):
                    sw = np.bincount(inverse_bins, weights=bw)
                    swy = np.bincount(inverse_bins, weights=bw * by)
                    uby = swy / sw
                    ubw = sw
                else:
                    unique_bx, uby, ubw = bx, by, bw

                fitted_bins = fit_loess(
                    unique_bx, uby, ubw, span=span, targets=unique_bx
                )
                fitted = np.interp(A, unique_bx, fitted_bins)
                L[:, j] -= fitted
                shift[:, j] -= fitted
        else:
            for j in range(n_samples):
                M = L[:, j] - A
                fitted = fit_loess(A, M, span=span, targets=A)
                L[:, j] -= fitted
                shift[:, j] -= fitted

    return shift


def fastlo(
    datasets,
    level: int,
    stats: list[LevelStats],
    iterations: int = 3,
    span: float = 0.7,
    max_pool: float = 0.7,
    loess_bins: int = 512,
) -> list[PixelDelta]:
    if len(datasets) < 2:
        raise ValueError("fastlo requires at least two datasets")
    if not (0.0 < span <= 1.0):
        raise ValueError("span must be in (0, 1]")
    if not (0.0 < max_pool <= 1.0):
        raise ValueError("max_pool must be in (0, 1]")

    grid = stats[0].grid
    n_samples = len(datasets)
    total_bins = grid.total_bins

    sources = [PixelSource(d, level) for d in datasets]
    per_sample_b1: list[list[np.ndarray]] = [[] for _ in range(n_samples)]
    per_sample_b2: list[list[np.ndarray]] = [[] for _ in range(n_samples)]
    per_sample_delta: list[list[np.ndarray]] = [[] for _ in range(n_samples)]

    def process_block(blocks, distance):
        keys = [_keys(b1, b2, total_bins) for b1, b2, _ in blocks]
        union = _union_keys(keys)
        if len(union) == 0:
            return
        counts = np.stack(
            [
                _align(union, b1, b2, cnt, total_bins)
                for (b1, b2, cnt) in blocks
            ],
            axis=1,
        )
        b1_u = (union // total_bins).astype(np.int64)
        b2_u = (union % total_bins).astype(np.int64)
        dist_u = distance(b1_u, b2_u)

        labels, inverse = _pools_for_distances(dist_u, max_pool)
        if distance is not None and len(labels) > 0:
            labels = labels[inverse]
        else:
            labels = np.zeros(len(union), dtype=np.int64)

        order = np.argsort(labels, kind="stable")
        sorted_labels = labels[order]
        slices = _merge_small_pools(sorted_labels)

        L0 = np.log2(counts.astype(np.float32) + 1.0)
        for start, end in slices:
            rows = order[start:end]
            delta = _fastlo_pool(
                L0[rows],
                counts[rows],
                iterations=iterations,
                span=span,
                loess_bins=loess_bins,
            )
            for s in range(n_samples):
                own = counts[rows, s] > 0
                if not np.any(own):
                    continue
                per_sample_b1[s].append(b1_u[rows][own])
                per_sample_b2[s].append(b2_u[rows][own])
                per_sample_delta[s].append(delta[own, s].astype(np.float32))

    try:
        # Intra-chromosomal blocks.
        trans_blocks: list[tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = [
            ([], [], []) for _ in range(n_samples)
        ]
        for chrom in range(grid.n_chroms):
            blocks = []
            for s, source in enumerate(sources):
                b1, b2, cnt, t1, t2, tcnt = source.chromosome(grid, chrom)
                blocks.append((b1, b2, cnt))
                if len(tcnt):
                    trans_blocks[s][0].append(t1)
                    trans_blocks[s][1].append(t2)
                    trans_blocks[s][2].append(tcnt)
            process_block(blocks, lambda a, b: b - a)

        # Pooled trans block: no genomic distance, one pool.
        trans_input = []
        any_trans = False
        for b1s, b2s, cnts in trans_blocks:
            if b1s:
                any_trans = True
                trans_input.append(
                    (
                        np.concatenate(b1s),
                        np.concatenate(b2s),
                        np.concatenate(cnts),
                    )
                )
            else:
                trans_input.append(
                    (
                        np.empty(0, dtype=np.int64),
                        np.empty(0, dtype=np.int64),
                        np.empty(0, dtype=np.int64),
                    )
                )
        if any_trans:
            process_block(trans_input, lambda a, b: np.zeros_like(a))
    finally:
        for source in sources:
            source.close()

    results: list[PixelDelta] = []
    for s in range(n_samples):
        if not per_sample_b1[s]:
            results.append(
                PixelDelta(
                    indptr=np.zeros(total_bins + 1, dtype=np.int64),
                    indices=np.empty(0, dtype=np.int32),
                    data=np.empty(0, dtype=np.float32),
                )
            )
            continue
        b1 = np.concatenate(per_sample_b1[s])
        b2 = np.concatenate(per_sample_b2[s])
        data = np.concatenate(per_sample_delta[s])
        order = np.lexsort((b2, b1))
        b1 = b1[order]
        b2 = b2[order]
        data = data[order]
        indptr = np.searchsorted(b1, np.arange(total_bins + 1), side="left").astype(np.int64)
        results.append(
            PixelDelta(
                indptr=indptr,
                indices=b2.astype(np.int32),
                data=data.astype(np.float32),
            )
        )
    return results
