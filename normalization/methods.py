"""Distance-based normalization methods: cyclic loess and library scaling.

Both methods are exact functions of per-distance aggregates, so they never touch
individual pixels.  For cyclic loess this is possible because every pixel at the
same distance receives the same adjustment; the per-distance mean is therefore
the only thing the smoother needs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .loess import fit_loess
from .stats import LevelStats


@dataclass
class DistanceDeltas:
    """Additive deltas in log2(IF + 1) space, indexed by distance."""

    chrom: list[np.ndarray]  # one (n_samples, nbins_of_chrom) array per chromosome
    trans: np.ndarray  # (n_samples,) pooled trans delta


@dataclass
class ScaleFactors:
    """Multiplicative library-scaling factors, one per sample per block."""

    chrom: list[np.ndarray]  # one (n_samples,) array per chromosome
    trans: np.ndarray  # (n_samples,)


def universe_counts(stats: list[LevelStats], chrom: int, universe: str) -> np.ndarray:
    arrays = [s.chroms[chrom].nnz_by_d.astype(np.float64) for s in stats]
    if universe == "reference":
        return arrays[0]
    if universe == "max":
        return np.maximum.reduce(arrays)
    raise ValueError(
        f"Unsupported universe {universe!r}; use 'reference' or 'max'"
    )


def trans_universe_counts(stats: list[LevelStats], universe: str) -> float:
    values = np.array([float(s.trans_nnz) for s in stats])
    if universe == "reference":
        return float(values[0])
    if universe == "max":
        return float(values.max())
    raise ValueError(
        f"Unsupported universe {universe!r}; use 'reference' or 'max'"
    )


def cyclic_loess(
    stats: list[LevelStats],
    iterations: int = 3,
    span: float = 0.5,
    universe: str = "max",
) -> DistanceDeltas:
    """Port of multiHiCcompare's cyclic_loess on per-distance aggregates."""
    if len(stats) < 2:
        raise ValueError("cyclic_loess requires at least two datasets")
    if not (0.0 < span <= 1.0):
        raise ValueError("span must be in (0, 1]")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    n_samples = len(stats)
    n_chrom = len(stats[0].chroms)
    chrom_deltas: list[np.ndarray] = []

    for chrom in range(n_chrom):
        nbins = stats[0].chroms[chrom].nbins
        counts = universe_counts(stats, chrom, universe)
        distances = np.arange(nbins, dtype=np.float64)

        # L is the per-distance mean log2(IF + 1).  Missing pixels are zeros and
        # therefore contribute 0 to the numerator but do contribute to `counts`.
        L0 = np.zeros((nbins, n_samples), dtype=np.float64)
        for s, level_stats in enumerate(stats):
            valid = counts > 0
            L0[valid, s] = level_stats.chroms[chrom].sum_log_by_d[valid] / counts[valid]
        L = L0.copy()

        if counts.sum() <= 0:
            chrom_deltas.append((L - L0).T.astype(np.float32))
            continue

        for _ in range(iterations):
            for j in range(n_samples - 1):
                for k in range(j + 1, n_samples):
                    m = L[:, k] - L[:, j]
                    fitted = fit_loess(
                        distances,
                        m,
                        weights=counts,
                        span=span,
                        targets=distances,
                    )
                    L[:, j] += fitted / 2.0
                    L[:, k] -= fitted / 2.0

        chrom_deltas.append((L - L0).T.astype(np.float32))

    # Trans interactions have no meaningful distance, so each block collapses to
    # one distance group (D = 0): the fit is the weighted mean log-ratio.
    trans_counts = trans_universe_counts(stats, universe)
    L0_trans = np.array(
        [
            (s.trans_sum_log / trans_counts) if trans_counts > 0 else 0.0
            for s in stats
        ],
        dtype=np.float64,
    )
    L_trans = L0_trans.copy()
    if trans_counts > 0:
        for _ in range(iterations):
            for j in range(n_samples - 1):
                for k in range(j + 1, n_samples):
                    fitted = L_trans[k] - L_trans[j]
                    L_trans[j] += fitted / 2.0
                    L_trans[k] -= fitted / 2.0

    return DistanceDeltas(
        chrom=chrom_deltas,
        trans=(L_trans - L0_trans).astype(np.float32),
    )


def hic_scale(stats: list[LevelStats], scope: str = "block") -> ScaleFactors:
    """Port of multiHiCcompare's hic_scale (scale every library to the smallest).

    ``scope="block"`` reproduces the R behaviour per chromosome and applies the
    same idea to the pooled trans block.  ``scope="genome"`` computes one factor
    per sample from total contacts and reuses it for every block.
    """
    if len(stats) < 2:
        raise ValueError("hic_scale requires at least two datasets")
    n_samples = len(stats)
    n_chrom = len(stats[0].chroms)

    if scope == "genome":
        totals = np.array([float(s.total) for s in stats])
        minimum = totals.min()
        scale = np.divide(
            totals,
            minimum,
            out=np.ones_like(totals),
            where=(minimum > 0) & (totals > 0),
        )
        chrom = [scale.copy() for _ in range(n_chrom)]
        return ScaleFactors(chrom=chrom, trans=scale.copy())

    if scope != "block":
        raise ValueError("scope must be 'block' or 'genome'")

    chrom: list[np.ndarray] = []
    for c in range(n_chrom):
        totals = np.array([float(s.chroms[c].total) for s in stats])
        minimum = totals.min()
        scale = np.divide(
            totals, minimum, out=np.ones_like(totals), where=(minimum > 0) & (totals > 0)
        )
        # R stores scale.factor = sum / min and divides by it.  Values below the
        # minimum are scaled up, values above are scaled down.
        chrom.append(scale.astype(np.float64))

    trans_totals = np.array([float(s.trans_total) for s in stats])
    trans_min = trans_totals.min()
    trans_scale = np.divide(
        trans_totals,
        trans_min,
        out=np.ones_like(trans_totals),
        where=(trans_min > 0) & (trans_totals > 0),
    )
    return ScaleFactors(chrom=chrom, trans=trans_scale.astype(np.float64))
