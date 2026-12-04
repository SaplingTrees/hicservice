"""Fast unit tests for the normalization core (no cooler data required).

Run with:
    .venv/Scripts/python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from normalization.fastlo import _merge_small_pools, _pools_for_distances
from normalization.grid import Grid
from normalization.jobs import DatasetRef, ValidationError, validate_metadata
from normalization.loess import fit_loess, fit_loess_binned
from normalization.methods import cyclic_loess, hic_scale
from normalization.stats import ChromStats, LevelStats
from normalization.store import (
    DeltaFile,
    write_distance_file,
    write_pixel_file,
    write_scale_file,
)


def make_level(nbins: int = 50, chroms: int = 1) -> LevelStats:
    chrom_stats = [
        ChromStats(
            name=f"chr{i + 1}",
            length=nbins * 1000,
            nbins=nbins,
            total=0,
            nnz=nbins,
            max_count=1,
            nnz_by_d=np.ones(nbins, dtype=np.int64),
            sum_log_by_d=np.zeros(nbins, dtype=np.float64),
        )
        for i in range(chroms)
    ]
    return LevelStats(
        level=0,
        resolution=1000,
        nbins=nbins * chroms,
        total=0,
        nnz=nbins * chroms,
        max_count=1,
        min_count=1,
        chroms=chrom_stats,
        trans_total=0,
        trans_nnz=1,
        trans_sum_log=0.0,
    )


class LoessTests(unittest.TestCase):
    def test_linear_trend_is_reproduced(self):
        x = np.arange(200, dtype=np.float64)
        y = 3.0 * x + 5.0
        fitted = fit_loess(x, y, weights=np.ones_like(x), span=0.4, targets=x)
        np.testing.assert_allclose(fitted, y, atol=1e-6)

    def test_binned_matches_unbinned_on_smooth_data(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 10, 20_000)
        y = np.sin(x)
        direct = fit_loess(x, y, np.ones_like(x), span=0.3, targets=x)
        binned = fit_loess_binned(x, y, span=0.3, n_bins=256)
        self.assertLess(float(np.mean(np.abs(direct - binned))), 0.02)


class CyclicLoessTests(unittest.TestCase):
    def test_constant_offset_is_removed(self):
        nbins = 40
        counts = np.ones(nbins, dtype=np.int64)
        stats_a = make_level(nbins)
        stats_b = make_level(nbins)
        stats_a.chroms[0].sum_log_by_d = counts * 2.0
        stats_b.chroms[0].sum_log_by_d = counts * 4.0

        result = cyclic_loess([stats_a, stats_b], iterations=3, span=0.7, universe="reference")
        delta_a = result.chrom[0][0]
        delta_b = result.chrom[0][1]
        np.testing.assert_allclose(delta_a, 1.0, atol=1e-5)
        np.testing.assert_allclose(delta_b, -1.0, atol=1e-5)


class ScaleTests(unittest.TestCase):
    def test_scale_to_smallest_library(self):
        stats_a = make_level(10)
        stats_b = make_level(10)
        stats_a.chroms[0].total = 100
        stats_b.chroms[0].total = 200
        result = hic_scale([stats_a, stats_b])
        np.testing.assert_allclose(result.chrom[0], [1.0, 2.0])


class ValidationTests(unittest.TestCase):
    def test_same_metadata_passes(self):
        a = DatasetRef("a", "a.mcool", True, [1000, 5000], [100, 20], {"chr1": 100_000}, 2)
        b = DatasetRef("b", "b.mcool", True, [1000, 5000], [100, 20], {"chr1": 100_000}, 2)
        self.assertEqual(validate_metadata([a, b], None), [0, 1])

    def test_different_chromosomes_fail(self):
        a = DatasetRef("a", "a.mcool", True, [1000], [100], {"chr1": 100_000}, 1)
        b = DatasetRef("b", "b.mcool", True, [1000], [100], {"chr1": 90_000}, 1)
        with self.assertRaises(ValidationError):
            validate_metadata([a, b], [0])

    def test_requires_two_datasets(self):
        a = DatasetRef("a", "a.mcool", True, [1000], [100], {"chr1": 100_000}, 1)
        with self.assertRaises(ValidationError):
            validate_metadata([a], [0])


class PoolTests(unittest.TestCase):
    def test_progressive_pooling_and_small_merge(self):
        dist = np.repeat(np.arange(10), 100)
        labels, inverse = _pools_for_distances(dist, 0.7)
        self.assertEqual(len(inverse), len(dist))
        self.assertEqual(labels[-1], labels[-2])  # last distances pooled together

        sorted_labels = np.sort(labels[inverse])
        slices = _merge_small_pools(sorted_labels, min_rows=200)
        self.assertTrue(all(end - start >= 200 for start, end in slices))
        self.assertLess(len(slices), len(np.unique(labels)))


class StoreTests(unittest.TestCase):
    def test_distance_delta_round_trip(self):
        stats = make_level(nbins=4, chroms=2)
        grid = Grid(
            resolution=1000,
            chroms=("chr1", "chr2"),
            chrom_lengths=(4000, 4000),
            nbins=(4, 4),
            offsets=np.array([0, 4, 8], dtype=np.int64),
            total_bins=8,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "level_0.h5"
            write_distance_file(
                path,
                method="cyclic_loess",
                level=0,
                stats=stats,
                chrom_deltas=[np.full(4, 0.5), np.full(4, -0.25)],
                trans_delta=0.0,
                params={},
            )
            delta = DeltaFile(path)
            raw = np.ones((8, 8), dtype=np.float32)
            raw[0, 1] = 0.0
            out = delta.apply(raw, 0, 0, grid)
            np.testing.assert_allclose(out[0, 0], 2.0**1.5 - 1.0, rtol=1e-6)
            np.testing.assert_allclose(out[4, 4], 2.0**0.75 - 1.0, rtol=1e-6)
            np.testing.assert_allclose(out[0, 4], 1.0, rtol=1e-6)  # trans delta 0
            # Zero pixels stay zero even when a delta is present.
            self.assertEqual(out[0, 1], 0.0)

    def test_pixel_delta_is_symmetric(self):
        stats = make_level(nbins=4, chroms=1)
        grid = Grid(
            resolution=1000,
            chroms=("chr1",),
            chrom_lengths=(4000,),
            nbins=(4,),
            offsets=np.array([0, 4], dtype=np.int64),
            total_bins=4,
        )
        # Stored CSR (bin1 <= bin2): (0,1), (0,2), (1,2).
        indptr = np.array([0, 2, 3, 3, 3], dtype=np.int64)
        indices = np.array([1, 2, 2], dtype=np.int32)
        data = np.array([0.5, 0.25, 0.75], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "level_0.h5"
            write_pixel_file(
                path,
                method="fastlo",
                level=0,
                stats=stats,
                indptr=indptr,
                indices=indices,
                data=data,
                params={},
            )
            delta = DeltaFile(path)
            raw = np.ones((4, 4), dtype=np.float32)
            out = delta.apply(raw, 0, 0, grid)
            np.testing.assert_allclose(out[0, 1], 2.0**1.5 - 1.0, rtol=1e-6)
            # Lower-triangle mirror of (0,1) gets the same delta.
            np.testing.assert_allclose(out[1, 0], 2.0**1.5 - 1.0, rtol=1e-6)
            np.testing.assert_allclose(out[2, 1], 2.0**1.75 - 1.0, rtol=1e-6)

    def test_scale_round_trip(self):
        stats = make_level(nbins=4, chroms=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "level_0.h5"
            write_scale_file(
                path,
                method="hic_scale",
                level=0,
                stats=stats,
                chrom_scales=[2.0],
                trans_scale=1.0,
                params={},
            )
            delta = DeltaFile(path)
            raw = np.full((4, 4), 8.0, dtype=np.float32)
            grid = Grid(
                resolution=1000,
                chroms=("chr1",),
                chrom_lengths=(4000,),
                nbins=(4,),
                offsets=np.array([0, 4], dtype=np.int64),
                total_bins=4,
            )
            out = delta.apply(raw, 0, 0, grid)
            np.testing.assert_allclose(out, 4.0)


if __name__ == "__main__":
    unittest.main()
