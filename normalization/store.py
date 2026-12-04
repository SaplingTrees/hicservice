"""Storage and tile-time application of normalization results.

Each normalization job writes one small HDF5 file per (dataset, level).  Tile
requests then apply the stored result to the dense block returned by cooler:

* ``distance``: one additive delta per chromosome distance; trans is one pooled
  scalar.
* ``scale``: one multiplicative library factor per chromosome; trans is pooled.
* ``pixel``: a sparse CSR of per-pixel additive deltas, so only entries inside
  the requested tile are ever read.

All additive deltas live in log2(IF + 1) space.  The one application rule is
``expm1(log1p(raw) + delta * ln(2))``, which is exactly the R code's
``2 ** (log2(IF + 1) + adjustment) - 1`` rewritten to keep precision near zero.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from .grid import Grid

DELTA_FORMAT_VERSION = 1


def write_distance_file(
    path: Path,
    method: str,
    level: int,
    stats,
    chrom_deltas: np.ndarray,
    trans_delta: float,
    params: dict,
) -> None:
    """Write one dataset's cyclic-loess result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as f:
        f.attrs["format_version"] = DELTA_FORMAT_VERSION
        f.attrs["method"] = method
        f.attrs["kind"] = "distance"
        f.attrs["level"] = level
        f.attrs["resolution"] = stats.resolution
        f.attrs["n_bins"] = stats.nbins
        f.attrs["params"] = json.dumps(params)
        chroms = f.create_group("chroms")
        for c, chrom in enumerate(stats.chroms):
            g = chroms.create_group(str(c))
            g.attrs["name"] = chrom.name
            g.attrs["nbins"] = chrom.nbins
            g.create_dataset("delta", data=np.asarray(chrom_deltas[c], dtype=np.float32))
        trans = f.create_group("trans")
        trans.create_dataset("delta", data=np.float32(trans_delta))


def write_scale_file(
    path: Path,
    method: str,
    level: int,
    stats,
    chrom_scales: np.ndarray,
    trans_scale: float,
    params: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as f:
        f.attrs["format_version"] = DELTA_FORMAT_VERSION
        f.attrs["method"] = method
        f.attrs["kind"] = "scale"
        f.attrs["level"] = level
        f.attrs["resolution"] = stats.resolution
        f.attrs["n_bins"] = stats.nbins
        f.attrs["params"] = json.dumps(params)
        chroms = f.create_group("chroms")
        for c, chrom in enumerate(stats.chroms):
            g = chroms.create_group(str(c))
            g.attrs["name"] = chrom.name
            g.attrs["nbins"] = chrom.nbins
            g.create_dataset("scale", data=np.float64(chrom_scales[c]))
        trans = f.create_group("trans")
        trans.create_dataset("scale", data=np.float64(trans_scale))


def write_pixel_file(
    path: Path,
    method: str,
    level: int,
    stats,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    params: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as f:
        f.attrs["format_version"] = DELTA_FORMAT_VERSION
        f.attrs["method"] = method
        f.attrs["kind"] = "pixel"
        f.attrs["level"] = level
        f.attrs["resolution"] = stats.resolution
        f.attrs["n_bins"] = stats.nbins
        f.attrs["n_pixels"] = len(data)
        f.attrs["params"] = json.dumps(params)
        g = f.create_group("pixels")
        g.create_dataset("indptr", data=np.asarray(indptr, dtype=np.int64))
        g.create_dataset("indices", data=np.asarray(indices, dtype=np.int32))
        g.create_dataset("data", data=np.asarray(data, dtype=np.float32))


_LN2 = float(np.log(2.0))


def _apply_log1p(raw: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Apply a delta stored in log2(IF + 1) space.

    2 ** (log2(raw + 1) + delta) - 1
      == expm1(log1p(raw) + delta * ln(2))

    Using expm1/log1p keeps precision near zero, which matters because Hi-C
    pixels are frequently 0 or 1.
    """
    positive = raw > 0
    # Avoid log1p(-1)/log1p(NaN) warnings on padding and masked cells.
    safe = np.where(positive, raw, 0.0)
    out = np.asarray(
        np.where(positive, np.expm1(np.log1p(safe) + delta * _LN2), 0.0),
        dtype=np.float64,
    )
    out[~np.isfinite(out)] = 0.0
    out[out < 0.0] = 0.0
    return out


class DeltaFile:
    """Lazily loaded normalization result for one (dataset, level)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        with h5py.File(str(self.path), "r") as f:
            if int(f.attrs.get("format_version", -1)) != DELTA_FORMAT_VERSION:
                raise ValueError(f"Unsupported delta format in {self.path}")
            self.kind = str(f.attrs["kind"])
            self.n_bins = int(f.attrs["n_bins"])
            self.method = str(f.attrs["method"])

            if self.kind == "distance":
                deltas = []
                for key in sorted(f["chroms"].keys(), key=int):
                    deltas.append(np.asarray(f[f"chroms/{key}/delta"][:], dtype=np.float32))
                self._chrom_delta = deltas
                self._chrom_base = np.r_[0, np.cumsum([len(d) for d in deltas[:-1]])].astype(np.int64)
                self._concatenated = np.concatenate(deltas) if deltas else np.empty(0, dtype=np.float32)
                self._trans_delta = float(f["trans/delta"][()])
            elif self.kind == "scale":
                scales = []
                for key in sorted(f["chroms"].keys(), key=int):
                    scales.append(float(f[f"chroms/{key}/scale"][()]))
                self._chrom_scale = np.asarray(scales, dtype=np.float64)
                self._trans_scale = float(f["trans/scale"][()])
            elif self.kind == "pixel":
                self._indptr = np.asarray(f["pixels/indptr"][:], dtype=np.int64)
                self._n_pixels = int(f.attrs.get("n_pixels", 0))
            else:
                raise ValueError(f"Unknown delta kind {self.kind!r}")

    def apply(self, raw: np.ndarray, start_x: int, start_y: int, grid: Grid) -> np.ndarray:
        h, w = raw.shape
        if self.kind == "distance":
            return self._apply_distance(raw, start_x, start_y, grid, h, w)
        if self.kind == "scale":
            return self._apply_scale(raw, start_x, start_y, grid, h, w)
        return self._apply_pixel(raw, start_x, start_y, h, w)

    def _apply_distance(self, raw, start_x, start_y, grid, h, w):
        x = start_x + np.arange(w, dtype=np.int64)[None, :]
        y = start_y + np.arange(h, dtype=np.int64)[:, None]
        chrom_x = grid.chrom_of(x)
        chrom_y = grid.chrom_of(y)
        intra = chrom_x == chrom_y
        distance = np.abs(x - y)
        concatenated = self._concatenated
        index = np.clip(self._chrom_base[chrom_x] + distance, 0, len(concatenated) - 1)
        delta = np.where(intra, concatenated[index], self._trans_delta)
        return _apply_log1p(raw, delta.astype(np.float64))

    def _apply_scale(self, raw, start_x, start_y, grid, h, w):
        x = start_x + np.arange(w, dtype=np.int64)[None, :]
        y = start_y + np.arange(h, dtype=np.int64)[:, None]
        chrom_x = grid.chrom_of(x)
        chrom_y = grid.chrom_of(y)
        intra = chrom_x == chrom_y
        scale = np.where(intra, self._chrom_scale[chrom_x], self._trans_scale)
        out = np.divide(raw, scale, out=np.zeros_like(raw, dtype=np.float64), where=(raw > 0) & (scale > 0))
        out = np.where(raw > 0, out, 0.0)
        out[~np.isfinite(out)] = 0.0
        return out

    def _read_pixel_block(
        self, row_start: int, row_end: int, col_start: int, col_end: int
    ) -> np.ndarray:
        """Read a dense block of the stored CSR (stored as bin1 <= bin2)."""
        height = max(0, row_end - row_start)
        width = max(0, col_end - col_start)
        out = np.zeros((height, width), dtype=np.float32)
        if height == 0 or width == 0:
            return out

        end_row = min(row_end, len(self._indptr) - 1)
        if end_row <= row_start:
            return out
        rows = np.arange(row_start, end_row, dtype=np.int64)
        lo = self._indptr[rows]
        hi = self._indptr[rows + 1]
        base = int(self._indptr[row_start])
        top = int(self._indptr[end_row])
        if top <= base:
            return out

        with h5py.File(str(self.path), "r") as f:
            indices = np.asarray(f["pixels/indices"][base:top], dtype=np.int64)
            data = np.asarray(f["pixels/data"][base:top], dtype=np.float32)

        lengths = hi - lo
        row_ids = np.repeat(rows - row_start, lengths)
        sel = (indices >= col_start) & (indices < col_end)
        out[row_ids[sel], indices[sel] - col_start] = data[sel]
        return out

    def _apply_pixel(self, raw, start_x, start_y, h, w):
        # Cooler stores only bin1 <= bin2.  A requested tile can be in the
        # upper orientation, the lower orientation, or straddle the diagonal
        # (the frontend mirrors diagonal tiles).  Read both orientations and
        # select per cell so every cell gets its own pixel delta.
        delta = self._read_pixel_block(start_y, start_y + h, start_x, start_x + w)
        if start_y + h > start_x:
            transposed = self._read_pixel_block(
                start_x, start_x + w, start_y, start_y + h
            )
            y = start_y + np.arange(h, dtype=np.int64)[:, None]
            x = start_x + np.arange(w, dtype=np.int64)[None, :]
            delta = np.where(y <= x, delta, transposed.T)
        return _apply_log1p(raw, delta.astype(np.float64))
