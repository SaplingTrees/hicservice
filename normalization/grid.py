from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    """The global bin grid of one resolution level.

    Cooler stores one flat bin table: all bins of chromosome 0, then all bins of
    chromosome 1, and so on.  That is exactly the flattened matrix layout used by
    the tile endpoints, so global bin index == tile coordinate.
    """

    resolution: int
    chroms: tuple[str, ...]
    chrom_lengths: tuple[int, ...]
    nbins: tuple[int, ...]
    offsets: np.ndarray  # length n_chroms + 1, global bin offset per chromosome
    total_bins: int

    @classmethod
    def from_cooler(cls, c) -> "Grid":
        chroms = c.chroms()[:]
        names = tuple(str(v) for v in chroms["name"])
        lengths = tuple(int(v) for v in chroms["length"])
        offsets = np.asarray(c.offsets("chrom"), dtype=np.int64)
        nbins = tuple(int(v) for v in np.diff(offsets))
        return cls(
            resolution=int(c.info["bin-size"]),
            chroms=names,
            chrom_lengths=lengths,
            nbins=nbins,
            offsets=offsets,
            total_bins=int(offsets[-1]),
        )

    @property
    def n_chroms(self) -> int:
        return len(self.chroms)

    @property
    def chrom_bases(self) -> np.ndarray:
        """Base index into a concatenated per-chromosome array."""
        return np.r_[0, np.cumsum(self.nbins[:-1])].astype(np.int64)

    def chrom_of(self, global_bin: np.ndarray) -> np.ndarray:
        global_bin = np.asarray(global_bin, dtype=np.int64)
        return np.searchsorted(self.offsets, global_bin, side="right") - 1

    def local_of(self, global_bin: np.ndarray) -> np.ndarray:
        global_bin = np.asarray(global_bin, dtype=np.int64)
        chrom = self.chrom_of(global_bin)
        return global_bin - self.offsets[chrom]

    def intra_mask(self, bin1: np.ndarray, bin2: np.ndarray) -> np.ndarray:
        return self.chrom_of(bin1) == self.chrom_of(bin2)

    def distance(self, bin1: np.ndarray, bin2: np.ndarray) -> np.ndarray:
        """Intra-chromosomal distance in bins; callers must mask to intra first."""
        bin1 = np.asarray(bin1, dtype=np.int64)
        bin2 = np.asarray(bin2, dtype=np.int64)
        return bin2 - bin1

    def block_key(self, bin1: np.ndarray, bin2: np.ndarray) -> np.ndarray:
        c1 = self.chrom_of(bin1)
        c2 = self.chrom_of(bin2)
        return c1 * self.n_chroms + c2

    def same_grid(self, other: "Grid") -> bool:
        return (
            self.resolution == other.resolution
            and self.chroms == other.chroms
            and self.chrom_lengths == other.chrom_lengths
            and self.nbins == other.nbins
            and np.array_equal(self.offsets, other.offsets)
        )


def open_cooler(coolfile, level: int):
    """Open an independent cooler handle for a level.

    Stats and normalization jobs run in worker threads/processes while the API
    is serving tiles.  HDF5 handles are not safe to share across those, so each
    background task opens its own read-only handle.
    """
    import cooler

    if level < 0 or level >= coolfile.n_levels:
        raise IndexError(f"Level {level} out of range for dataset {coolfile.name}")
    path = str(coolfile.filepath)
    if coolfile.is_multires:
        path = f"{path}::/resolutions/{coolfile.resolutions[level]}"
    return cooler.Cooler(path)


def close_cooler(c) -> None:
    """Close a cooler handle regardless of the cooler/h5py version."""
    for closer in (
        getattr(c, "close", None),
        lambda: c.root.file.close(),
        lambda: c.root.close(),
    ):
        if closer is None:
            continue
        try:
            closer()
            return
        except Exception:
            continue
