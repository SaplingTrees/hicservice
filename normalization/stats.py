"""Per-dataset / per-resolution statistics.

These are the data-wide constants the normalization methods and the renderer
need: total contacts, min/max, per-chromosome and per-distance aggregates.
They are computed once by a background worker at server startup and cached in
an HDF5 sidecar, so neither a tile request nor a normalization job rescans the
whole cooler for them.

The per-distance ``sum_log_by_d`` arrays are also the cyclic-loess input: after
this precompute, cyclic loess runs on a few thousand numbers per chromosome
instead of millions of pixels.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from .grid import Grid, close_cooler, open_cooler

STATS_FORMAT_VERSION = 1
DEFAULT_CHUNK = 2_000_000


class StatsNotReady(RuntimeError):
    pass


@dataclass
class ChromStats:
    name: str
    length: int
    nbins: int
    total: int
    nnz: int
    max_count: int
    nnz_by_d: np.ndarray
    sum_log_by_d: np.ndarray


@dataclass
class LevelStats:
    level: int
    resolution: int
    nbins: int
    total: int
    nnz: int
    max_count: int
    min_count: int
    chroms: list[ChromStats]
    trans_total: int
    trans_nnz: int
    trans_sum_log: float
    trans_pairs: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)

    @property
    def grid(self) -> Grid:
        return Grid(
            resolution=self.resolution,
            chroms=tuple(c.name for c in self.chroms),
            chrom_lengths=tuple(c.length for c in self.chroms),
            nbins=tuple(c.nbins for c in self.chroms),
            offsets=np.r_[0, np.cumsum([c.nbins for c in self.chroms])].astype(np.int64),
            total_bins=self.nbins,
        )

    def summary(self) -> dict:
        return {
            "level": self.level,
            "resolution": self.resolution,
            "nbins": self.nbins,
            "nnz": self.nnz,
            "total_contacts": self.total,
            "max_value": self.max_count,
            "min_value": self.min_count,
            "trans_nnz": self.trans_nnz,
            "trans_total": self.trans_total,
            "chromosomes": [
                {
                    "name": chrom.name,
                    "length": chrom.length,
                    "nbins": chrom.nbins,
                    "total_contacts": chrom.total,
                    "nnz": chrom.nnz,
                    "max_value": chrom.max_count,
                }
                for chrom in self.chroms
            ],
        }


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def compute_level_stats(c, level: int, chunk_size: int = DEFAULT_CHUNK) -> LevelStats:
    """Scan a cooler level once and produce all required aggregates."""
    grid = Grid.from_cooler(c)
    n_chrom = grid.n_chroms

    nnz_by_d = [np.zeros(n, dtype=np.int64) for n in grid.nbins]
    sum_log_by_d = [np.zeros(n, dtype=np.float64) for n in grid.nbins]
    chrom_total = np.zeros(n_chrom, dtype=np.int64)
    chrom_nnz = np.zeros(n_chrom, dtype=np.int64)
    chrom_max = np.zeros(n_chrom, dtype=np.int64)

    total = 0
    nnz = 0
    max_count = 0
    min_count = np.iinfo(np.int64).max

    trans_total = 0
    trans_nnz = 0
    trans_sum_log = 0.0
    trans_pairs: dict[tuple[int, int], list[int]] = {}

    pixels = c.root["pixels"]
    n_pixels = int(pixels["bin1_id"].shape[0])

    for start in range(0, n_pixels, chunk_size):
        end = min(start + chunk_size, n_pixels)
        bin1 = np.asarray(pixels["bin1_id"][start:end], dtype=np.int64)
        bin2 = np.asarray(pixels["bin2_id"][start:end], dtype=np.int64)
        count = np.asarray(pixels["count"][start:end], dtype=np.int64)

        keep = count > 0
        if not np.all(keep):
            bin1, bin2, count = bin1[keep], bin2[keep], count[keep]
        if len(count) == 0:
            continue

        log_count = np.log2(count.astype(np.float64) + 1.0)

        total += int(count.sum())
        nnz += int(len(count))
        max_count = max(max_count, int(count.max()))
        min_count = min(min_count, int(count.min()))

        chrom1 = grid.chrom_of(bin1)
        chrom2 = grid.chrom_of(bin2)
        intra = chrom1 == chrom2

        if np.any(intra):
            ii = np.flatnonzero(intra)
            cc = chrom1[ii]
            dist = bin2[ii] - bin1[ii]
            logs = log_count[ii]
            values = count[ii]
            for chrom in np.unique(cc):
                sel = cc == chrom
                d = dist[sel]
                n_bins = grid.nbins[int(chrom)]
                nnz_by_d[int(chrom)] += np.bincount(d, minlength=n_bins)[:n_bins]
                sum_log_by_d[int(chrom)] += np.bincount(
                    d, weights=logs[sel], minlength=n_bins
                )[:n_bins]
                chrom_total[int(chrom)] += int(values[sel].sum())
                chrom_nnz[int(chrom)] += int(sel.sum())
                chrom_max[int(chrom)] = max(chrom_max[int(chrom)], int(values[sel].max()))

        if np.any(~intra):
            jj = np.flatnonzero(~intra)
            values = count[jj]
            trans_total += int(values.sum())
            trans_nnz += int(len(jj))
            trans_sum_log += float(log_count[jj].sum())

            pair_key = chrom1[jj] * n_chrom + chrom2[jj]
            uniq, inverse = np.unique(pair_key, return_inverse=True)
            sums = np.bincount(inverse, weights=values.astype(np.float64))
            counts = np.bincount(inverse)
            for u, s, k in zip(uniq, sums, counts):
                key = (int(u) // n_chrom, int(u) % n_chrom)
                bucket = trans_pairs.setdefault(key, [0, 0])
                bucket[0] += int(s)
                bucket[1] += int(k)

    if nnz == 0:
        min_count = 0
    elif min_count == np.iinfo(np.int64).max:
        min_count = 0

    chroms = [
        ChromStats(
            name=grid.chroms[i],
            length=grid.chrom_lengths[i],
            nbins=grid.nbins[i],
            total=int(chrom_total[i]),
            nnz=int(chrom_nnz[i]),
            max_count=int(chrom_max[i]),
            nnz_by_d=nnz_by_d[i],
            sum_log_by_d=sum_log_by_d[i],
        )
        for i in range(n_chrom)
    ]

    return LevelStats(
        level=level,
        resolution=grid.resolution,
        nbins=grid.total_bins,
        total=total,
        nnz=nnz,
        max_count=max_count,
        min_count=int(min_count),
        chroms=chroms,
        trans_total=trans_total,
        trans_nnz=trans_nnz,
        trans_sum_log=trans_sum_log,
        trans_pairs={k: (v[0], v[1]) for k, v in trans_pairs.items()},
    )


def _write_level(group: h5py.Group, stats: LevelStats) -> None:
    group.attrs["level"] = stats.level
    group.attrs["resolution"] = stats.resolution
    group.attrs["nbins"] = stats.nbins
    group.attrs["total"] = stats.total
    group.attrs["nnz"] = stats.nnz
    group.attrs["max_count"] = stats.max_count
    group.attrs["min_count"] = stats.min_count

    chrom_group = group.create_group("chroms")
    for index, chrom in enumerate(stats.chroms):
        g = chrom_group.create_group(str(index))
        g.attrs["name"] = chrom.name
        g.attrs["length"] = chrom.length
        g.attrs["nbins"] = chrom.nbins
        g.attrs["total"] = chrom.total
        g.attrs["nnz"] = chrom.nnz
        g.attrs["max_count"] = chrom.max_count
        g.create_dataset("nnz_by_d", data=chrom.nnz_by_d)
        g.create_dataset("sum_log_by_d", data=chrom.sum_log_by_d)

    trans = group.create_group("trans")
    trans.attrs["total"] = stats.trans_total
    trans.attrs["nnz"] = stats.trans_nnz
    trans.attrs["sum_log"] = stats.trans_sum_log
    if stats.trans_pairs:
        keys = np.array(
            [c1 * len(stats.chroms) + c2 for (c1, c2) in stats.trans_pairs],
            dtype=np.int64,
        )
        totals = np.array([v[0] for v in stats.trans_pairs.values()], dtype=np.int64)
        counts = np.array([v[1] for v in stats.trans_pairs.values()], dtype=np.int64)
        trans.create_dataset("pair_keys", data=keys)
        trans.create_dataset("pair_totals", data=totals)
        trans.create_dataset("pair_nnz", data=counts)


def write_stats_file(path: Path, coolfile, levels: list[int]) -> None:
    """Compute and atomically write the stats sidecar for the given levels."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")

    source = Path(coolfile.filepath)
    with h5py.File(str(tmp), "w") as f:
        f.attrs["format_version"] = STATS_FORMAT_VERSION
        f.attrs["source"] = str(source)
        f.attrs["source_mtime"] = source.stat().st_mtime
        f.attrs["source_size"] = source.stat().st_size
        f.attrs["name"] = coolfile.name

        levels_group = f.require_group("levels")
        for level in levels:
            c = open_cooler(coolfile, level)
            try:
                stats = compute_level_stats(c, level)
            finally:
                close_cooler(c)
            _write_level(levels_group.create_group(str(level)), stats)

    os.replace(tmp, path)


def _load_level(group: h5py.Group) -> LevelStats:
    chrom_group = group["chroms"]
    chroms: list[ChromStats] = []
    indexes = sorted((int(k) for k in chrom_group.keys()))
    for index in indexes:
        g = chrom_group[str(index)]
        chroms.append(
            ChromStats(
                name=str(g.attrs["name"]),
                length=int(g.attrs["length"]),
                nbins=int(g.attrs["nbins"]),
                total=int(g.attrs["total"]),
                nnz=int(g.attrs["nnz"]),
                max_count=int(g.attrs["max_count"]),
                nnz_by_d=np.asarray(g["nnz_by_d"][:], dtype=np.int64),
                sum_log_by_d=np.asarray(g["sum_log_by_d"][:], dtype=np.float64),
            )
        )

    trans = group["trans"]
    pairs: dict[tuple[int, int], tuple[int, int]] = {}
    if "pair_keys" in trans:
        n_chrom = len(chroms)
        for key, total, count in zip(
            trans["pair_keys"][:], trans["pair_totals"][:], trans["pair_nnz"][:]
        ):
            pairs[(int(key) // n_chrom, int(key) % n_chrom)] = (int(total), int(count))

    return LevelStats(
        level=int(group.attrs["level"]),
        resolution=int(group.attrs["resolution"]),
        nbins=int(group.attrs["nbins"]),
        total=int(group.attrs["total"]),
        nnz=int(group.attrs["nnz"]),
        max_count=int(group.attrs["max_count"]),
        min_count=int(group.attrs["min_count"]),
        chroms=chroms,
        trans_total=int(trans.attrs["total"]),
        trans_nnz=int(trans.attrs["nnz"]),
        trans_sum_log=float(trans.attrs["sum_log"]),
        trans_pairs=pairs,
    )


def read_stats_file(path: Path, coolfile) -> dict[int, LevelStats]:
    result: dict[int, LevelStats] = {}
    source = Path(coolfile.filepath)
    with h5py.File(str(path), "r") as f:
        if int(f.attrs.get("format_version", -1)) != STATS_FORMAT_VERSION:
            raise ValueError("stale stats format")
        if (
            str(f.attrs.get("source", "")) != str(source)
            or float(f.attrs.get("source_mtime", -1)) != source.stat().st_mtime
            or int(f.attrs.get("source_size", -1)) != source.stat().st_size
        ):
            raise ValueError("stale stats cache")
        for key in f["levels"].keys():
            result[int(key)] = _load_level(f["levels"][key])
    return result


@dataclass
class DatasetStatsState:
    state: str = "pending"  # pending | running | ready | error
    levels: dict[int, str] = field(default_factory=dict)
    error: str | None = None


class StatsManager:
    """Owns the stats cache and the startup background scan."""

    def __init__(self, data_manager, settings):
        self.data_manager = data_manager
        self.settings = settings
        self.stats_dir = Path(settings.stats_dir)
        self.stats_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[tuple[str, int], LevelStats] = {}
        self._states: dict[str, DatasetStatsState] = {}
        self._lock = threading.RLock()
        self._file_lock = threading.RLock()
        self._key_locks: dict[tuple[str, int], threading.Lock] = {}
        self._thread: threading.Thread | None = None

    # -- status ---------------------------------------------------------
    def _state(self, dataset_id: str) -> DatasetStatsState:
        with self._lock:
            if dataset_id not in self._states:
                self._states[dataset_id] = DatasetStatsState(
                    levels={level: "pending" for level in range(self.data_manager.get_dataset(dataset_id).n_levels)}
                )
            return self._states[dataset_id]

    def status(self, dataset_id: str) -> dict:
        state = self._state(dataset_id)
        return {
            "dataset": dataset_id,
            "state": state.state,
            "levels": dict(state.levels),
            "error": state.error,
        }

    def all_status(self) -> dict:
        return {
            dataset_id: self.status(dataset_id)
            for dataset_id in self.data_manager.get_dataset_ids()
        }

    # -- startup --------------------------------------------------------
    def start_background(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run_startup_scan, name="hicservice-stats", daemon=True
        )
        self._thread.start()

    def _run_startup_scan(self) -> None:
        for dataset_id in self.data_manager.get_dataset_ids():
            state = self._state(dataset_id)
            state.state = "running"
            try:
                self.ensure_all(dataset_id)
                state.state = "ready"
            except Exception as exc:  # keep the server alive
                state.state = "error"
                state.error = f"{type(exc).__name__}: {exc}"

    def ensure_all(self, dataset_id: str) -> None:
        """Compute every missing level of one dataset and write the sidecar once."""
        dataset = self.data_manager.get_dataset(dataset_id)
        path = self._stats_path(dataset_id)

        loaded: dict[int, LevelStats] = {}
        if path.exists():
            try:
                with self._file_lock:
                    loaded = read_stats_file(path, dataset)
            except Exception:
                loaded = {}

        merged = dict(loaded)
        with self._lock:
            for (ds, level), stats in self._cache.items():
                if ds == dataset_id:
                    merged[level] = stats

        computed = False
        for level in range(dataset.n_levels):
            if level not in merged:
                c = open_cooler(dataset, level)
                try:
                    merged[level] = compute_level_stats(c, level)
                finally:
                    close_cooler(c)
                computed = True

        if computed or not path.exists():
            self._write_merged(path, dataset, merged)

        with self._lock:
            for level, stats in merged.items():
                self._cache[(dataset_id, level)] = stats
            state = self._state(dataset_id)
            state.levels = {level: "ready" for level in range(dataset.n_levels)}

    # -- access ---------------------------------------------------------
    def _stats_path(self, dataset_id: str) -> Path:
        return self.stats_dir / f"{_safe_name(dataset_id)}.stats.h5"

    def _key_lock(self, dataset_id: str, level: int) -> threading.Lock:
        key = (dataset_id, level)
        with self._lock:
            if key not in self._key_locks:
                self._key_locks[key] = threading.Lock()
            return self._key_locks[key]

    def ensure(self, dataset_id: str, level: int) -> LevelStats:
        """Return stats for a level, computing and caching them if needed."""
        with self._lock:
            if (dataset_id, level) in self._cache:
                return self._cache[(dataset_id, level)]

        lock = self._key_lock(dataset_id, level)
        with lock:
            with self._lock:
                if (dataset_id, level) in self._cache:
                    return self._cache[(dataset_id, level)]

            state = self._state(dataset_id)
            state.levels[level] = "running"
            dataset = self.data_manager.get_dataset(dataset_id)
            path = self._stats_path(dataset_id)

            loaded: dict[int, LevelStats] = {}
            if path.exists():
                try:
                    with self._file_lock:
                        loaded = read_stats_file(path, dataset)
                except Exception:
                    loaded = {}

            if level in loaded:
                stats = loaded[level]
            else:
                # Keep already-cached levels and recompute the missing one.
                merged = dict(loaded)
                merged.update(
                    {
                        lvl: s
                        for (ds, lvl), s in self._cache.items()
                        if ds == dataset_id
                    }
                )
                c = open_cooler(dataset, level)
                try:
                    stats = compute_level_stats(c, level)
                finally:
                    close_cooler(c)
                merged[level] = stats
                self._write_merged(path, dataset, merged)

            with self._lock:
                self._cache[(dataset_id, level)] = stats
                state.levels[level] = "ready"
            return stats

    def _write_merged(self, path: Path, dataset, levels: dict[int, LevelStats]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
        source = Path(dataset.filepath)
        with self._file_lock:
            with h5py.File(str(tmp), "w") as f:
                f.attrs["format_version"] = STATS_FORMAT_VERSION
                f.attrs["source"] = str(source)
                f.attrs["source_mtime"] = source.stat().st_mtime
                f.attrs["source_size"] = source.stat().st_size
                f.attrs["name"] = dataset.name
                levels_group = f.require_group("levels")
                for level, stats in levels.items():
                    _write_level(levels_group.create_group(str(level)), stats)
            os.replace(tmp, path)

    def get(self, dataset_id: str, level: int) -> LevelStats:
        with self._lock:
            stats = self._cache.get((dataset_id, level))
        if stats is not None:
            return stats
        path = self._stats_path(dataset_id)
        dataset = self.data_manager.get_dataset(dataset_id)
        if path.exists():
            try:
                with self._file_lock:
                    loaded = read_stats_file(path, dataset)
                if level in loaded:
                    with self._lock:
                        self._cache[(dataset_id, level)] = loaded[level]
                        self._state(dataset_id).levels[level] = "ready"
                    return loaded[level]
            except Exception:
                pass
        raise StatsNotReady(
            f"Statistics for dataset {dataset_id} level {level} are still being computed"
        )

    def wait_for(self, dataset_ids: list[str], levels: list[int], timeout: float | None = None) -> None:
        """Block until every requested (dataset, level) is ready (or raise)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        for dataset_id in dataset_ids:
            for level in levels:
                while True:
                    try:
                        self.ensure(dataset_id, level)
                        break
                    except StatsNotReady:
                        if deadline is not None and time.monotonic() > deadline:
                            raise TimeoutError(f"Timed out waiting for stats: {dataset_id} level {level}")
                        time.sleep(0.25)
