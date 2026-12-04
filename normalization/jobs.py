"""Normalization jobs: validation, orchestration and result lookup.

The HTTP endpoint only validates metadata and queues a job.  The actual work
runs in a bounded set of daemon threads, because a whole-genome high-resolution
normalization can take minutes and must not block uvicorn.  (Daemon threads,
rather than a process pool, avoid Windows spawn re-importing the FastAPI app and
let the server exit without waiting for a long job.)  Progress and results are
persisted under ``normalizations/<id>/`` so a status request never depends on
in-process state.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .fastlo import fastlo
from .grid import Grid, close_cooler, open_cooler
from .methods import cyclic_loess, hic_scale
from .stats import (
    StatsNotReady,
    compute_level_stats,
    read_stats_file,
)
from .store import (
    DELTA_FORMAT_VERSION,
    DeltaFile,
    write_distance_file,
    write_pixel_file,
    write_scale_file,
)

Method = Literal["cyclic_loess", "fastlo", "hic_scale"]


class ValidationError(ValueError):
    pass


@dataclass
class DatasetRef:
    """Picklable description of a CoolFile for worker processes."""

    dataset_id: str
    filepath: str
    is_multires: bool
    resolutions: list[int]
    sizes: list[int]
    chromosomes: dict[str, int]
    n_levels: int

    @property
    def name(self) -> str:
        return Path(self.filepath).stem

    def to_dict(self) -> dict:
        return {
            "dataset_id": self.dataset_id,
            "filepath": self.filepath,
            "is_multires": self.is_multires,
            "resolutions": self.resolutions,
            "sizes": self.sizes,
            "chromosomes": self.chromosomes,
            "n_levels": self.n_levels,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DatasetRef":
        return cls(**data)


def dataset_ref(dataset) -> DatasetRef:
    return DatasetRef(
        dataset_id=dataset.get_identifier(),
        filepath=str(dataset.filepath),
        is_multires=bool(dataset.is_multires),
        resolutions=list(dataset.resolutions),
        sizes=list(dataset.sizes),
        chromosomes=dict(dataset.chromosomes),
        n_levels=int(dataset.n_levels),
    )


def validate_metadata(datasets: list[DatasetRef], levels: list[int] | None) -> list[int]:
    """Cheap check before queueing: same resolution list, size and chromosomes."""
    if len(datasets) < 2:
        raise ValidationError("At least two datasets are required for joint normalization")

    base = datasets[0]
    for other in datasets[1:]:
        if other.n_levels != base.n_levels:
            raise ValidationError(
                f"Datasets have different level counts: {base.dataset_id} has "
                f"{base.n_levels}, {other.dataset_id} has {other.n_levels}"
            )
        if other.resolutions != base.resolutions:
            raise ValidationError(
                f"Datasets have different resolutions: {base.dataset_id}="
                f"{base.resolutions}, {other.dataset_id}={other.resolutions}"
            )
        if other.sizes != base.sizes:
            raise ValidationError(
                f"Datasets have different matrix sizes: {base.dataset_id}="
                f"{base.sizes}, {other.dataset_id}={other.sizes}"
            )
        if list(other.chromosomes.items()) != list(base.chromosomes.items()):
            raise ValidationError(
                f"Datasets have different chromosomes: {base.dataset_id} and "
                f"{other.dataset_id}. Joint normalization requires identical "
                f"chromosome names, order and lengths."
            )

    if levels is None:
        return list(range(base.n_levels))
    levels = sorted(set(int(level) for level in levels))
    for level in levels:
        if level < 0 or level >= base.n_levels:
            raise ValidationError(
                f"Level {level} is out of range for {base.dataset_id} "
                f"(0..{base.n_levels - 1})"
            )
    return levels


def validate_grids(refs: list[DatasetRef], level: int) -> Grid:
    """Full check in the worker: bin offsets and resolution must also agree."""
    grids = []
    for ref in refs:
        c = open_cooler(ref, level)
        try:
            grids.append(Grid.from_cooler(c))
        finally:
            close_cooler(c)
    base = grids[0]
    for ref, grid in zip(refs[1:], grids[1:]):
        if not base.same_grid(grid):
            raise ValidationError(
                f"Dataset {ref.dataset_id} does not share the bin grid of "
                f"{refs[0].dataset_id} at level {level}. Check resolution and "
                f"chromosome bin offsets."
            )
    return base


def _load_stats(ref: DatasetRef, level: int, stats_dir: Path):
    path = stats_dir / f"{_safe(ref.dataset_id)}.stats.h5"
    if path.exists():
        try:
            loaded = read_stats_file(path, ref)
            if level in loaded:
                return loaded[level]
        except Exception:
            pass
    c = open_cooler(ref, level)
    try:
        return compute_level_stats(c, level)
    finally:
        close_cooler(c)


def _safe(value: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_normalization_job(spec: dict) -> None:
    """Worker entry point.  Never raises: failures are written to the manifest."""
    norm_id = spec["normalization_id"]
    root = Path(spec["normalization_dir"]) / norm_id
    manifest_path = root / "manifest.json"
    manifest = {
        "normalization_id": norm_id,
        "status": "running",
        "method": spec["method"],
        "datasets": spec["dataset_ids"],
        "levels": spec["levels"],
        "params": spec["params"],
        "started_at": time.time(),
        "completed_levels": [],
        "error": None,
    }
    _write_manifest(manifest_path, manifest)

    try:
        refs = [DatasetRef.from_dict(d) for d in spec["datasets"]]
        levels = validate_metadata(refs, spec["levels"])
        params = dict(spec["params"])
        stats_dir = Path(spec["stats_dir"])
        method = spec["method"]

        for level in levels:
            grid = validate_grids(refs, level)
            stats = [_load_stats(ref, level, stats_dir) for ref in refs]

            if method == "cyclic_loess":
                result = cyclic_loess(
                    stats,
                    iterations=params.get("iterations", 3),
                    span=params.get("span", 0.5),
                    universe=params.get("universe", "max"),
                )
                for s, ref in enumerate(refs):
                    path = root / _safe(ref.dataset_id) / f"level_{level}.h5"
                    write_distance_file(
                        path,
                        method=method,
                        level=level,
                        stats=stats[s],
                        chrom_deltas=[result.chrom[c][s] for c in range(len(result.chrom))],
                        trans_delta=float(result.trans[s]),
                        params=params,
                    )
            elif method == "hic_scale":
                result = hic_scale(stats, scope=params.get("scale_scope", "block"))
                for s, ref in enumerate(refs):
                    path = root / _safe(ref.dataset_id) / f"level_{level}.h5"
                    write_scale_file(
                        path,
                        method=method,
                        level=level,
                        stats=stats[s],
                        chrom_scales=[result.chrom[c][s] for c in range(len(result.chrom))],
                        trans_scale=float(result.trans[s]),
                        params=params,
                    )
            elif method == "fastlo":
                results = fastlo(
                    refs,
                    level,
                    stats,
                    iterations=params.get("iterations", 3),
                    span=params.get("span", 0.7),
                    max_pool=params.get("max_pool", 0.7),
                    loess_bins=params.get("loess_bins", 512),
                )
                for s, ref in enumerate(refs):
                    path = root / _safe(ref.dataset_id) / f"level_{level}.h5"
                    write_pixel_file(
                        path,
                        method=method,
                        level=level,
                        stats=stats[s],
                        indptr=results[s].indptr,
                        indices=results[s].indices,
                        data=results[s].data,
                        params=params,
                    )
            else:
                raise ValidationError(f"Unsupported method {method!r}")

            manifest["completed_levels"].append(level)
            manifest["grid"] = {
                "level": level,
                "resolution": grid.resolution,
                "nbins": grid.total_bins,
            }
            _write_manifest(manifest_path, manifest)

        manifest["status"] = "done"
        manifest["finished_at"] = time.time()
        _write_manifest(manifest_path, manifest)

    except Exception as exc:  # noqa: BLE001 - report every failure to the client
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["finished_at"] = time.time()
        try:
            _write_manifest(manifest_path, manifest)
        except Exception:
            pass


class NormalizationJobManager:
    def __init__(self, data_manager, stats_manager, settings):
        self.data_manager = data_manager
        self.stats_manager = stats_manager
        self.settings = settings
        self.root = Path(settings.normalization_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue = queue.Queue()
        self._workers: list[threading.Thread] = []
        self._stop = threading.Event()
        self._worker_lock = threading.Lock()
        self._delta_cache: dict[tuple[str, str, int], DeltaFile] = {}

    def _ensure_workers(self) -> None:
        # Daemon threads avoid the Windows process-spawn problem (a process
        # worker would import the FastAPI main module and re-open every cooler)
        # and let the server shut down even if a long job is running.
        with self._worker_lock:
            if self._workers:
                return
            count = max(1, int(getattr(self.settings, "normalization_workers", 1)))
            for index in range(count):
                thread = threading.Thread(
                    target=self._worker_loop,
                    name=f"hicservice-normalization-{index}",
                    daemon=True,
                )
                thread.start()
                self._workers.append(thread)

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                spec = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                run_normalization_job(spec)
            except Exception:
                # run_normalization_job normally records its own failure; this
                # keeps the worker alive if even that bookkeeping fails.
                pass
            finally:
                self._queue.task_done()

    def submit(self, dataset_ids: list[str], method: Method, levels, params: dict) -> str:
        refs = []
        for dataset_id in dataset_ids:
            dataset = self.data_manager.get_dataset(dataset_id)
            if dataset is None:
                raise ValidationError(f"Unknown dataset {dataset_id!r}")
            refs.append(dataset_ref(dataset))

        resolved_levels = validate_metadata(refs, levels)
        norm_id = uuid.uuid4().hex
        root = self.root / norm_id
        root.mkdir(parents=True, exist_ok=True)

        spec = {
            "normalization_id": norm_id,
            "normalization_dir": str(self.root),
            "stats_dir": str(self.stats_manager.stats_dir),
            "dataset_ids": dataset_ids,
            "datasets": [ref.to_dict() for ref in refs],
            "method": method,
            "levels": resolved_levels,
            "params": params,
        }
        _write_manifest(
            root / "manifest.json",
            {
                "normalization_id": norm_id,
                "status": "queued",
                "method": method,
                "datasets": dataset_ids,
                "levels": resolved_levels,
                "params": params,
                "completed_levels": [],
                "error": None,
            },
        )
        self._ensure_workers()
        self._queue.put(spec)
        return norm_id

    def _manifest_path(self, norm_id: str) -> Path:
        return self.root / norm_id / "manifest.json"

    def status(self, norm_id: str) -> dict:
        path = self._manifest_path(norm_id)
        if not path.exists():
            raise KeyError(norm_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def delta_path(self, norm_id: str, dataset_id: str, level: int) -> Path:
        manifest = self.status(norm_id)
        if manifest.get("status") != "done":
            raise RuntimeError(
                f"Normalization {norm_id} is {manifest.get('status')}, not done"
            )
        if level not in manifest.get("levels", []):
            raise KeyError(f"Level {level} was not normalized")
        return self.root / norm_id / _safe(dataset_id) / f"level_{level}.h5"

    def get_delta(self, norm_id: str, dataset_id: str, level: int) -> DeltaFile:
        key = (norm_id, dataset_id, level)
        cached = self._delta_cache.get(key)
        if cached is not None:
            return cached
        path = self.delta_path(norm_id, dataset_id, level)
        if not path.exists():
            raise FileNotFoundError(path)
        delta = DeltaFile(path)
        self._delta_cache[key] = delta
        return delta

    def shutdown(self) -> None:
        self._stop.set()
