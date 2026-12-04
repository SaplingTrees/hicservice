from gzip import compress
from typing import Literal

import json
import math
import time

import numpy as np
from fastapi import HTTPException, Response
from pydantic import BaseModel

from cooler_file import TILE_SIZE, CoolFile
from data_manager import DataManager
from normalization.grid import Grid
from normalization.jobs import NormalizationJobManager, ValidationError
from normalization.stats import StatsManager, StatsNotReady


class NormalizeRequest(BaseModel):
    # The group of replicate datasets to normalize jointly.  All datasets must
    # share the same resolutions, matrix sizes and chromosomes at every level;
    # this is validated before the job is queued and again inside the worker.
    datasets: list[str]
    method: Literal["cyclic_loess", "fastlo", "hic_scale"]

    # Level indices (0 = coarsest), not resolution values.
    levels: list[int] | None = None

    iterations: int = 3
    span: float | None = None
    max_pool: float = 0.7
    loess_bins: int = 512
    universe: Literal["reference", "max"] = "max"
    scale_scope: Literal["block", "genome"] = "block"


def _tile_response(tile: np.ndarray, test: bool = False) -> Response:
    tile = tile.astype(np.float32, copy=False)
    max_value = float(tile.max()) if tile.size else 0.0
    if not math.isfinite(max_value) or max_value < 0.0:
        max_value = 0.0

    if test:
        return Response(
            content=json.dumps({"matrix": tile.tolist(), "max_value": max_value}),
            media_type="application/json",
        )

    compressed = compress(tile.tobytes(), compresslevel=1)
    return Response(
        content=compressed,
        media_type="application/octet-stream",
        headers={
            "Content-Encoding": "gzip",
            "Content-Length": str(len(compressed)),
            "X-Tile-Max-Value": f"{max_value:.9g}",
        },
    )


def _pad_tile(tile: np.ndarray) -> np.ndarray:
    height, width = tile.shape
    return np.pad(
        tile.astype(np.float32),
        ((0, max(0, TILE_SIZE - height)), (0, max(0, TILE_SIZE - width))),
        mode="constant",
        constant_values=-1,
    )


def create_api(
    app,
    settings,
    data_manager: DataManager,
    stats_manager: StatsManager,
    job_manager: NormalizationJobManager,
):
    grid_cache: dict[tuple[str, int], Grid] = {}

    def grid_for(dataset: CoolFile, level: int) -> Grid:
        key = (dataset.get_identifier(), level)
        cached = grid_cache.get(key)
        if cached is None:
            cached = Grid.from_cooler(dataset.open_cooler(level))
            grid_cache[key] = cached
        return cached

    @app.get("/datasets")
    def fetch_datasets():
        return data_manager.get_dataset_ids()

    @app.get("/")
    def help():
        return "TODO"

    @app.get("/info/{identifier}")
    def get_dataset_info(identifier: str):
        return data_manager.get_dataset_info(identifier)

    # Fetch tile data from a given dataset at selected level and tile coordinates
    # Importantly level zero == lowest detail (smallest total size)
    @app.get("/data/{identifier}/level/{level}/tile/{tile_x}/{tile_y}/balanced/{balanced}")
    def get_dataset_tile(identifier: str, level: int, tile_x: int, tile_y: int, balanced: bool, test=False):
        start = time.perf_counter()
        dataset = data_manager.get_dataset(identifier)
        tile = dataset.get_tile(level, tile_x, tile_y, balanced)
        end = time.perf_counter() - start
        print(f"Execution time: {end:.6f}s")
        return _tile_response(tile, test)

    @app.get("/data/{identifier}/level/{level}/xregion/{start_x}/{end_x}/yregion/{start_y}/{end_y}/balanced/{balanced}")
    def get_dataset_section(identifier: str, level: int, start_x: int, end_x: int, start_y: int, end_y: int, balanced: bool, test=False):
        dataset = data_manager.get_dataset(identifier)
        tile = dataset.get_region_pos(level, start_x, end_x, start_y, end_y, balanced)
        if test:
            return {"matrix": tile.tolist()}
        compressed = compress(tile.tobytes(), compresslevel=1)
        return Response(
            content=compressed,
            media_type="application/octet-stream",
            headers={
                "Content-Encoding": "gzip",
                "Content-Length": str(len(compressed)),
            }
        )

    @app.get("/chromosomes/{identifier}")
    def fetch_chromosome_annotations(identifier: str, level: int = 0, round: bool = False):
        dataset = data_manager.get_dataset(identifier)

        chrom_sizes = dataset.get_chromosome_annotations(level, round);
        res = dataset.resolutions[level]
        result = []
        total = 0

        for i, (name, size) in enumerate(chrom_sizes):
            start = total if i == 0 else total + res
            end = total + size
            result.append((name, start, end))
            total = end
        return result

    # ------------------------------------------------------------------
    # Statistics (computed once by the startup worker)
    # ------------------------------------------------------------------
    @app.get("/stats")
    def all_stats():
        return stats_manager.all_status()

    @app.get("/stats/{identifier}")
    def dataset_stats(identifier: str):
        try:
            dataset = data_manager.get_dataset(identifier)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Dataset {identifier!r} not found")

        state = stats_manager.status(identifier)
        levels = {}
        for level in range(dataset.n_levels):
            level_state = state["levels"].get(level, "pending")
            entry = {"state": level_state}
            if level_state == "ready":
                try:
                    entry.update(stats_manager.get(identifier, level).summary())
                except StatsNotReady:
                    entry["state"] = "pending"
                except Exception as exc:
                    entry["state"] = "error"
                    entry["error"] = f"{type(exc).__name__}: {exc}"
            levels[level] = entry
        return {
            "dataset": identifier,
            "state": state["state"],
            "error": state["error"],
            "resolutions": dataset.resolutions,
            "levels": levels,
        }

    # ------------------------------------------------------------------
    # Joint normalization: dedicated flow keyed by an array of dataset ids
    # ------------------------------------------------------------------
    @app.post("/normalize")
    def normalize(request: NormalizeRequest):
        dataset_ids = list(request.datasets)
        if len(dataset_ids) < 2:
            raise HTTPException(
                status_code=400, detail="At least two datasets are required"
            )
        if len(set(dataset_ids)) != len(dataset_ids):
            raise HTTPException(status_code=400, detail="Dataset ids must be unique")
        if request.iterations < 1:
            raise HTTPException(status_code=400, detail="iterations must be >= 1")
        if request.span is not None and not (0.0 < request.span <= 1.0):
            raise HTTPException(status_code=400, detail="span must be in (0, 1]")
        if not (0.0 < request.max_pool <= 1.0):
            raise HTTPException(status_code=400, detail="max_pool must be in (0, 1]")
        if request.loess_bins < 0:
            raise HTTPException(status_code=400, detail="loess_bins must be >= 0")

        params: dict = {
            "iterations": request.iterations,
            "universe": request.universe,
            "scale_scope": request.scale_scope,
        }
        if request.method == "cyclic_loess":
            params["span"] = request.span if request.span is not None else 0.5
        elif request.method == "fastlo":
            params["span"] = request.span if request.span is not None else 0.7
            params["max_pool"] = request.max_pool
            params["loess_bins"] = request.loess_bins
        else:
            params["span"] = request.span

        try:
            norm_id = job_manager.submit(
                dataset_ids=dataset_ids,
                method=request.method,
                levels=request.levels,
                params=params,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

        return {"normalization_id": norm_id, "status": "queued"}

    @app.get("/normalize/{norm_id}")
    def normalization_status(norm_id: str):
        try:
            return job_manager.status(norm_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Normalization {norm_id!r} not found")

    @app.get("/normalize/{norm_id}/dataset/{dataset_key}/level/{level}/tile/{tile_x}/{tile_y}")
    def normalized_tile(
        norm_id: str,
        dataset_key: str,
        level: int,
        tile_x: int,
        tile_y: int,
        test: bool = False,
    ):
        start = time.perf_counter()
        try:
            dataset = data_manager.get_dataset(dataset_key)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_key!r} not found")
        if level < 0 or level >= dataset.n_levels:
            raise HTTPException(status_code=404, detail=f"Level {level} out of range")

        try:
            delta = job_manager.get_delta(norm_id, dataset_key, level)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

        start_x = tile_x * TILE_SIZE
        start_y = tile_y * TILE_SIZE

        raw = dataset.create_tile(
            level, start_x, start_x + TILE_SIZE, start_y, start_y + TILE_SIZE, balanced=False
        )
        normalized = delta.apply(raw, start_x, start_y, grid_for(dataset, level))
        tile = _pad_tile(normalized)

        end = time.perf_counter() - start
        print(f"Normalized tile time: {end:.6f}s")
        return _tile_response(tile, test)
