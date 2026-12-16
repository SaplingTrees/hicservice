import sys
from pathlib import Path

from data_manager import DataManager
from data_store import ReconstructionDataStore
from settings import Settings
from gzip import compress
from fastapi import Response, Depends, HTTPException, Request, UploadFile, File
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from graph_layouting import compute_graph_layout
from job_manager import JobManager
from pastis_reconstruction import SUPPORTED_TYPES, reconstruct_3d
from upload_security import (
    assert_stored_outside_webroot,
    check_declared_size,
    check_upload_request,
    discard_stale_uploads,
    safe_upload_name,
    staging_path,
    store_upload,
)

def create_api(app, settings: Settings, data_manager: DataManager, storage_manager: ReconstructionDataStore):
    assert_stored_outside_webroot(app, [settings.data_dir, settings.temp_data_dir])
    discard_stale_uploads([settings.data_dir, settings.temp_data_dir])

    jobs = JobManager(workers=settings.job_workers, ttl_seconds=settings.job_ttl_seconds)

    security = HTTPBearer(auto_error=False)

    def completed_snapshot(identifier: str, result):
        return {"job_id": None, "identifier": identifier, "status": "done", "result": result}

    def get_authorized_job(job_id: str, group):
        snapshot = jobs.get(job_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="No such job.")
        # Same visibility rule as the dataset endpoints, so a job id is no way around a
        # dataset that belongs to another group.
        data_manager.get_dataset(snapshot["identifier"], group)
        return snapshot

    def matrix_response(tile, request: Request):
        """
        Sends a matrix as raw numbers in the server's native byte order instead of a JSON
        list of lists. The browser decodes it straight into a typed array, which avoids
        marshalling millions of numbers through JSON text. Dtype, order and shape travel in
        headers so the body needs no envelope; Content-Encoding lets the browser decompress
        in transit.
        """
        payload = tile.tobytes(order="C")
        rows, cols = tile.shape
        headers = {
            "X-Matrix-Dtype": tile.dtype.name,
            "X-Matrix-Order": "C",
            "X-Matrix-Byteorder": sys.byteorder,
            "X-Matrix-Shape": f"{rows},{cols}",
        }
        # Mirror the same information in Content-Type parameters. Unlike the X-* headers,
        # Content-Type is readable across origins without Access-Control-Expose-Headers, so
        # the client can still decode the body if a proxy or an older CORS setup hides them.
        media_type = f"application/octet-stream; dtype={tile.dtype.name}; shape={rows}x{cols}; byteorder={sys.byteorder}"

        # Only use a content coding the caller advertised. Browsers always do; a script
        # using a plain HTTP client may not, and would otherwise receive opaque gzip bytes.
        if "gzip" in (request.headers.get("accept-encoding") or "").lower():
            compressed = compress(payload, compresslevel=settings.gzip_level)
            headers["Content-Encoding"] = "gzip"
            headers["Content-Length"] = str(len(compressed))
            return Response(content=compressed, media_type=media_type, headers=headers)

        headers["Content-Length"] = str(len(payload))
        return Response(content=payload, media_type=media_type, headers=headers)

    def authenticate(credentials: HTTPAuthorizationCredentials | None = Depends(security)):
        if credentials is None:
            return None
        return data_manager.get_group_from_pw(credentials.credentials)
    
    @app.get("/auth")
    def check_passcode(credentials: HTTPAuthorizationCredentials | None = Depends(security)):
        if credentials is None:
            raise HTTPException(status_code=401, detail="No passcode provided.")
        group = data_manager.get_group_from_pw(credentials.credentials)
        if group is None:
            raise HTTPException(status_code=403, detail="Unrecognised passcode.")
        return {"group": group}

    @app.get("/datasets")
    def fetch_datasets(group=Depends(authenticate)):
        return data_manager.get_dataset_ids(group)

    @app.get("/")
    def help():
        return "TODO"

    @app.get("/info/{identifier}")
    def get_dataset_info(identifier: str, group=Depends(authenticate)):
        return data_manager.get_dataset_info(identifier, group)

    @app.post("/upload")
    async def upload_dataset(
        request: Request,
        file: UploadFile = File(...),
        temporary: bool = True,
        group=Depends(authenticate),
    ):
        if not settings.allow_uploads:
            raise HTTPException(status_code=403, detail="Uploads are disabled on this server.")

        check_upload_request(request, settings.allowed_origin_patterns)

        # Sanitised and length-checked before the extension is read, so the extension that gets
        # approved is the one belonging to the name that will actually be stored.
        stem, suffix = safe_upload_name(file.filename, settings.max_filename_length)
        max_bytes = settings.max_upload_mb * 1024 * 1024
        check_declared_size(request.headers.get("content-length"), max_bytes)

        staging_dir = settings.temp_data_dir if temporary else settings.data_dir
        Path(staging_dir).mkdir(parents=True, exist_ok=True)
        staging = staging_path(staging_dir)
        try:
            await store_upload(file, staging, max_bytes)
        except BaseException:
            staging.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

        try:
            target = data_manager.find_free_filename(stem, suffix, temporary)
            staging.replace(target)
        except BaseException:
            staging.unlink(missing_ok=True)
            raise
        dataset, passkey = data_manager.register(target, group, temporary)

        return {
            "identifier": dataset.get_identifier(),
            "info": dataset.get_info(),
            "passkey": passkey,
        }

    # Fetch tile data from a given dataset at selected level and tile coordinates
    # Importantly level zero == lowest detail (smallest total size)
    @app.get("/data/{identifier}/level/{level}/tile/{tile_x}/{tile_y}/balanced/{balanced}")
    def get_dataset_tile(request: Request, identifier: str, level: int, tile_x: int, tile_y: int, balanced: bool, test=False, group=Depends(authenticate)):
        dataset = data_manager.get_dataset(identifier, group)
        tile = dataset.get_tile(level, tile_x, tile_y, balanced)
        #print(tile)
        if test:
            return {"matrix": tile.tolist()}
        return matrix_response(tile, request)
    
    @app.get("/data/{identifier}/level/{level}/xregion/{start_x}/{end_x}/yregion/{start_y}/{end_y}/balanced/{balanced}")
    def get_dataset_section(request: Request, identifier: str, level: int, start_x: int, end_x: int, start_y: int, end_y: int, balanced: bool, test=False, group=Depends(authenticate)):
        dataset = data_manager.get_dataset(identifier, group)
        tile = dataset.get_region_pos(level, start_x, end_x, start_y, end_y, balanced)
        #print(tile)
        if test:
            return {"matrix": tile.tolist()}
        return matrix_response(tile, request)
    
    @app.get("/chromosomes/{identifier}")
    def fetch_chromosome_annotations(identifier: str, level: int = 0, round: bool = False, group=Depends(authenticate)):
        dataset = data_manager.get_dataset(identifier, group)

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

    @app.get("/graph/{identifier}/level/{level}/type/{type}/position/{start}/{end}/balanced/{balanced}")
    def calculate_graph_layout(identifier: str, level: int, type: str, start: int, end: int, balanced: bool, infer_distances: bool=True, freq_filter: float=0, dist_filter: float = -1, close_weight: int = 3, group=Depends(authenticate)):
        dataset = data_manager.get_dataset(identifier, group)
        if settings.use_storage and storage_manager.graph_exists(identifier, level, type, start, end, balanced, infer_distances, freq_filter, dist_filter, close_weight):
            return storage_manager.load_graph(identifier, level, type, start, end, balanced, infer_distances, freq_filter, dist_filter, close_weight)

        matrix = dataset.get_region_pos(level, start, end, start, end, balanced)
        positions = compute_graph_layout(matrix, type, infer_distances=infer_distances, freq_filter=freq_filter, dist_filter=(None if dist_filter <= 0 else dist_filter), mod_weight=close_weight)
        result = [[key, pos[0], pos[1]] for key, pos in positions.items()]
        if (settings.use_storage):
            storage_manager.store_graph(result, identifier, level, type, start, end, balanced, infer_distances, freq_filter, dist_filter, close_weight)
        return result

    @app.get("/reconstruct/{identifier}/level/{level}/type/{type}/position/{start}/{end}/balanced/{balanced}")
    def calculate_reconstruction(identifier: str, level: int, type: str, start: int, end: int, balanced: bool, group=Depends(authenticate)):
        dataset = data_manager.get_dataset(identifier, group)
        if settings.use_storage and storage_manager.reconstruction_exists(identifier, level, type, start, end, balanced):
            return storage_manager.load_reconstruction(identifier, level, type, start, end, balanced)

        matrix = dataset.get_region_pos(level, start, end, start, end, balanced)
        reconstruction = reconstruct_3d(matrix, type)
        if (settings.use_storage):
            storage_manager.store_reconstruction(reconstruction, identifier, level, type, start, end, balanced)
        return reconstruction

    # Long-running computations are submitted with POST, which answers immediately with a
    # job snapshot; the client polls the matching /jobs/{job_id} endpoint. A request that
    # stayed open for the whole computation would hit the reverse proxy's timeout (504).
    # The GET endpoints above stay synchronous for older clients.

    @app.post("/graph/{identifier}/level/{level}/type/{type}/position/{start}/{end}/balanced/{balanced}")
    def start_graph_layout(response: Response, identifier: str, level: int, type: str, start: int, end: int, balanced: bool, infer_distances: bool=True, freq_filter: float=0, dist_filter: float = -1, close_weight: int = 3, group=Depends(authenticate)):
        dataset = data_manager.get_dataset(identifier, group)
        if settings.use_storage and storage_manager.graph_exists(identifier, level, type, start, end, balanced, infer_distances, freq_filter, dist_filter, close_weight):
            return completed_snapshot(identifier, storage_manager.load_graph(identifier, level, type, start, end, balanced, infer_distances, freq_filter, dist_filter, close_weight))

        def task():
            matrix = dataset.get_region_pos(level, start, end, start, end, balanced)
            positions = compute_graph_layout(matrix, type, infer_distances=infer_distances, freq_filter=freq_filter, dist_filter=(None if dist_filter <= 0 else dist_filter), mod_weight=close_weight)
            result = [[key, pos[0], pos[1]] for key, pos in positions.items()]
            if settings.use_storage:
                storage_manager.store_graph(result, identifier, level, type, start, end, balanced, infer_distances, freq_filter, dist_filter, close_weight)
            return result

        key = ("graph", identifier, level, type, start, end, bool(balanced), bool(infer_distances), float(freq_filter), float(dist_filter), float(close_weight))
        snapshot, _ = jobs.submit(key, identifier, task)
        if snapshot["status"] in ("queued", "running"):
            response.status_code = 202
        return snapshot

    @app.get("/graph/jobs/{job_id}")
    def get_graph_job(job_id: str, group=Depends(authenticate)):
        return get_authorized_job(job_id, group)

    @app.post("/reconstruct/{identifier}/level/{level}/type/{type}/position/{start}/{end}/balanced/{balanced}")
    def start_reconstruction(response: Response, identifier: str, level: int, type: str, start: int, end: int, balanced: bool, group=Depends(authenticate)):
        dataset = data_manager.get_dataset(identifier, group)
        if type not in SUPPORTED_TYPES:
            raise HTTPException(status_code=400, detail=f"Reconstruction type {type} not supported.")
        if settings.use_storage and storage_manager.reconstruction_exists(identifier, level, type, start, end, balanced):
            return completed_snapshot(identifier, storage_manager.load_reconstruction(identifier, level, type, start, end, balanced))

        def task():
            matrix = dataset.get_region_pos(level, start, end, start, end, balanced)
            reconstruction = reconstruct_3d(matrix, type)
            if settings.use_storage:
                storage_manager.store_reconstruction(reconstruction, identifier, level, type, start, end, balanced)
            return reconstruction

        key = ("reconstruct", identifier, level, type, start, end, bool(balanced))
        snapshot, _ = jobs.submit(key, identifier, task)
        if snapshot["status"] in ("queued", "running"):
            response.status_code = 202
        return snapshot

    @app.get("/reconstruct/jobs/{job_id}")
    def get_reconstruction_job(job_id: str, group=Depends(authenticate)):
        return get_authorized_job(job_id, group)

