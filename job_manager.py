import queue
import secrets
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class _Job:
    job_id: str
    key: tuple
    identifier: str
    status: str = "queued"
    result: Any = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    def snapshot(self) -> dict[str, Any]:
        snapshot = {
            "job_id": self.job_id,
            "identifier": self.identifier,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }
        if self.status == "done":
            snapshot["result"] = self.result
        elif self.status == "failed":
            snapshot["error"] = self.error
        return snapshot


class JobManager:
    """
    Runs long computations on background worker threads and lets clients poll for their
    results.

    A single HTTP request that waits tens of minutes for a reconstruction is cut off by
    reverse proxies long before it finishes (HTTP 504). Handing the work to a worker and
    answering the request at once keeps every request short, no matter how long the
    computation itself takes.

    Identical submissions (same key) share one job, so a double click or a retry while a
    computation is still running does not start it a second time. The worker threads are
    daemons so a server shutdown is not held up by a computation in progress.
    """

    def __init__(self, workers: int = 1, ttl_seconds: float = 3600.0, max_jobs: int = 256):
        if workers < 1:
            raise ValueError("workers has to be a positive number")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds has to be a positive number")

        self._ttl_seconds = ttl_seconds
        self._max_jobs = max_jobs
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}
        self._active_by_key: dict[tuple, str] = {}
        self._latest_by_key: dict[tuple, str] = {}
        self._queue: queue.Queue[tuple[str, Callable[[], Any]]] = queue.Queue()

        for index in range(workers):
            threading.Thread(
                target=self._worker_loop,
                name=f"compute-worker-{index}",
                daemon=True,
            ).start()

    def submit(self, key: tuple, identifier: str, task: Callable[[], Any]) -> tuple[dict[str, Any], bool]:
        """Queues `task` unless an equivalent job is already running or finished.

        Returns the job snapshot and whether a new job was started. The task's return
        value becomes the job's result; an exception marks the job as failed.
        """
        with self._lock:
            self._discard_expired()

            active_id = self._active_by_key.get(key)
            if active_id is not None:
                active = self._jobs.get(active_id)
                if active is not None:
                    return active.snapshot(), False
                self._active_by_key.pop(key, None)

            # A finished result is as good as a new one, and for these computations it may
            # have taken many minutes to produce.
            previous_id = self._latest_by_key.get(key)
            if previous_id is not None:
                previous = self._jobs.get(previous_id)
                if previous is not None and previous.status == "done":
                    return previous.snapshot(), False

            job = _Job(job_id=secrets.token_urlsafe(18), key=key, identifier=identifier)
            self._jobs[job.job_id] = job
            self._active_by_key[key] = job.job_id
            self._latest_by_key[key] = job.job_id
            self._trim()
            self._queue.put((job.job_id, task))
            return job.snapshot(), True

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._discard_expired()
            job = self._jobs.get(job_id)
            return job.snapshot() if job is not None else None

    def _worker_loop(self):
        while True:
            job_id, task = self._queue.get()
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    continue
                job.status = "running"
                job.started_at = time.time()
                key = job.key

            try:
                result = task()
            except BaseException as error:
                traceback.print_exc()
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is not None:
                        job.status = "failed"
                        job.error = str(error) or type(error).__name__
                        job.finished_at = time.time()
                        self._release_active(key, job_id)
            else:
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is not None:
                        job.status = "done"
                        job.result = result
                        job.finished_at = time.time()
                        self._release_active(key, job_id)

    def _release_active(self, key: tuple, job_id: str):
        if self._active_by_key.get(key) == job_id:
            del self._active_by_key[key]

    def _discard_expired(self):
        now = time.time()
        expired = [
            job_id
            for job_id, job in self._jobs.items()
            if job.finished_at is not None and now - job.finished_at > self._ttl_seconds
        ]
        for job_id in expired:
            self._remove(job_id)

    def _trim(self):
        # Only finished jobs can be evicted; running ones are still needed by their task.
        if len(self._jobs) <= self._max_jobs:
            return
        finished = sorted((job for job in self._jobs.values() if job.finished_at is not None), key=lambda job: job.finished_at)
        for job in finished:
            if len(self._jobs) <= self._max_jobs:
                break
            self._remove(job.job_id)

    def _remove(self, job_id: str):
        job = self._jobs.pop(job_id, None)
        if job is None:
            return
        self._release_active(job.key, job_id)
        if self._latest_by_key.get(job.key) == job_id:
            del self._latest_by_key[job.key]
