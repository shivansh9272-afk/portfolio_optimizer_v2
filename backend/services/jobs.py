"""
jobs.py
-------
Background jobs (price downloads, model training, re-scoring) with progress
reporting, so the API stays responsive while heavy work runs.

Each job runs in a worker thread; the frontend polls /api/jobs (or reads the
status the WebSocket pushes) to show a progress bar. Only one job per `kind`
runs at a time - asking for a second one returns the running job.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger(__name__)


@dataclass
class Job:
    id: str
    kind: str
    title: str
    status: str = "queued"           # queued | running | succeeded | failed | cancelled
    progress: float = 0.0
    message: str = ""
    result: dict | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def update(self, progress: float | None = None, message: str | None = None) -> None:
        if progress is not None:
            self.progress = float(min(max(progress, 0.0), 1.0))
        if message is not None:
            self.message = message

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
                "progress": round(self.progress, 4), "message": self.message, "error": self.error,
                "result": self.result, "created_at": self.created_at, "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed": round((self.finished_at or time.time()) - self.started_at, 1) if self.started_at else 0}


class JobManager:
    def __init__(self, max_workers: int = 2):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, title: str, fn: Callable[[Job], dict | None],
               on_done: Callable[[Job], None] | None = None) -> Job:
        """Start `fn(job)` in the background unless a job of the same kind is active."""
        with self._lock:
            for j in self._jobs.values():
                if j.kind == kind and j.status in ("queued", "running"):
                    return j
            job = Job(id=uuid.uuid4().hex[:12], kind=kind, title=title)
            self._jobs[job.id] = job

        def runner():
            job.status, job.started_at = "running", time.time()
            try:
                job.result = fn(job) or {}
                job.status = "cancelled" if job.cancel_event.is_set() else "succeeded"
                job.progress = 1.0 if job.status == "succeeded" else job.progress
            except Exception as exc:
                if job.cancel_event.is_set():
                    job.status, job.error = "cancelled", "Cancelled by user"
                else:
                    job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
                    log.error("Job %s (%s) failed:\n%s", job.title, job.id, traceback.format_exc())
            finally:
                job.finished_at = time.time()
                if on_done:
                    try:
                        on_done(job)
                    except Exception:
                        log.exception("on_done hook failed for job %s", job.id)

        self._pool.submit(runner)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def active(self, kind: str | None = None) -> list[Job]:
        return [j for j in self._jobs.values() if j.status in ("queued", "running") and (kind is None or j.kind == kind)]

    def list(self, limit: int = 20) -> list[dict]:
        jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        return [j.to_dict() for j in jobs[:limit]]

    def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job and job.status in ("queued", "running"):
            job.cancel_event.set()
            job.message = "Cancelling..."
            return True
        return False

    def shutdown(self) -> None:
        for j in self.active():
            j.cancel_event.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
