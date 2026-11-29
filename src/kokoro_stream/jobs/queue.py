from __future__ import annotations

import json
import logging
import queue
import threading
from pathlib import Path
from typing import Callable, Protocol

from kokoro_stream.jobs.models import JobRequest, JobState, JobStatus, is_valid_job_id
from kokoro_stream.jobs.store import JobStore

logger = logging.getLogger(__name__)

STOPPED_DETAIL = "server stopped before the job ran"


class JobPublisher(Protocol):
    def submit(self, request: JobRequest) -> None: ...

    def publish_status(self, status: JobStatus) -> None: ...

    def dead_letter(self, request: JobRequest, reason: str) -> None: ...


class LocalJobQueue:
    """Runs jobs on background threads inside the API process.

    Job state lives in the job store, so it survives a restart, but the queue itself is in memory:
    jobs that were still queued when the process stops are marked failed on a clean shutdown.
    Threads start on the first submitted job, so an app that never receives a job runs none.
    """

    def __init__(self, store: JobStore, dead_letter_dir: Path, workers: int = 1) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.workers = workers
        self._store = store
        self._dead_letter_dir = Path(dead_letter_dir)
        self._queue: queue.Queue[JobRequest | None] = queue.Queue()
        self._handler: Callable[[JobRequest], object] | None = None
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._closed = False

    def set_handler(self, handler: Callable[[JobRequest], object]) -> None:
        self._handler = handler

    def submit(self, request: JobRequest) -> None:
        if self._closed:
            raise RuntimeError("job queue is shut down")
        if self._handler is None:
            raise RuntimeError("job queue has no handler")
        self._ensure_started()
        self._queue.put(request)

    def publish_status(self, status: JobStatus) -> None:
        """Status is already written to the store by the worker; nothing else listens for it."""

    def dead_letter(self, request: JobRequest, reason: str) -> None:
        if not is_valid_job_id(request.job_id):
            raise ValueError(f"invalid job id: {request.job_id!r}")
        payload = json.loads(request.to_json())
        payload["failure"] = reason
        self._dead_letter_dir.mkdir(parents=True, exist_ok=True)
        (self._dead_letter_dir / f"{request.job_id}.json").write_text(json.dumps(payload), encoding="utf-8")

    def pending(self) -> int:
        return self._queue.qsize()

    def join(self) -> None:
        """Block until every submitted job, retries included, has been handled."""
        self._queue.join()

    def shutdown(self, wait: bool = False, timeout: float | None = None) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        while True:
            try:
                request = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                if request is not None:
                    self._fail_unstarted(request)
            finally:
                self._queue.task_done()
        for _ in self._threads:
            self._queue.put(None)
        if wait:
            for thread in self._threads:
                thread.join(timeout)

    def _ensure_started(self) -> None:
        if self._threads:
            return
        with self._lock:
            if self._threads:
                return
            for index in range(self.workers):
                thread = threading.Thread(target=self._run, name=f"job-worker-{index}", daemon=True)
                thread.start()
                self._threads.append(thread)

    def _run(self) -> None:
        while True:
            request = self._queue.get()
            try:
                if request is None:
                    return
                assert self._handler is not None
                self._handler(request)
            except Exception:
                logger.exception("job handler crashed")
            finally:
                self._queue.task_done()

    def _fail_unstarted(self, request: JobRequest) -> None:
        current = self._store.get(request.job_id)
        if current is not None and current.state in (JobState.DONE, JobState.CANCELLED):
            return
        try:
            self._store.put(JobStatus(request.job_id, JobState.FAILED, detail=STOPPED_DETAIL))
        except Exception:
            logger.exception("could not mark %s as failed at shutdown", request.job_id)
