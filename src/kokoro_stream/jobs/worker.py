from __future__ import annotations

import logging
import time
from dataclasses import replace
from pathlib import Path

from kokoro_stream.audio_io import WavFileWriter
from kokoro_stream.engine.base import EngineError
from kokoro_stream.jobs.metrics import JobMetrics
from kokoro_stream.jobs.models import JobRequest, JobState, JobStatus
from kokoro_stream.jobs.queue import JobPublisher
from kokoro_stream.jobs.sinks import OutputSink
from kokoro_stream.jobs.store import JobStore
from kokoro_stream.streaming.pipeline import StreamingSynthesizer
from kokoro_stream.text.ssml import SSMLError

logger = logging.getLogger(__name__)

PERMANENT_ERRORS = (ValueError, EngineError, SSMLError)


class JobWorker:
    def __init__(
        self,
        synthesizer: StreamingSynthesizer,
        store: JobStore,
        sink: OutputSink,
        publisher: JobPublisher,
        work_dir: Path,
        max_attempts: int = 3,
        metrics: JobMetrics | None = None,
    ) -> None:
        self.max_attempts = max_attempts
        self.metrics = metrics or JobMetrics()
        self.synthesizer = synthesizer
        self.store = store
        self.sink = sink
        self.publisher = publisher
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def _report(self, status: JobStatus) -> JobStatus:
        self.store.put(status)
        if status.state is JobState.DONE:
            self.metrics.finished.labels("done").inc()
            self.metrics.audio_seconds.inc(status.duration)
        elif status.state is JobState.FAILED:
            self.metrics.finished.labels("failed").inc()
        elif status.state is JobState.QUEUED:
            self.metrics.retried.inc()
        try:
            self.publisher.publish_status(status)
        except Exception:
            logger.exception("could not publish status for %s", status.job_id)
        return status

    def process(self, request: JobRequest) -> JobStatus:
        existing = self.store.get(request.job_id)
        if existing is not None and existing.state in (JobState.DONE, JobState.CANCELLED):
            logger.info("job %s is %s, skipping", request.job_id, existing.state.value)
            return existing
        self._report(JobStatus(request.job_id, JobState.RUNNING))
        started = time.perf_counter()
        temporary = self.work_dir / f"{request.job_id}.wav"
        try:
            chunks = self.synthesizer.prepare(request.text)
            if not chunks:
                raise ValueError("no speakable text")
            with WavFileWriter(temporary, self.synthesizer.engine.sample_rate) as writer:
                for audio in self.synthesizer.render(chunks, request.voice, request.speed, background=True):
                    writer.write_float(audio)
            location = self.sink.publish(temporary, f"{request.job_id}.wav")
            self.metrics.duration.observe(time.perf_counter() - started)
            return self._report(
                JobStatus(request.job_id, JobState.DONE, output=location, duration=writer.duration)
            )
        except Exception as error:
            temporary.unlink(missing_ok=True)
            logger.exception("job %s failed", request.job_id)
            return self._handle_failure(request, error)

    def _handle_failure(self, request: JobRequest, error: Exception) -> JobStatus:
        detail = f"{type(error).__name__}: {error}"
        transient = not isinstance(error, PERMANENT_ERRORS)
        next_attempt = request.attempts + 1
        if transient and next_attempt < self.max_attempts:
            try:
                self.publisher.submit(replace(request, attempts=next_attempt))
            except Exception as submit_error:
                logger.exception("could not requeue %s", request.job_id)
                return self._report(
                    JobStatus(
                        request.job_id,
                        JobState.FAILED,
                        detail=f"{detail}; could not requeue: {submit_error}",
                    )
                )
            return self._report(
                JobStatus(
                    request.job_id,
                    JobState.QUEUED,
                    detail=f"retry {next_attempt} of {self.max_attempts - 1} after {detail}",
                )
            )
        if transient:
            try:
                self.publisher.dead_letter(request, detail)
            except Exception:
                logger.exception("could not dead-letter %s", request.job_id)
        return self._report(JobStatus(request.job_id, JobState.FAILED, detail=detail))
