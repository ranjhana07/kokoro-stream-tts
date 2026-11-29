import json
import threading

import numpy as np
import pytest

from kokoro_stream.config import Settings
from kokoro_stream.engine.sine import SineEngine
from kokoro_stream.jobs.models import JobRequest, JobState, JobStatus, new_job_id
from kokoro_stream.jobs.queue import STOPPED_DETAIL, LocalJobQueue
from kokoro_stream.jobs.sinks import LocalSink
from kokoro_stream.jobs.store import FileJobStore
from kokoro_stream.jobs.worker import JobWorker
from kokoro_stream.service.app import create_app
from kokoro_stream.streaming.pipeline import StreamingSynthesizer
from kokoro_stream.streaming.prefetch import PrefetchPool, StreamPrefetcher


class FlakyEngine:
    sample_rate = 24000

    def __init__(self, failures):
        self.failures = failures

    def voices(self):
        return ["v"]

    def synthesize(self, text, voice, speed=1.0):
        if self.failures > 0:
            self.failures -= 1
            raise ConnectionError("model server unreachable")
        return np.full(4800, 0.2, dtype=np.float32)


def build(tmp_path, pool, settings, failures, max_attempts=3):
    store = FileJobStore(tmp_path / "status")
    job_queue = LocalJobQueue(store, tmp_path / "dead")
    worker = JobWorker(
        StreamingSynthesizer(FlakyEngine(failures), pool, settings),
        store,
        LocalSink(tmp_path / "audio"),
        job_queue,
        tmp_path / "tmp",
        max_attempts=max_attempts,
    )
    job_queue.set_handler(worker.process)
    return job_queue, store


def test_job_runs_in_the_background_and_its_audio_is_served(tmp_path):
    settings = Settings(default_voice="sine_mid", output_dir=str(tmp_path), job_output=str(tmp_path / "audio"))
    app = create_app(settings, SineEngine(sample_rate=settings.sample_rate))
    client = app.test_client()
    response = client.post("/v1/jobs", json={"text": "A long document. It has two sentences."})
    assert response.status_code == 202
    job_id = response.json["job_id"]
    app.extensions["job_queue"].join()
    status = client.get(f"/v1/jobs/{job_id}").json
    assert status["state"] == "done"
    assert status["duration"] > 0
    audio = client.get(f"/v1/jobs/{job_id}/audio")
    assert audio.status_code == 200
    assert audio.data[:4] == b"RIFF"
    metrics = client.get("/metrics").data.decode()
    assert 'tts_jobs_finished_total{state="done"} 1.0' in metrics


def test_transient_failure_is_retried_through_the_queue(tmp_path, pool, settings):
    job_queue, store = build(tmp_path, pool, settings, failures=1)
    request = JobRequest(new_job_id(), "Hello there.", "v")
    job_queue.submit(request)
    job_queue.join()
    assert store.get(request.job_id).state is JobState.DONE
    assert (tmp_path / "audio" / f"{request.job_id}.wav").exists()


def test_exhausted_job_is_written_to_the_dead_letter_directory(tmp_path, pool, settings):
    job_queue, store = build(tmp_path, pool, settings, failures=100, max_attempts=2)
    request = JobRequest(new_job_id(), "Hello there.", "v")
    job_queue.submit(request)
    job_queue.join()
    assert store.get(request.job_id).state is JobState.FAILED
    payload = json.loads((tmp_path / "dead" / f"{request.job_id}.json").read_text())
    assert payload["job_id"] == request.job_id
    assert payload["attempts"] == 1
    assert "ConnectionError" in payload["failure"]


def test_no_threads_start_until_a_job_is_submitted(tmp_path):
    job_queue = LocalJobQueue(FileJobStore(tmp_path), tmp_path / "dead", workers=2)
    job_queue.set_handler(lambda request: None)
    assert job_queue._threads == []
    job_queue.submit(JobRequest(new_job_id(), "Hi.", "v"))
    job_queue.join()
    assert len(job_queue._threads) == 2
    job_queue.shutdown(wait=True, timeout=5)
    assert not any(thread.is_alive() for thread in job_queue._threads)


def test_shutdown_fails_queued_jobs_and_rejects_new_ones(tmp_path):
    store = FileJobStore(tmp_path / "status")
    job_queue = LocalJobQueue(store, tmp_path / "dead")
    started, release = threading.Event(), threading.Event()

    def handler(request):
        started.set()
        release.wait(5)
        store.put(JobStatus(request.job_id, JobState.DONE))

    job_queue.set_handler(handler)
    requests = [JobRequest(new_job_id(), "Hi.", "v") for _ in range(3)]
    for request in requests:
        store.put(JobStatus(request.job_id, JobState.QUEUED))
        job_queue.submit(request)
    assert started.wait(5)
    store.put(JobStatus(requests[2].job_id, JobState.CANCELLED))
    job_queue.shutdown()
    release.set()
    job_queue.join()
    assert store.get(requests[0].job_id).state is JobState.DONE
    assert store.get(requests[1].job_id).state is JobState.FAILED
    assert store.get(requests[1].job_id).detail == STOPPED_DETAIL
    assert store.get(requests[2].job_id).state is JobState.CANCELLED
    with pytest.raises(RuntimeError):
        job_queue.submit(JobRequest(new_job_id(), "Hi.", "v"))


def test_submit_after_shutdown_marks_the_job_failed_in_the_api(tmp_path):
    settings = Settings(default_voice="sine_mid", output_dir=str(tmp_path))
    app = create_app(settings, SineEngine(sample_rate=settings.sample_rate))
    app.extensions["job_queue"].shutdown()
    client = app.test_client()
    assert client.post("/v1/jobs", json={"text": "Hello."}).status_code == 503
    stored = list((tmp_path / "status").glob("*.json"))
    assert len(stored) == 1
    assert FileJobStore(tmp_path / "status").get(stored[0].stem).state is JobState.FAILED


def test_background_chunks_run_after_stream_chunks():
    pool = PrefetchPool(workers=1)
    gate = threading.Event()
    order = []
    try:
        blocker = pool.submit(gate.wait, 5)
        background = StreamPrefetcher(pool, ["job-0", "job-1"], order.append, depth=2, head_first=False, background=True)
        stream = StreamPrefetcher(pool, ["stream-0", "stream-1"], order.append, depth=2, head_first=False)
        gate.set()
        blocker.result(5)
        list(stream)
        list(background)
    finally:
        pool.shutdown()
    assert order == ["stream-0", "stream-1", "job-0", "job-1"]


def test_job_workers_setting():
    assert Settings.from_env({}).job_workers == 1
    assert Settings.from_env({"JOB_WORKERS": "0"}).job_workers == 0
    with pytest.raises(ValueError):
        Settings.from_env({"JOB_WORKERS": "-1"})
    with pytest.raises(ValueError):
        Settings.from_env({"JOB_MAX_ATTEMPTS": "0"})
