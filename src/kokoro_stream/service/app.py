from __future__ import annotations

import atexit
import time
import uuid
from pathlib import Path

from flask import Flask, Response, g, jsonify, request, send_file

from kokoro_stream import __version__
from kokoro_stream.audio_io import encode_wav, streaming_wav_header
from kokoro_stream.assistant.config import AssistantSettings
from kokoro_stream.assistant.generators import AnswerGenerator
from kokoro_stream.assistant.routes import register_assistant
from kokoro_stream.config import Settings
from kokoro_stream.engine.base import EngineError, SpeechEngine, warm_up
from kokoro_stream.engine.factory import build_engine
from kokoro_stream.engine.voice_info import describe_voice
from kokoro_stream.jobs.metrics import JobMetrics
from kokoro_stream.jobs.models import JobRequest, JobState, JobStatus, new_job_id
from kokoro_stream.jobs.queue import JobPublisher, LocalJobQueue
from kokoro_stream.jobs.sinks import sink_for
from kokoro_stream.jobs.store import FileJobStore, JobStore
from kokoro_stream.jobs.worker import JobWorker
from kokoro_stream.service.auth import OPEN_ENDPOINTS, extract_token, is_authorized
from kokoro_stream.service.limits import ReleasingIterator, StreamLimiter
from kokoro_stream.service.metrics import Metrics
from kokoro_stream.service.streams import instrument_stream
from kokoro_stream.service.requests import (
    STREAM_MIMETYPE,
    RequestError,
    TTSRequest,
    parse_request,
)
from kokoro_stream.streaming.cache import ChunkCache
from kokoro_stream.streaming.frames import HEADER_SIZE
from kokoro_stream.streaming.pipeline import StreamingSynthesizer
from kokoro_stream.streaming.prefetch import PrefetchPool
from kokoro_stream.text.ssml import SSMLError


def create_app(
    settings: Settings | None = None,
    engine: SpeechEngine | None = None,
    publisher: JobPublisher | None = None,
    job_store: JobStore | None = None,
    assistant_settings: AssistantSettings | None = None,
    answer_generator: AnswerGenerator | None = None,
) -> Flask:
    settings = settings or Settings.from_env()
    engine = engine or build_engine(settings)
    job_store = job_store or FileJobStore(Path(settings.output_dir) / "status")
    voices_available = engine.voices()
    default_voice = (
        settings.default_voice if settings.default_voice in voices_available else voices_available[0]
    )
    metrics = Metrics()
    limiter = StreamLimiter(settings.max_streams)
    if settings.warmup:
        metrics.warmup_seconds.set(warm_up(engine, default_voice))
    pool = PrefetchPool(settings.prefetch_workers)
    cache = ChunkCache(settings.chunk_cache_mb * 1024 * 1024) if settings.chunk_cache_mb else None
    if cache is not None:
        metrics.track_cache(cache)
    synthesizer = StreamingSynthesizer(
        engine, pool, settings, chunk_observer=metrics.chunk_latency.observe, cache=cache
    )
    job_queue: LocalJobQueue | None = None
    if publisher is None and settings.job_workers > 0:
        output = Path(settings.output_dir)
        job_queue = LocalJobQueue(job_store, output / "dead", workers=settings.job_workers)
        job_worker = JobWorker(
            # Jobs get their own synthesizer without the chunk cache, so long documents do not
            # evict cached stream chunks, and they run at background priority on the shared pool.
            synthesizer=StreamingSynthesizer(engine, pool, settings),
            store=job_store,
            sink=sink_for(settings.job_output),
            publisher=job_queue,
            work_dir=output / "tmp",
            max_attempts=settings.job_max_attempts,
            metrics=JobMetrics(metrics.registry),
        )
        job_queue.set_handler(job_worker.process)
        atexit.register(job_queue.shutdown)
        publisher = job_queue
    app = Flask(__name__)
    app.extensions["synthesizer"] = synthesizer
    app.extensions["job_queue"] = job_queue
    app.extensions["metrics"] = metrics

    def read_request(max_chars: int) -> TTSRequest:
        return parse_request(
            request.get_json(silent=True), voices_available, default_voice, max_chars, engine.sample_rate
        )

    @app.before_request
    def require_api_key():
        if not settings.api_keys or request.endpoint in OPEN_ENDPOINTS:
            return None
        if not is_authorized(extract_token(request.headers), settings.api_keys):
            response = jsonify(error="missing or invalid API key")
            response.status_code = 401
            response.headers["WWW-Authenticate"] = "Bearer"
            return response
        return None

    @app.before_request
    def assign_request_id():
        g.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]

    @app.after_request
    def count_request(response: Response):
        response.headers["X-Request-ID"] = g.get("request_id", "")
        if request.endpoint and request.endpoint != "metrics":
            metrics.requests.labels(request.endpoint, str(response.status_code)).inc()
        return response

    @app.get("/metrics")
    def metrics_endpoint():
        return Response(metrics.render(), mimetype=Metrics.content_type)

    @app.errorhandler(RequestError)
    @app.errorhandler(SSMLError)
    def bad_request(error: Exception):
        return jsonify(error=str(error)), 400

    @app.errorhandler(EngineError)
    def engine_failure(error: Exception):
        return jsonify(error=str(error)), 422

    @app.get("/healthz")
    def healthz():
        return jsonify(
            status="ok",
            version=__version__,
            engine=type(engine).__name__,
            device=getattr(engine, "device", "cpu"),
            sample_rate=engine.sample_rate,
            # Chunks that ran on the CPU because the GPU was out of memory (0 = all on the GPU).
            cpu_overflow_chunks=getattr(engine, "cpu_overflow_runs", 0),
        )

    @app.get("/v1/voices")
    def voices():
        return jsonify(
            voices=voices_available,
            default=default_voice,
            details=[describe_voice(name) for name in voices_available],
        )

    @app.post("/v1/tts")
    def tts():
        tts_request = read_request(settings.max_text_chars)
        chunks = synthesizer.prepare(tts_request.text)
        audio = synthesizer.synthesize(
            chunks, tts_request.voice, tts_request.speed, tts_request.sample_rate
        )
        body = encode_wav(audio, tts_request.sample_rate)
        response = Response(body, mimetype="audio/wav")
        response.headers["X-Audio-Duration"] = f"{audio.size / tts_request.sample_rate:.3f}"
        return response

    @app.post("/v1/tts/stream")
    def tts_stream():
        started = time.perf_counter()
        tts_request = read_request(settings.max_text_chars)
        chunks = synthesizer.prepare(tts_request.text)
        prepare_ms = (time.perf_counter() - started) * 1000
        if not limiter.try_acquire():
            metrics.rejected_streams.inc()
            response = jsonify(error="too many concurrent streams")
            response.status_code = 429
            response.headers["Retry-After"] = "1"
            return response
        is_framed = tts_request.output_format == "frames"
        if is_framed:
            source = synthesizer.frames(
                chunks, tts_request.voice, tts_request.speed, tts_request.sample_rate
            )
            mimetype = STREAM_MIMETYPE
        else:
            header = streaming_wav_header(tts_request.sample_rate) if tts_request.output_format == "wav" else b""
            source = synthesizer.pcm_stream(
                chunks, tts_request.voice, tts_request.speed, tts_request.sample_rate, header
            )
            mimetype = "audio/wav" if header else f"audio/L16;rate={tts_request.sample_rate};channels=1"
        body = ReleasingIterator(
            instrument_stream(
                source,
                metrics,
                started,
                g.request_id,
                detect_errors=is_framed,
                bytes_per_second=tts_request.sample_rate * 2,
                frame_overhead=HEADER_SIZE if is_framed else 0,
            ),
            limiter.release,
        )
        response = Response(body, mimetype=mimetype)
        response.headers["X-Sample-Rate"] = str(tts_request.sample_rate)
        response.headers["Server-Timing"] = f"prepare;dur={prepare_ms:.1f}, chunks;desc=\"{len(chunks)}\""
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Accel-Buffering"] = "no"
        return response

    @app.post("/v1/jobs")
    def submit_job():
        if publisher is None:
            return jsonify(error="async jobs are not configured"), 503
        tts_request = read_request(settings.max_job_text_chars)
        job_id = new_job_id()
        job_request = JobRequest(job_id, tts_request.text, tts_request.voice, tts_request.speed)
        job_store.put(JobStatus(job_id, JobState.QUEUED))
        try:
            publisher.submit(job_request)
        except Exception as error:
            job_store.put(JobStatus(job_id, JobState.FAILED, detail=f"could not enqueue: {error}"))
            return jsonify(error="could not enqueue job"), 503
        return jsonify(job_id=job_id, state=JobState.QUEUED.value, status_url=f"/v1/jobs/{job_id}"), 202

    @app.get("/v1/jobs/<job_id>")
    def job_status(job_id: str):
        status = job_store.get(job_id)
        if status is None:
            return jsonify(error="job not found"), 404
        return jsonify(status.to_dict())

    @app.delete("/v1/jobs/<job_id>")
    def cancel_job(job_id: str):
        status = job_store.get(job_id)
        if status is None:
            return jsonify(error="job not found"), 404
        if status.state is not JobState.QUEUED:
            return jsonify(error=f"job is {status.state.value} and cannot be cancelled"), 409
        cancelled = JobStatus(job_id, JobState.CANCELLED, detail="cancelled by request")
        job_store.put(cancelled)
        return jsonify(cancelled.to_dict())

    @app.get("/v1/jobs/<job_id>/audio")
    def job_audio(job_id: str):
        status = job_store.get(job_id)
        if status is None:
            return jsonify(error="job not found"), 404
        if status.state is not JobState.DONE:
            return jsonify(error=f"job is {status.state.value}"), 409
        if status.output.startswith("s3://"):
            return jsonify(location=status.output)
        root = Path(settings.job_output).resolve()
        target = Path(status.output).resolve()
        if root != target.parent or not target.is_file():
            return jsonify(error="audio file is not available"), 404
        return send_file(target, mimetype="audio/wav", download_name=f"{job_id}.wav")

    assistant_settings = assistant_settings or AssistantSettings.from_env()
    if assistant_settings.enabled:
        register_assistant(
            app,
            settings=assistant_settings,
            synthesizer=synthesizer,
            service_metrics=metrics,
            limiter=limiter,
            voices=voices_available,
            default_voice=default_voice,
            generator=answer_generator,
            projects_dir=Path(settings.output_dir) / "projects",
        )

    return app
