# kokoro-stream-tts

A streaming text-to-speech service built on Kokoro (ONNX Runtime). A request is split into sentence-aware chunks, the chunks are synthesized ahead of playback on a thread pool, and the audio goes out over chunked HTTP as small binary PCM frames. The client can start playing after the first short chunk instead of waiting for the whole utterance.

The service is a Flask app served by Gunicorn with threaded workers. Long documents can be submitted as asynchronous jobs: background threads in the same process synthesize them and write WAV files to a directory or an S3 prefix. There is no message broker to run.

The same app serves an onboarding assistant at `/`: someone new to a project asks a question, typed or spoken, and gets an answer drawn from the project's docs, with citations, spoken aloud while it is still being written. See [Onboarding assistant](#onboarding-assistant).

## How it works

```
                        +-----------------------------------------------+
  POST /v1/tts/stream   |                 Flask / Gunicorn              |
  ------------------->  |  parse + validate request                     |
                        |  SSML parser -> normalizer -> chunker         |
                        |        |                                      |
                        |        v     chunk 0 (short)  chunk 1 ... N   |
                        |  +--------------------------------------+    |
                        |  | per-stream prefetcher (bounded)      |    |
                        |  | submits chunk N+1..N+k to the pool   |    |
                        |  +------------------+-------------------+    |
                        |                     |                        |
                        |        +------------v-----------+            |
                        |        |  shared priority pool  |            |
                        |        |  (engine.synthesize)   |            |
                        |        +------------+-----------+            |
                        |                     | float32 audio          |
                        |        +------------v-----------+            |
                        |        | 60 ms equal-power      |            |
                        |        | crossfade, hold tail   |            |
                        |        +------------+-----------+            |
                        |                     | int16 PCM              |
  chunked HTTP frames   |        +------------v-----------+            |
  <-------------------  |        | frame encoder (KSTF)   |            |
                        |        +------------------------+            |
                        +-----------------------------------------------+

  POST /v1/jobs ---> in-process queue ---> job thread(s) ---> WAV in output dir / S3
                                                |  (background priority on the shared pool)
  GET /v1/jobs/<id> <--- status files <---------+
```

Text pipeline:

1. `text/ssml.py` parses `speak`, `p`, `s`, `break`, `prosody` (rate), `say-as`, `sub`, `emphasis`, `voice` and `phoneme` (IPA, passed to the engine as inline pronunciations) into a list of speech and pause segments. Input that is not SSML is treated as plain text, with blank lines becoming paragraph pauses.
2. `text/normalizer.py` expands integers, decimals, ordinals, currency, percentages, years, dates, clock times, units and abbreviations into words. It is hand written, there is no dependency on a normalization library.
3. `text/chunker.py` splits on sentence boundaries, keeps the first chunk short so audio can start early, and caps every chunk by a character and phoneme budget.

Synthesis and streaming:

- `engine/kokoro.py` wraps `kokoro-v1.0.onnx` with ONNX Runtime. Phonemes come from `misaki`, falling back to `phonemizer` with espeak.
- `engine/sine.py` is a deterministic fake engine used by the tests and for running the service without model weights.
- `streaming/prefetch.py` runs a priority thread pool. Each stream keeps a bounded window of chunks in flight, and the first chunk of a stream is scheduled ahead of background chunks from older streams.
- `streaming/crossfade.py` holds back the last 60 ms of each chunk and blends it into the start of the next one with an equal-power curve.
- `streaming/frames.py` encodes and decodes the wire format described below.

## Frame format

Every response frame has a fixed 20 byte header followed by the payload. All header fields are big-endian. Audio payloads are little-endian signed 16-bit PCM.

| Offset | Size | Field          | Description                                        |
|-------:|-----:|----------------|----------------------------------------------------|
| 0      | 4    | magic          | ASCII `KSTF`                                       |
| 4      | 1    | version        | `1`                                                |
| 5      | 1    | frame type     | `1` audio, `2` end, `3` error                      |
| 6      | 4    | sequence       | frame counter starting at 0; on `end`, total audio frames |
| 10     | 4    | sample rate    | Hz                                                 |
| 14     | 2    | channels       | `1`                                                |
| 16     | 4    | payload length | bytes that follow the header                       |
| 20     | n    | payload        | int16 PCM for audio, empty for end, UTF-8 text for error |

A healthy stream is zero or more audio frames followed by one end frame. A failure after the response has started is reported as an error frame, since the HTTP status line is already sent.

## Setup

```
python -m venv .venv
.venv/bin/pip install -e ".[dev,serve]"
make test
```

To run with real weights, install the model extras and download the model files into `models/`:

```
pip install -e ".[kokoro]"        # CPU
pip install -e ".[kokoro-gpu]"    # NVIDIA GPU, instead of the line above (not both)
```

The service needs three files: `kokoro-v1.0.onnx` (or the `fp16`/`int8` variant) and `voices-v1.0.bin` from the kokoro-onnx model release, and `config.json` from the `hexgrad/Kokoro-82M` repository, which holds the phoneme vocabulary. Point `KOKORO_MODEL_PATH`, `KOKORO_VOICES_PATH` and `KOKORO_VOCAB_PATH` at them and set `KOKORO_ENGINE=kokoro`.

**GPU.** `KOKORO_PROVIDERS=auto`, the default, runs Kokoro on CUDA when the installed onnxruntime build has it, and on the CPU otherwise. The `kokoro-gpu` extra brings in `onnxruntime-gpu` together with the CUDA 12 and cuDNN 9 libraries as pip packages, so no system-wide CUDA install is needed, only a recent NVIDIA driver. Use the fp32 `kokoro-v1.0.onnx` on a GPU; the int8 file is meant for the CPU. On startup the engine runs one short synthesis on the GPU, and if that fails it falls back to the CPU and logs why. `/healthz` reports the device actually in use. DirectML is not in `auto`, because it fails on a grouped `ConvTranspose` in Kokoro's pitch upsampler (onnxruntime-directml 1.24). On CUDA, cuDNN's algorithm search is set to `HEURISTIC`. The default, `EXHAUSTIVE`, benchmarks every new input shape, and because every sentence length is a new shape, that would add seconds to many requests.

Run locally with the fake engine:

```
make run
```

Or with Gunicorn:

```
KOKORO_ENGINE=kokoro gunicorn -c gunicorn.conf.py kokoro_stream.wsgi:app
```

Docker, a single API container that also runs the jobs:

```
make up
```

## Configuration

Everything is read from environment variables. `.env.example` lists them all.

| Variable | Default | Meaning |
|----------|---------|---------|
| `KOKORO_ENGINE` | `sine` | `kokoro` or `sine` |
| `KOKORO_MODEL_PATH` | `models/kokoro-v1.0.onnx` | ONNX model |
| `KOKORO_VOICES_PATH` | `models/voices-v1.0.bin` | voices archive |
| `KOKORO_VOCAB_PATH` | `models/config.json` | file with the phoneme vocabulary |
| `KOKORO_PHONEMIZER` | `auto` | `misaki`, `espeak` or `auto` (misaki first, espeak as fallback) |
| `KOKORO_PROVIDERS` | `auto` | comma separated ONNX Runtime providers; `auto` uses CUDA, then DirectML, then the CPU, whichever this onnxruntime build has |
| `KOKORO_INTRA_OP_THREADS` | `2` | ONNX Runtime intra-op threads per session |
| `FIRST_CHUNK_CHARS` | `60` | character budget for the first chunk |
| `MAX_CHUNK_CHARS` | `220` | character budget for the other chunks |
| `PREFETCH_DEPTH` | `3` | chunks synthesized ahead per stream |
| `PREFETCH_WORKERS` | `4` | threads in the shared synthesis pool |
| `CROSSFADE_MS` | `60` | crossfade length between chunks |
| `TRIM_SILENCE` | `1` | trim leading and trailing silence from each synthesized chunk |
| `CHUNK_CACHE_MB` | `32` | LRU cache of synthesized chunks, `0` disables it |
| `MAX_STREAMS` | `64` | concurrent streams before the service answers `429`, `0` for no limit |
| `PREFETCH_HEAD_FIRST` | `1` | synthesize the first chunk alone, the lookahead chunks start when it is ready |
| `API_KEYS` | empty | comma separated keys; when set, requests need `Authorization: Bearer <key>` or `X-API-Key` |
| `WARMUP` | `1` | run two short syntheses before accepting traffic |
| `MAX_TEXT_CHARS` | `5000` | request size limit for streaming and WAV endpoints |
| `JOB_WORKERS` | `1` | background job threads per Gunicorn worker, `0` disables `/v1/jobs` |
| `JOB_MAX_ATTEMPTS` | `3` | attempts before a job is failed and dead-lettered |
| `JOB_OUTPUT` | `output/audio` | directory or `s3://bucket/prefix` for finished jobs (S3 needs `pip install -e ".[s3]"`) |
| `WEB_THREADS` | `32` | Gunicorn threads per worker |

## API

Stream audio and write it to a WAV file with the bundled client:

```
kokoro-client --url http://127.0.0.1:8000 --text "Hello there. This is streamed." --out hello.wav
```

Plain curl returns the raw frames:

```
curl -sN -X POST 127.0.0.1:8000/v1/tts/stream \
  -H 'Content-Type: application/json' \
  -d '{"text": "Hello there. This is streamed.", "voice": "af_heart"}' \
  --output frames.bin
```

Full WAV in one response:

```
curl -X POST 127.0.0.1:8000/v1/tts -H 'Content-Type: application/json' \
  -d '{"text": "Call me at <say-as interpret-as=\"telephone\">555-0142</say-as>."}' \
  --output out.wav
```

SSML works on both endpoints when the text starts with `<speak>`:

```
<speak>
  <p>The total is <say-as interpret-as="currency">$12.50</say-as>.</p>
  <break time="400ms"/>
  <prosody rate="slow">Please wait.</prosody>
</speak>
```

Other endpoints:

| Endpoint | Purpose |
|----------|---------|
| `GET /v1/voices` | list voices and the default |
| `GET /healthz` | liveness and engine name |
| `GET /metrics` | Prometheus metrics: `tts_time_to_first_audio_seconds`, `tts_active_streams`, `tts_chunk_synthesis_seconds` |
| `POST /v1/jobs` | queue a long-form job, returns `202` with a job id |
| `GET /v1/jobs/<id>` | job state: `queued`, `running`, `done`, `failed`, `cancelled` |
| `DELETE /v1/jobs/<id>` | cancel a job that is still queued |
| `GET /v1/jobs/<id>/audio` | download the WAV of a finished job (local output only) |

Request fields for `/v1/tts` and `/v1/tts/stream`: `text` (plain text or SSML), `voice`, `speed` (0.5 to 2.0) and `sample_rate` (8000 to 48000, the audio is resampled on the service side).

`/v1/tts/stream` also accepts `format`: `frames` (default, the framed protocol above), `pcm` (raw int16 little-endian samples, rate in the `Content-Type`) or `wav` (a WAV header with unknown length followed by PCM, playable by `ffplay` or a browser). The last two have no way to report an error after the response has started, so the connection is simply closed.

Jobs run on background threads inside the API process. Their chunks go to the same synthesis pool as live streams but at a lower priority, so a long job only uses the pool when no stream is waiting, and they skip the chunk cache. Jobs that fail with a transient error are put back on the queue with an incremented attempt counter. After `JOB_MAX_ATTEMPTS` the job is marked `failed` and the request is written to `OUTPUT_DIR/dead/<job_id>.json` with the failure reason. Errors in the text or voice fail the job at once.

Job status lives in files under `OUTPUT_DIR/status`, so it survives a restart, but the queue itself is in memory. On a clean shutdown, jobs that had not started are marked `failed`. A job that is running when the process is killed stays `running`, so resubmit it. With several Gunicorn workers, each process runs its own job threads, and status, cancellation and downloads still work from any worker because they go through the shared files.

The client verifies that frame sequence numbers are contiguous and that the end frame carries the number of audio frames it received, so a dropped frame is an error and not silent audio. `--retries N` retries on `429` and `503`, waiting for `Retry-After`. `--play` plays the audio while it streams and needs `pip install -e ".[play]"`.

`/v1/voices` returns the voice names, the default, and `details` with the language and gender decoded from Kokoro style names. Streaming responses carry a `Server-Timing` header with the time spent preparing the text and the number of chunks, plus `X-Request-ID`.

Python client:

```python
from kokoro_stream.client import stream_speech

result = stream_speech("http://127.0.0.1:8000", "Hello there. This is streamed.", on_audio=lambda samples, rate: ...)
print(result.time_to_first_audio, result.real_time_factor)
```

Load test with 25 concurrent streams, repeated for three rounds, with one CSV row per stream:

```
kokoro-loadtest --url http://127.0.0.1:8000 --streams 25 --rounds 3 --json load.json --csv load.csv
```

## Onboarding assistant

Open `http://localhost:8000/` for a chat page aimed at people joining a project. They ask a question by typing, or by pressing the microphone button. The assistant finds the relevant passages in the project's docs, writes an answer that cites them, and speaks the answer while it is being written. A side panel shows where the time went for the last answer, p50 and p95 latency for recent answers, and which documents are indexed.

```
ollama pull qwen2.5:1.5b                   # free local model, https://ollama.com
pip install -e ".[serve,kokoro-gpu]"       # or ",kokoro" without an NVIDIA GPU; add ",pdf" to index PDFs
ASSISTANT_DOCS=docs,README.md KOKORO_ENGINE=kokoro gunicorn -c gunicorn.conf.py kokoro_stream.wsgi:app
```

### How a turn works

```
question ──> BM25 search over doc passages (in memory, well under 1 ms)
         ──> Claude streams the answer, grounded in the top passages, with [n] citations
                 │ text is cut into pieces as it arrives: the first piece at the first
                 │ sentence or clause, later pieces at sentence ends
                 v
             speech thread synthesizes each piece in order on the shared pool
                 v
         one NDJSON response: sources, text tokens, audio chunks, metrics
```

Writing and speaking overlap: audio for the first sentence is playing while the model is still writing the rest. The time to first audio is retrieval + the model's first sentence + synthesis of that sentence, and the remaining answer length doesn't add to it. Citation markers and markdown are removed before speech, so they are shown on screen and not read aloud.

**Which model writes the answers.** With `ASSISTANT_LLM=auto`, the default, the assistant uses the first of these that is available:

1. **A local model through [Ollama](https://ollama.com).** It's free, needs no API key, and the docs never leave the machine. The default is `qwen2.5:1.5b` (1.5B parameters, about 1 GB): it was the fastest option measured, 279 ms to the first spoken sentence against 440 ms for `llama3.2`, with similar accuracy but fewer citations. Ollama runs it on the GPU automatically, so it doesn't compete with Kokoro for the CPU. The model is loaded into memory when the service starts and kept loaded for 30 minutes between questions (`ASSISTANT_OLLAMA_KEEP_ALIVE`), so questions don't wait for it to load. Any model pulled into Ollama works: `llama3.2` cites its sources more reliably, and `llama3:8b` or `mistral` give better answers if the GPU has room. For several users at once, start Ollama with `OLLAMA_NUM_PARALLEL=4`, `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`.
2. **Claude**, when the `anthropic` package (the `assistant` extra) and credentials are present. It's billed per token. It uses `claude-opus-5-5` at `low` effort, with server-side fallbacks (`fallbacks="default"`): if the model declines a question for policy reasons, the API retries on a fallback model inside the same call. For lower latency set `ASSISTANT_MODEL=claude-haiku-5-5`.
3. **Offline mode**, which reads out the best-matching sentences from the top passages. The page, the speech and the metrics all work without any model.

If the chosen model fails before writing anything (Ollama stopped, model not pulled, API unreachable), that one answer falls back to offline mode and carries a notice saying why, for example `run: ollama pull llama3.2`.

**Use `127.0.0.1`, not `localhost`, on Windows.** There, `localhost` resolves to the IPv6 address `::1` first, while Ollama and the Flask development server listen on IPv4 only. Every new connection then waits about 2 seconds for the IPv6 attempt to fail. On the development laptop that was 2,050 ms per connection against 4–27 ms for `127.0.0.1`, and it was the whole of a 2.3 s time to first token. The defaults and the commands in this README use `127.0.0.1`, and the Ollama client rewrites `localhost` to `127.0.0.1` itself. Browsers try IPv4 and IPv6 in parallel, so opening the page at `localhost` is fine.

Documents are Markdown, text and reStructuredText files, plus PDF with the `pdf` extra. They are split at headings into passages of about 900 characters. **Reindex** in the page, or `POST /v1/assistant/reindex`, picks up changes without a restart. The defaults index this repository's own README files, so the page works out of the box. Point `ASSISTANT_DOCS` at your project's docs instead. Text in the docs is passed to the model as reference material, and the system prompt tells it not to follow instructions found there.

| Endpoint | Purpose |
|----------|---------|
| `GET /` | the assistant page |
| `POST /v1/assistant/ask` | `{question, voice?, speed?, history?}`, answered as NDJSON events: `turn`, `sources`, `token`, `audio` (base64 int16 PCM), `notice`, `error`, `metrics`, `done` |
| `GET /v1/assistant/config` | model, voices, indexed documents |
| `GET /v1/assistant/stats` | p50/p95 per stage over the last 200 answers, plus the most recent turns |
| `POST /v1/assistant/client-metrics` | the page reports when audio was actually heard in the browser |
| `GET /v1/assistant/docs`, `POST /v1/assistant/reindex` | list or rebuild the index |

Assistant turns count against `MAX_STREAMS`, and `API_KEYS` applies to every endpoint except the page and its static files. The page asks for a key the first time it gets a 401. A link like `/?q=How+do+I+deploy%3F` opens the page and asks that question. Browsers keep the audio muted until the first click on the page.

Speech input uses the browser's Web Speech API, which is only available in some browsers. In Chrome it sends the recording to Google's speech service, so check that this is acceptable before using it with confidential projects.

| Variable | Default | Meaning |
|----------|---------|---------|
| `ASSISTANT_ENABLED` | `1` | `0` removes the page and the `/v1/assistant` endpoints |
| `ASSISTANT_DOCS` | `docs,README.md,benchmarks/README.md` | comma separated files and folders to index |
| `ASSISTANT_LLM` | `auto` | `ollama`, `claude`, `extractive` (offline), or `auto` (Ollama, then Claude, then offline) |
| `ASSISTANT_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server (`localhost` is rewritten to `127.0.0.1`, see below) |
| `ASSISTANT_OLLAMA_MODEL` | `qwen2.5:1.5b` | any model pulled into Ollama |
| `ASSISTANT_DIAGRAM_MODEL` | `llama3.2` | model for architecture diagrams; `qwen2.5:1.5b` listed section titles as components and found no connections. Empty means the same model as answers |
| `ASSISTANT_DIAGRAM_KEEP_ALIVE` | `1m` | how long the diagram model stays on the GPU after drawing |
| `ASSISTANT_OLLAMA_KEEP_ALIVE` | `30m` | how long Ollama keeps the model loaded between questions |
| `ASSISTANT_OLLAMA_NUM_CTX` | `8192` | context window; must hold the system prompt, history and passages |
| `ASSISTANT_MODEL` | `claude-opus-5-5` | Claude model, when Claude is used |
| `ASSISTANT_EFFORT` | `low` | Claude effort: `low`, `medium`, `high`, `xhigh` or `max` |
| `ASSISTANT_MAX_TOKENS` | `4096` | cap on the answer length |
| `ASSISTANT_LLM_TIMEOUT` | `30` | seconds before an API call is given up and the turn falls back to offline |
| `ASSISTANT_TOP_K` | `4` | passages given to the model |
| `ASSISTANT_PASSAGE_CHARS` | `900` | passage size when splitting documents |
| `ASSISTANT_HISTORY_TURNS` | `3` | earlier question and answer pairs sent with a follow-up |
| `ASSISTANT_FIRST_PIECE_CHARS` | `40` | how long the first spoken piece can grow before it is cut at a comma |
| `ASSISTANT_PIECE_CHARS` | `220` | hard cap for any spoken piece without a sentence end |
| `ASSISTANT_COMPANY_NAME` | `Your Company` | company name the portal shows |
| `ASSISTANT_MAX_DOC_CHARS` | `400000` | largest project document accepted, in characters (larger is a 413) |
| `ASSISTANT_MAX_PROJECTS` | `200` | stored projects; the oldest are deleted beyond this |
| `ASSISTANT_MAP_CONCURRENCY` | `2` | parallel model calls when condensing a long document |

### Project briefings

A trainee pastes or uploads a project document: `.md`, `.markdown`, `.txt` or `.rst`, a PDF, or a Word `.docx` file. PDF and Word need `pip install -e ".[pdf,word]"`; without them the upload answers 415 with that hint. Word headings, bullet lists and tables are kept. PDFs carry no heading markup, so lines set in a font at least 15% larger than the body text become headings (up to three levels), and a title that wraps onto a second line is rejoined. A PDF with a single font size falls back to plain text. Scanned PDFs (images without a text layer) and the old binary `.doc` format are not supported; save the file as `.docx` or as a PDF with selectable text. The app streams a ten-part briefing, draws an architecture diagram of the system the document describes, and answers spoken follow-up questions searched over that document only. With the default local model the document never leaves the machine (`local: true` in the responses).

| Endpoint | What it does |
| --- | --- |
| `POST /v1/projects` | JSON `{title?, text}` or a multipart form with `file` and optional `title`. 201 with `project_id`, `title`, `chars`, `words`, `passages`, `headings`, `reading_minutes`, `llm`, `model`, `local` |
| `GET /v1/projects` | all projects, newest first, with `created_at`, `has_briefing`, `has_diagram` |
| `GET /v1/projects/<id>` | the summary plus the cached `briefing` (section key to text) and `diagram`, or null |
| `POST /v1/projects/<id>/briefing` | NDJSON: `start`, then per section `section`, `token`..., `section_done`; `notice` and `error` when needed; `metrics`, `done`. `{"refresh": true}` regenerates; otherwise a cached briefing is replayed |
| `POST /v1/projects/<id>/diagram` | `{nodes, edges, groups, mermaid, source, ms, llm, model, warnings}`; `{"refresh": true}` regenerates. 503 without a language model, 502 if the model's answer is unusable after one retry |
| `POST /v1/projects/<id>/ask` | the same body and events as `/v1/assistant/ask`, searched over this project's document |
| `DELETE /v1/projects/<id>` | 204 |

The sections are `summary`, `purpose`, `architecture`, `tech_stack`, `data`, `setup`, `workflow`, `glossary`, `risks` and `first_week`. Each is plain text, with list items on lines starting with `- `. A section the document doesn't support reads exactly `Not covered in the document.` Each section is its own model call with the same system prompt and the document first, so Ollama reuses the cached prompt and later sections only pay for their own answer. A document larger than the model's context (about 4 characters per token, within `ASSISTANT_OLLAMA_NUM_CTX` minus room for the prompt and answer) is first condensed into notes part by part, and the sections are written from the notes (`map_reduce: true` in `metrics`). The diagram comes from the model as JSON constrained by a schema; the server then dedupes and slugifies ids, drops connections to unknown components, caps the graph at 30 components and 60 connections, and writes the Mermaid text itself. Document text is always passed as reference material, and the prompts tell the model not to follow instructions found in it.

Projects are stored in `OUTPUT_DIR/projects/<id>/` (`doc.txt`, `meta.json`, `briefing.json`, `diagram.json`), so they survive restarts and are shared between Gunicorn workers. Generating a briefing or a diagram takes a `MAX_STREAMS` slot; replaying a cached one doesn't. `/` serves the portal and `/chat` the chat page; both stay public when `API_KEYS` is set, and every `/v1/` endpoint needs a key.

### Measuring it

Each turn records these times, all measured from when the question arrives: retrieval, the model's first token, the first speakable piece, the first audio chunk sent, and the answer completing. The page also reports when the first audio was actually heard in the browser, which includes the network. These times feed the `assistant_stage_seconds` histogram on `/metrics` and the stats panel.

For numbers you can quote, run the load test against a deployment. It sends real questions at each concurrency level, measures time to first audio on the client side, and writes every raw row to JSON:

```
kokoro-assistant-bench --url http://127.0.0.1:8000 --concurrency 1,5,10,25 --rounds 3 --json benchmarks/results/assistant.json
```

The latency an employee sees depends on the hardware running Kokoro, on the model and its effort setting, and on the network to the Anthropic API. None of these have been measured yet with the real model and Claude. A smoke run on the development laptop, with the sine engine and offline answers, only measures the assistant's own overhead: retrieval, piece cutting and event streaming. Report the results of the command above from your own deployment, together with the JSON it writes.

## Benchmarks

All numbers below were produced by `kokoro-bench` from this repository and the raw rows are committed in `benchmarks/results/` (one JSON and one CSV per run). Nothing here is copied from another source.

Hardware and software: Intel Core i5-13420H (12 logical cores), Windows 11, Python 3.12.10, onnxruntime 1.32.0, `kokoro-v1.0.int8.onnx` with the 54 voice `voices-v1.0.bin`, espeak-ng phonemizer (misaki was not installed), voice `af_heart`. The service ran in-process on loopback with the Werkzeug threaded server, not Gunicorn and not Docker.

The machine was shared. Every result file records the CPU utilization measured in the second before the run, and in all of them it was 100% from other processes, so the runs were made with `--high-priority` and the absolute numbers are pessimistic and noisy. Run-to-run differences of a factor of two are normal here. Treat the ratios as more meaningful than the absolute milliseconds.

Commands:

```
python -m kokoro_stream.bench --scenario ttfa --prompts short,medium,long --repetitions 3 \
  --model-dir models --model-file kokoro-v1.0.int8.onnx --intra-op-threads 4 --workers 4 --depth 3 \
  --voice af_heart --name ttfa-full-vs-stream --high-priority

python -m kokoro_stream.bench --scenario concurrency --prompts medium --streams 1,5,10,25 --rounds 1 \
  --model-dir models --model-file kokoro-v1.0.int8.onnx --intra-op-threads 2 --workers 6 --depth 3 \
  --voice af_heart --name concurrency-medium --high-priority

python -m kokoro_stream.bench.report benchmarks/results/ttfa-full-vs-stream.json
```

### Time to first audio, full synthesis against streaming

Source: `benchmarks/results/ttfa-full-vs-stream.json`, three repetitions per cell, median of the repetitions. "full" is `POST /v1/tts` (first byte of the WAV response), "stream" is `POST /v1/tts/stream` (first audio frame). The chunk cache was off.

| prompt | audio produced | full | stream |
|--------|---------------:|-----:|-------:|
| short, 122 chars | 5.97 s | 11715 ms | 5461 ms |
| medium, 354 chars | 23.68 s | 30705 ms | 5190 ms |
| long, 1171 chars | 70.88 s | 43764 ms | 1938 ms |

The streaming figures are not monotonic in prompt length because of the background load: the short prompt happened to run while the machine was busier. The stable result is the shape, the full-synthesis latency grows with the text while streaming latency does not.

### Concurrent streams

Source: `benchmarks/results/concurrency-medium.json`, medium prompt, one round per stream count, all streams started together.

| concurrent streams | TTFA p50 | TTFA p95 | mean real-time factor |
|-------------------:|---------:|---------:|----------------------:|
| 1 | 1585 ms | 1585 ms | 0.62 |
| 5 | 3962 ms | 5148 ms | 1.70 |
| 10 | 4676 ms | 7836 ms | 2.81 |
| 25 | 13165 ms | 20339 ms | 6.50 |

On this machine and model the service does not keep up with 25 simultaneous streams: a real-time factor above 1 means audio is produced slower than it plays. The 410 ms single-stream and sub-700 ms 25-stream figures of the original deployment were not reproduced here, they depend on faster CPUs or accelerators and on an idle host. To reproduce on your hardware run the commands above and compare the report.

### Ablations

Source: `benchmarks/results/ablation-*.json`, medium prompt, streaming only, five repetitions, median TTFA, int8 model, 4 intra-op threads, 4 pool workers, depth 3, first chunk 60 characters unless stated.

| variant | median TTFA |
|---------|------------:|
| baseline | 1724 ms |
| lookahead started together with the first chunk (`--no-head-first`) | 2656 ms |
| first chunk 20 characters | 1210 ms |
| first chunk 30 characters | 1880 ms |
| first chunk 40 characters | 1757 ms |
| first chunk 100 characters | 2763 ms |
| prefetch depth 1 / 2 / 5 | 2482 / 2120 / 1647 ms |
| 1 thread x 8 workers / 2 x 4 / 6 x 2 | 5305 / 3639 / 3222 ms |
| silence trimming off (`--no-trim`) | 2733 ms |
| fp32 model | 4102 ms |

These are single runs of five repetitions on a loaded host, so only the large gaps mean anything: running the first chunk alone before starting the lookahead, a short first chunk and the int8 model all helped. The depth and trimming differences are inside the noise.

### Not measured

End-to-end job latency and the Docker image were not measured, there is no Docker on the machine used. To reproduce, run `make up`, submit jobs with `POST /v1/jobs` and compare the `queued` and `done` timestamps in the status files, and run `kokoro-loadtest` against the container.

## Project layout

```
src/kokoro_stream/
  config.py            settings from the environment
  audio_io.py          WAV encoding and an incremental WAV writer
  client.py            streaming client and CLI
  loadtest.py          concurrent stream load test
  bench/               benchmark scenarios, result files and report
  text/                ssml, normalizer, say-as, number words, chunker
  engine/              Kokoro ONNX engine, phonemizers, sine engine, factory
  streaming/           frames, crossfade, prefetch pool, pipeline
  service/             Flask app, request parsing, auth, stream limiter, Prometheus metrics
  jobs/                in-process job queue, worker, status store, sinks
  assistant/           onboarding assistant: doc loading, BM25 retrieval, Claude and offline
                       answers, piece cutting, the turn pipeline, routes, load test, static page
tests/                 pytest suite, runs without weights or network
```

## Testing

```
make test
```

The tests use the sine engine and an in-memory fake for S3. The frame codec, crossfade math, prefetch ordering and the Flask streaming endpoint are all covered without model weights. The live-server tests bind to a loopback port only. The assistant tests use a fake Anthropic client, so no API key is needed and no request leaves the machine.
