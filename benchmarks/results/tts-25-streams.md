# 25 concurrent streaming text-to-speech streams (no LLM)

Speech only: 25 `POST /v1/tts/stream` requests started at the same instant, each with different
text, so the server's chunk cache cannot answer for real synthesis. Time to first audio is
measured at the client, when the first audio frame arrives.

Raw rows: [`tts-25-streams.json`](tts-25-streams.json) and [`tts-25-streams.csv`](tts-25-streams.csv).

## How to run

From the project folder in PowerShell:

```powershell
.\tts-25.ps1 -Standalone          # its own speech server with the current code; the app is not needed
.\tts-25.ps1                      # against the running app at http://127.0.0.1:8000
.\tts-25.ps1 -Levels "1,5,10,25"  # the full ramp
```

## Result (2026-11-30)

```
  STREAMING TEXT-TO-SPEECH, CONCURRENT STREAMS (no LLM)
  Engine: KokoroEngine on CUDA  ·  standalone server, current code: 4 workers, 2 GPU slots, chunk cache off
  Text: 'medium' prompt, different text per stream (no cache hits)  ·  2 round(s) per level
┌─────────┬───────┬─────────────────┬────────┬─────────┬─────────────┬──────────┐
│ Streams │    OK │ First audio p50 │    p95 │ Slowest │ Speed (RTF) │ Verdict  │
├─────────┼───────┼─────────────────┼────────┼─────────┼─────────────┼──────────┤
│ 25      │ 50/50 │          2.12 s │ 3.60 s │  3.78 s │        0.88 │ keeps up │
└─────────┴───────┴─────────────────┴────────┴─────────┴─────────────┴──────────┘
  /metrics check: server recorded 50 streams, mean first audio 2.03 s (tts_time_to_first_audio_seconds)
  GPU out-of-memory fallbacks since the server started: 7 chunks ran on the CPU
```

- **First audio:** time until the first sound reaches the client.
- **Speed (RTF):** synthesis time divided by audio length. Below 1.00, audio is made faster than it plays, so listeners hear no gaps.

## Conditions

- Windows 11 laptop, NVIDIA GPU with 6 GB of memory, onnxruntime-gpu 1.32 with CUDA.
- Kokoro v1.0 ONNX (full precision) on the GPU: 2 GB memory cap, at most 2 runs on the GPU at once (`KOKORO_GPU_CONCURRENCY=2`), 4 prefetch workers.
- Sharing the GPU: Qwen 2.5 1.5B in Ollama (about 1.76 GB). The web app was not running.
- Prompt: `benchmarks/prompts/medium.txt`, with the stream number added to every sentence (`--unique-text`).

## Before and after the GPU slot fix

25 streams, same method:

| Setup | First audio p50 | p95 | Speed (RTF) | Verdict |
|---|---:|---:|---:|---|
| Before: no limit on concurrent GPU runs | 3.50 s | 7.74 s | 4.70 | falls behind |
| 1 GPU slot | 4.01 s | 6.76 s | 1.21 | falls behind |
| **2 GPU slots (default)** | **2.12 s** | **3.60 s** | **0.88** | **keeps up** |
| 3 GPU slots | 1.88 s | 3.08 s | 2.09 | falls behind (spills to the CPU) |

Without a limit, concurrent runs filled Kokoro's capped GPU memory and spilled to the much slower CPU session: the GPU sat at 2–6% while about four CPU cores were busy. Two slots keep the GPU busy and let the remaining runs queue briefly instead.

## Caveats

- **Results vary between runs.** One run under the same conditions came out at p50 4.10 s, p95 6.90 s and RTF 1.64 (falls behind), with 16 chunks on the CPU. Three later runs kept up. The most likely cause is a cold start, but this is not certain.
- **Raising Kokoro's GPU memory cap to 3 GB** (`KOKORO_GPU_MEM_MB=3072`) gave p50 2.15 s and RTF 0.67, which is not clearly better, so the default stayed at 2 GB.
- **A second copy of Kokoro starves the run.** If the web app is running while `-Standalone` runs, two copies of Kokoro share the GPU and results get worse. One such run gave RTF 1.21 with 34 chunks on the CPU. Stop the app, or test the app itself without `-Standalone`.
