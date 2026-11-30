from __future__ import annotations

import contextlib
import json
import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from kokoro_stream.engine.base import EngineError
from kokoro_stream.engine.phonemize import Phonemizer, build_phonemizer

logger = logging.getLogger(__name__)

MAX_TOKENS = 510
TOKEN_CACHE_SIZE = 512
SAMPLE_RATE = 24000
CUDA = "CUDAExecutionProvider"
DIRECTML = "DmlExecutionProvider"
CPU = "CPUExecutionProvider"
# "auto" means: CUDA when this onnxruntime build has it, otherwise the CPU. DirectML is left out on
# purpose: it fails on the grouped ConvTranspose in Kokoro's F0 upsampler (onnxruntime-directml
# 1.24), so it is only used when named explicitly, and even then it is probed at startup.
AUTO_PROVIDERS = (CUDA, CPU)
DEVICES = {CUDA: "cuda", DIRECTML: "directml", CPU: "cpu"}


def expand_providers(requested: Sequence[str]) -> list[str]:
    expanded: list[str] = []
    for name in requested:
        for item in AUTO_PROVIDERS if name.lower() == "auto" else (name,):
            if item not in expanded:
                expanded.append(item)
    return expanded


def select_providers(requested: Sequence[str], available: Sequence[str]) -> list[str]:
    chosen = [name for name in expand_providers(requested) if name in available]
    if CPU not in chosen:
        chosen.append(CPU)
    return chosen


def provider_options(providers: Sequence[str], gpu_mem_mb: int = 0) -> list[dict[str, Any]]:
    options: list[dict[str, Any]] = []
    for name in providers:
        if name == CUDA:
            cuda: dict[str, Any] = {
                # The default cuDNN search is EXHAUSTIVE, which benchmarks every convolution
                # algorithm the first time it sees an input shape. Every sentence length is a new
                # shape, so that would add seconds to many requests. HEURISTIC doesn't benchmark.
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": "1",
                # Grow the memory pool by what is asked for, not in doubling steps, and keep
                # cuDNN's scratch space small: the GPU is shared with the LLM, and an
                # out-of-memory error there took the whole server down under load.
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_use_max_workspace": "0",
            }
            if gpu_mem_mb > 0:
                cuda["gpu_mem_limit"] = str(gpu_mem_mb * 1024 * 1024)
            options.append(cuda)
        else:
            options.append({})
    return options


def is_gpu_memory_error(error: BaseException) -> bool:
    text = str(error).lower()
    return any(
        marker in text
        for marker in (
            "out of memory",
            "cudaerrormemoryallocation",
            "failed to allocate",
            # The arena hit KOKORO_GPU_MEM_MB: "BFCArena::AllocateRawInternal Available memory of
            # 35164928 is smaller than requested bytes of 313362432" (seen at 25 streams).
            "bfcarena",
            "is smaller than requested bytes",
            # cuBLAS creates a handle per thread on first use; with the GPU full that fails as
            # "CUBLAS failure 3: the resource allocation failed" (also seen at 25 streams).
            "resource allocation failed",
            "cublas_status_alloc_failed",
        )
    )


def load_vocab(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    vocab = config.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise EngineError(f"no vocab found in {path}")
    return {symbol: int(index) for symbol, index in vocab.items()}


class KokoroEngine:
    sample_rate = SAMPLE_RATE

    def __init__(
        self,
        model_path: str,
        voices_path: str,
        vocab_path: str,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        intra_op_threads: int = 2,
        phonemizer: Phonemizer | None = None,
        phonemizer_preference: str = "auto",
        gpu_mem_mb: int = 2048,
        gpu_concurrency: int = 2,
    ) -> None:
        self._gpu_mem_mb = gpu_mem_mb
        self._gpu_concurrency = max(1, gpu_concurrency)
        self._cpu_overflow: Any = None
        self._overflow_lock = threading.Lock()
        self.cpu_overflow_runs = 0
        try:
            import onnxruntime
        except ImportError as error:
            raise EngineError("onnxruntime is not installed") from error
        for label, path in (("model", model_path), ("voices", voices_path), ("vocab", vocab_path)):
            if not Path(path).is_file():
                raise EngineError(f"{label} file not found: {path}")
        wanted = expand_providers(providers)
        if CUDA in wanted and hasattr(onnxruntime, "preload_dlls"):
            # onnxruntime-gpu 1.21+ can load CUDA and cuDNN from the nvidia-* pip packages, so no
            # system-wide CUDA install is needed.
            try:
                onnxruntime.preload_dlls()
            except Exception as error:  # a missing DLL shows up below as a CPU fallback
                logger.debug("onnxruntime.preload_dlls failed: %s", error)
        self._onnxruntime = onnxruntime
        self._model_path = model_path
        self._intra_op_threads = intra_op_threads
        with np.load(voices_path) as archive:
            self._voices = {name: archive[name] for name in archive.files}
        self._vocab = load_vocab(Path(vocab_path))
        self._phonemizer = phonemizer or build_phonemizer(phonemizer_preference)
        self._token_cache: OrderedDict[str, tuple[int, ...]] = OrderedDict()
        self._token_lock = threading.Lock()

        self._open(select_providers(providers, onnxruntime.get_available_providers()))
        if self.device != "cpu":
            # A GPU provider can load fine and still fail on an operator at run time (DirectML
            # does on this model), so prove it works once now instead of failing real requests.
            try:
                self._probe()
            except Exception as error:
                logger.warning("Kokoro failed on %s (%s); falling back to the CPU", self.device, error)
                self._open([CPU])
        if any(name in wanted for name in (CUDA, DIRECTML)) and self.device == "cpu":
            logger.warning(
                "a GPU provider was requested but Kokoro is running on the CPU (onnxruntime offers: %s). "
                "For an NVIDIA GPU install onnxruntime-gpu (pip install -e \".[kokoro-gpu]\").",
                ", ".join(onnxruntime.get_available_providers()),
            )
        else:
            logger.info("Kokoro runs on %s (%s)", self.device, ", ".join(self.active_providers))

    def _new_session(self, providers: list[str]) -> Any:
        onnxruntime = self._onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = self._intra_op_threads
        options.inter_op_num_threads = 1
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        if DIRECTML in providers:
            options.enable_mem_pattern = False  # required by DirectML
        return onnxruntime.InferenceSession(
            self._model_path,
            sess_options=options,
            providers=providers,
            provider_options=provider_options(providers, self._gpu_mem_mb),
        )

    def _overflow_session(self) -> Any:
        """A CPU session for chunks the GPU has no memory for, created on first need."""
        with self._overflow_lock:
            if self._cpu_overflow is None:
                logger.warning(
                    "the GPU ran out of memory for Kokoro; running overflow chunks on the CPU. "
                    "Lower PREFETCH_WORKERS, raise KOKORO_GPU_MEM_MB or free GPU memory to avoid this."
                )
                self._cpu_overflow = self._new_session([CPU])
            return self._cpu_overflow

    def _open(self, providers: list[str]) -> None:
        self.providers = providers
        self._session = self._new_session(providers)
        # What actually loaded: onnxruntime silently drops a GPU provider whose libraries fail to
        # load, so the requested list is not proof that the GPU is in use.
        self.active_providers = list(self._session.get_providers())
        self.device = DEVICES.get(self.active_providers[0], self.active_providers[0])
        # DirectML sessions do not support concurrent run() calls. On CUDA, every concurrent run
        # needs its own activations inside the capped arena: past a few at once the arena runs
        # out and chunks spill to the much slower CPU session. One GPU executes them one after
        # another anyway, so a few slots keep it busy and let the rest queue briefly instead.
        if self.device == "directml":
            self._run_lock = threading.Lock()
        elif self.device == "cuda":
            self._run_lock = threading.BoundedSemaphore(self._gpu_concurrency)
        else:
            self._run_lock = contextlib.nullcontext()
        input_names = {entry.name for entry in self._session.get_inputs()}
        self._token_input = "tokens" if "tokens" in input_names else "input_ids"

    def _probe(self) -> None:
        voice = next(iter(self._voices))
        tokens = list(range(16, 48))
        self._run(tokens, self._voices[voice][len(tokens)].astype(np.float32), 1.0)

    def _run(self, tokens: list[int], style: np.ndarray, speed: float) -> np.ndarray:
        inputs = {
            self._token_input: np.array([[0, *tokens, 0]], dtype=np.int64),
            "style": style.reshape(1, -1),
            "speed": np.array([speed], dtype=np.float32),
        }
        try:
            with self._run_lock:
                audio = self._session.run(None, inputs)[0]
        except Exception as error:
            if self.device == "cpu" or not is_gpu_memory_error(error):
                raise
            # Under load the shared GPU can run out of memory. Slower audio beats a failed stream.
            self.cpu_overflow_runs += 1
            audio = self._overflow_session().run(None, inputs)[0]
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    def voices(self) -> list[str]:
        return sorted(self._voices)

    def tokenize(self, text: str) -> list[int]:
        with self._token_lock:
            cached = self._token_cache.get(text)
            if cached is not None:
                self._token_cache.move_to_end(text)
                return list(cached)
        phonemes = self._phonemizer.phonemize(text)
        tokens = [self._vocab[symbol] for symbol in phonemes if symbol in self._vocab][:MAX_TOKENS]
        with self._token_lock:
            self._token_cache[text] = tuple(tokens)
            while len(self._token_cache) > TOKEN_CACHE_SIZE:
                self._token_cache.popitem(last=False)
        return tokens

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> np.ndarray:
        if voice not in self._voices:
            raise EngineError(f"unknown voice: {voice}")
        tokens = self.tokenize(text)
        if not tokens:
            return np.zeros(0, dtype=np.float32)
        style = self._voices[voice][len(tokens)].astype(np.float32)
        return self._run(tokens, style, speed)
