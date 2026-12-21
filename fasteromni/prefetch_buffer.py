"""CPU preprocessing prefetch buffer backed by spawned worker processes.

The parent process owns CUDA and model inference. Prefetch workers are
explicitly CPU-only and build a lightweight ``SparseInferencePipeline`` inside
the child process only for the requested ``_select_*`` method. This avoids
pickling the live pipeline, which contains CUDA state, locks, and executors.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import multiprocessing as mp
import os
import sys
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future, ProcessPoolExecutor, TimeoutError
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from .cpu_prepare import CPUPreparationViolation, clone_prepared_for_question
from .cpu_worker import CPUWorkerError, CPUWorkerTimeout, IsolatedCPUWorker, cpu_spawn_environment, supervised_cpu_prepare


_PIPELINE_SELECTORS = {"_prepare_gated", "_prepare_baseline", "_select_baseline", "_select_naive",
                       "_select_sparse", "_select_uniform_matched_k"}
_TIMELINE_LIMIT = 256
_SELECTOR_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "_prepare_gated": {
        "n_min": 4, "n_floor": 0, "strategy": "iframe_uniform", "keep_ratio": .5,
        "max_frames": 32, "seed": 42, "skip_audio": False,
        "gop_filter_mode": "fixed", "min_gop_frames": 10, "min_frames": 8,
        "question_weight_mode": "fixed", "question_type": "",
    },
    "_prepare_baseline": {"max_frames": 32, "skip_audio": False},
    "_select_baseline": {
        "max_frames": 0,
    },
    "_select_uniform_matched_k": {
        "n_min": 4, "n_floor": 24, "keep_ratio": .5, "max_frames": 32, "skip_audio": False,
    },
    "_select_sparse": {
        "alpha": 0.5,
        "keep_ratio": 0.5,
        "variance_threshold": 0.05,
        "min_gop_frames": 10,
        "skip_audio": False,
        "max_frames": 32,
        "max_audio_sec": 0,
        "min_frames": 8,
    },
    "_select_naive": {
        "n_floor": 0,
        "strategy": "uniform",
        "keep_ratio": 0.5,
        "max_frames": 32,
        "seed": 42,
        "skip_audio": False,
        "gop_filter_mode": "fixed",
        "min_gop_frames": 10,
        "min_frames": 8,
        "question_weight_mode": "fixed",
        "question_type": "",
    },
}


def _prefetch_worker_init() -> None:
    """Make every spawned prefetch worker CPU-only before task execution."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _resolve_picklable_callable(module_name: str, qualname: str) -> Callable:
    """Resolve a top-level callable used by model-free unit tests."""
    if "<locals>" in qualname:
        raise TypeError(f"Prefetch callable must be top-level, got {qualname!r}")

    if module_name == "__main__":
        module = sys.modules.get("__mp_main__") or sys.modules["__main__"]
    else:
        module = importlib.import_module(module_name)

    obj: Any = module
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


@dataclass
class _WorkerResult:
    result: Any
    worker_ms: float
    worker_pid: int


def _run_prefetch_task(
    selector_name: str,
    selector_module: str,
    selector_qualname: str,
    select_kwargs: Dict[str, Any],
    timeout: float = 30.0,
) -> _WorkerResult:
    """Execute one selector in a spawned, CPU-only process.

    The delayed import avoids the ``pipeline -> prefetch_buffer -> pipeline``
    import cycle. ``prefetch_capacity=0`` prevents a nested process pool, and
    the selector methods themselves do not load the inference model.
    """
    _prefetch_worker_init()
    supervised = supervised_cpu_prepare(selector_name, selector_module, selector_qualname, select_kwargs, timeout)
    return _WorkerResult(supervised.result, supervised.worker_ms, supervised.worker_pid)


def _stable_value(value: Any) -> Any:
    """Convert ordinary selector parameters to deterministic JSON values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_stable_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _stable_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    return repr(value)


def _selection_depends_on_question(
    selector_name: str,
    select_kwargs: Dict[str, Any],
) -> bool:
    """Return whether changing the question can change selected frames."""
    if selector_name in {"_prepare_baseline", "_select_baseline", "_select_sparse", "_select_uniform_matched_k"}:
        return False
    if selector_name in {"_prepare_gated", "_select_naive"}:
        strategy = str(select_kwargs.get("strategy", "uniform"))
        weight_mode = str(select_kwargs.get("question_weight_mode", "fixed"))
        return (
            strategy in {"iframe_semantic", "iframe_semantic_safe"}
            or weight_mode != "fixed"
        )
    return True


@dataclass
class PrefetchEntry:
    """One in-flight or ready item in the LRU buffer."""

    future: Future
    submit_time: float
    submit_perf: float
    video_path: str
    selector_name: str
    cache_key: str
    ready_perf: Optional[float] = None
    worker_accounted: bool = False

    def is_ready(self) -> bool:
        return self.future.done()

    def get_result(self, timeout: Optional[float] = None) -> _WorkerResult:
        return self.future.result(timeout=timeout)


class PrefetchRingBuffer:
    """Capacity-bounded CPU producer/consumer buffer with process isolation.

    ``capacity=2`` forms a double buffer: one entry can be consumed by the GPU
    path while another is filled by a CPU worker. Entries stay reusable for
    multiple questions from the same video and are evicted in true LRU order.
    """

    def __init__(
        self,
        capacity: int = 2,
        max_workers: int = 2,
        timeout: float = 30.0,
    ):
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")

        self._capacity = int(capacity)
        self._max_workers = int(max_workers)
        self._timeout = float(timeout)
        self._cache: OrderedDict[str, PrefetchEntry] = OrderedDict()
        self._lock = threading.RLock()
        self._closed = False
        self._executor: Optional[ProcessPoolExecutor] = None
        self._sync_worker = IsolatedCPUWorker()
        self._timeline = deque(maxlen=_TIMELINE_LIMIT)
        self._timeline_dropped = 0

        self._stats: Dict[str, Any] = {
            "hits": 0,
            "misses": 0,
            "timeouts": 0,
            "errors": 0,
            "evictions": 0,
            "submits": 0,
            "duplicate_submits": 0,
            "ready_hits": 0,
            "worker_ms": 0.0,
            "wait_ms": 0.0,
            "worker_failures": 0,
            "releases": 0,
        }

    def _ensure_executor_locked(self) -> Optional[ProcessPoolExecutor]:
        if self._capacity == 0 or self._closed:
            return None
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=self._max_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_prefetch_worker_init,
            )
        return self._executor

    @staticmethod
    def _selector_identity(select_fn: Callable) -> tuple[str, str, str]:
        return (
            getattr(select_fn, "__name__", type(select_fn).__name__),
            getattr(select_fn, "__module__", ""),
            getattr(select_fn, "__qualname__", getattr(select_fn, "__name__", "")),
        )

    @staticmethod
    def _question_dependent(
        select_fn: Callable,
        selector_name: str,
        select_kwargs: Dict[str, Any],
    ) -> bool:
        if selector_name in {"_prepare_gated", "_select_naive"}:
            return _selection_depends_on_question(selector_name, select_kwargs)
        override = getattr(select_fn, "_prefetch_question_dependent", None)
        if override is not None:
            return bool(override)
        return _selection_depends_on_question(selector_name, select_kwargs)

    @staticmethod
    def _make_key(
        video_path: str,
        selector_name: str,
        select_kwargs: Dict[str, Any],
        question_dependent: bool,
    ) -> str:
        """Build a key from every preprocessing-relevant selector parameter."""
        params: Dict[str, Any] = {
            "video_path": os.path.realpath(str(video_path)),
            "selector": selector_name,
            "key_policy": "local_media_stat_v2",
        }
        try:
            stat = os.stat(params["video_path"])
            params["source_stat"] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}
        except FileNotFoundError:
            # A non-existent fixture path remains deterministic. Real preparation
            # fails visibly rather than reusing another video's cached result.
            params["source_stat"] = None
        canonical_kwargs = dict(_SELECTOR_DEFAULTS.get(selector_name, {}))
        canonical_kwargs.update(select_kwargs)
        for key, value in canonical_kwargs.items():
            if key in {"video_path", "conversation", "question", "question_type"}:
                continue
            params[str(key)] = _stable_value(value)

        if question_dependent:
            params["question"] = str(canonical_kwargs.get("question", ""))
            params["question_type"] = str(canonical_kwargs.get("question_type", ""))

        payload = json.dumps(
            params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _append_timeline_locked(self, event: str, **fields: Any) -> None:
        if len(self._timeline) == self._timeline.maxlen:
            self._timeline_dropped += 1
        self._timeline.append({
            "event": event,
            "wall_time": time.time(),
            "perf_time": time.perf_counter(),
            **fields,
        })

    def _future_done(
        self,
        cache_key: str,
        entry: PrefetchEntry,
        future: Future,
    ) -> None:
        ready_perf = time.perf_counter()
        worker_ms = 0.0
        worker_pid: Optional[int] = None
        status = "ready"
        try:
            wrapped = future.result()
            worker_ms = float(wrapped.worker_ms)
            worker_pid = int(wrapped.worker_pid)
        except BaseException as exc:
            status = "cancelled" if future.cancelled() else "error"
            worker_pid = getattr(exc, "worker_pid", None)
            error = f"{type(exc).__name__}: {exc}"
        else:
            error = ""

        with self._lock:
            entry.ready_perf = ready_perf
            if not entry.worker_accounted:
                self._stats["worker_ms"] += worker_ms
                entry.worker_accounted = True
            if status == "error":
                self._stats["worker_failures"] += 1
            self._append_timeline_locked(
                status,
                key=cache_key,
                video_path=entry.video_path,
                selector=entry.selector_name,
                worker_ms=worker_ms,
                worker_pid=worker_pid,
                elapsed_ms=(ready_perf - entry.submit_perf) * 1000.0,
                error=error,
            )

    def submit_prefetch(
        self,
        video_path: str,
        select_fn: Callable,
        select_kwargs: Dict[str, Any],
    ) -> Optional[str]:
        """Submit CPU preprocessing and return its cache-key handle.

        The caller should retain the handle and call :meth:`release` after all
        questions for that video finish. Explicit release is important for a
        two-slot buffer: it frees the consumed current-video slot before the
        producer submits the video after ``next``.
        """
        if self._capacity == 0:
            return None

        selector_name, selector_module, selector_qualname = self._selector_identity(select_fn)
        question_dependent = self._question_dependent(
            select_fn, selector_name, select_kwargs)
        cache_key = self._make_key(
            video_path, selector_name, select_kwargs, question_dependent)

        with self._lock:
            if self._closed:
                return None
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                self._stats["duplicate_submits"] += 1
                self._append_timeline_locked(
                    "duplicate_submit", key=cache_key, video_path=video_path,
                    selector=selector_name)
                return cache_key

            while len(self._cache) >= self._capacity:
                evicted_key, evicted = self._cache.popitem(last=False)
                if not evicted.is_ready():
                    evicted.future.cancel()
                self._stats["evictions"] += 1
                self._append_timeline_locked(
                    "evict", key=evicted_key, video_path=evicted.video_path,
                    selector=evicted.selector_name)

            executor = self._ensure_executor_locked()
            if executor is None:
                return None
            try:
                # Spawn imports the main module before the initializer runs.
                # Hide CUDA while each worker is created so even those imports
                # see a CPU-only environment. The already-initialized parent
                # CUDA context is unaffected and the original value is restored
                # immediately after the synchronous spawn performed by submit.
                with cpu_spawn_environment():
                    future = executor.submit(
                        _run_prefetch_task,
                        selector_name,
                        selector_module,
                        selector_qualname,
                        dict(select_kwargs),
                        self._timeout,
                    )
            except BaseException as exc:
                self._stats["errors"] += 1
                self._append_timeline_locked(
                    "submit_error", key=cache_key, video_path=video_path,
                    selector=selector_name,
                    error=f"{type(exc).__name__}: {exc}")
                return None

            entry = PrefetchEntry(
                future=future,
                submit_time=time.time(),
                submit_perf=time.perf_counter(),
                video_path=str(video_path),
                selector_name=selector_name,
                cache_key=cache_key,
            )
            self._cache[cache_key] = entry
            self._stats["submits"] += 1
            self._append_timeline_locked(
                "submit", key=cache_key, video_path=video_path,
                selector=selector_name, question_dependent=question_dependent)

        # A callback can run inline when registered on an already-done Future.
        future.add_done_callback(
            lambda done, key=cache_key, item=entry: self._future_done(key, item, done)
        )
        return cache_key

    def release(
        self,
        handle: Optional[str] = None,
        *,
        video_path: Optional[str] = None,
        select_fn: Optional[Callable] = None,
        select_kwargs: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Release one video after its full question group is consumed.

        Passing the handle returned by :meth:`submit_prefetch` is the preferred
        and cheapest form.  The keyword form is provided for evaluation loops
        that already retain ``video_path``, selector, and selector arguments.
        Returns ``True`` when an entry was removed.
        """
        cache_key = handle
        if cache_key is None:
            if video_path is None or select_fn is None or select_kwargs is None:
                return False
            selector_name, _, _ = self._selector_identity(select_fn)
            question_dependent = self._question_dependent(
                select_fn, selector_name, select_kwargs)
            cache_key = self._make_key(
                video_path, selector_name, select_kwargs, question_dependent)

        with self._lock:
            entry = self._cache.pop(cache_key, None)
            if entry is None:
                return False
            if not entry.is_ready():
                entry.future.cancel()
            self._stats["releases"] += 1
            self._append_timeline_locked(
                "release", key=cache_key, video_path=entry.video_path,
                selector=entry.selector_name)
            return True

    @staticmethod
    def _rebuild_conversation(video_path: str, question: str) -> list:
        video_ele = {"type": "video", "video": str(video_path)}
        return [{
            "role": "user",
            "content": [video_ele, {"type": "text", "text": question}],
        }]

    def _sync_fallback(
        self,
        video_path: str,
        select_fn: Callable,
        select_kwargs: Dict[str, Any],
        reason: str,
        cache_key: str,
    ) -> Any:
        with self._lock:
            self._append_timeline_locked(
                "fallback", key=cache_key, video_path=video_path,
                selector=getattr(select_fn, "__name__", ""), reason=reason)
        name, module, qualname = self._selector_identity(select_fn)
        try:
            wrapped = self._sync_worker.run(name, module, qualname, select_kwargs, self._timeout)
        except CPUWorkerError as error:
            with self._lock:
                self._stats["errors"] += 1
                if isinstance(error, CPUWorkerTimeout):
                    self._stats["timeouts"] += 1
                self._append_timeline_locked("prepare_error", key=cache_key, video_path=video_path,
                                             reason=error.reason, worker_pid=error.worker_pid, error=str(error))
            raise
        return clone_prepared_for_question(wrapped.result, video_path, str(select_kwargs.get("question", "")))

    def get(
        self,
        video_path: str,
        select_fn: Callable,
        select_kwargs: Dict[str, Any],
    ) -> Any:
        """Consume a prefetched item or synchronously fall back on a miss."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Prefetch buffer is closed")
        if self._capacity == 0:
            return self._sync_fallback(video_path, select_fn, select_kwargs, "disabled", "disabled")

        selector_name, _, _ = self._selector_identity(select_fn)
        question_dependent = self._question_dependent(
            select_fn, selector_name, select_kwargs)
        cache_key = self._make_key(
            video_path, selector_name, select_kwargs, question_dependent)

        with self._lock:
            entry = self._cache.get(cache_key)
            if entry is not None:
                self._cache.move_to_end(cache_key)
            else:
                self._stats["misses"] += 1
                self._append_timeline_locked(
                    "miss", key=cache_key, video_path=video_path,
                    selector=selector_name)

        if entry is None:
            return self._sync_fallback(
                video_path, select_fn, select_kwargs, "miss", cache_key)

        was_ready = entry.is_ready()
        wait_started = time.perf_counter()
        try:
            wrapped = entry.get_result(timeout=self._timeout)
        except (TimeoutError, CPUWorkerTimeout) as exc:
            wait_ms = (time.perf_counter() - wait_started) * 1000.0
            with self._lock:
                self._stats["timeouts"] += 1
                self._stats["wait_ms"] += wait_ms
                if self._cache.get(cache_key) is entry:
                    self._cache.pop(cache_key, None)
                entry.future.cancel()
                self._append_timeline_locked(
                    "timeout", key=cache_key, video_path=video_path,
                    selector=selector_name, wait_ms=wait_ms,
                    worker_pid=getattr(exc, "worker_pid", None), reason=getattr(exc, "reason", "consumer_wait_timeout"),
                    error=f"{type(exc).__name__}: {exc}")
            return self._sync_fallback(
                video_path, select_fn, select_kwargs, "timeout", cache_key)
        except BaseException as exc:
            wait_ms = (time.perf_counter() - wait_started) * 1000.0
            with self._lock:
                self._stats["errors"] += 1
                self._stats["wait_ms"] += wait_ms
                if self._cache.get(cache_key) is entry:
                    self._cache.pop(cache_key, None)
                self._append_timeline_locked(
                    "error", key=cache_key, video_path=video_path,
                    selector=selector_name, wait_ms=wait_ms,
                    error=f"{type(exc).__name__}: {exc}")
            return self._sync_fallback(
                video_path, select_fn, select_kwargs, "error", cache_key)

        wait_ms = (time.perf_counter() - wait_started) * 1000.0
        with self._lock:
            self._stats["hits"] += 1
            self._stats["wait_ms"] += wait_ms
            if not entry.worker_accounted:
                self._stats["worker_ms"] += float(wrapped.worker_ms)
                entry.worker_accounted = True
            if was_ready:
                self._stats["ready_hits"] += 1
            self._append_timeline_locked(
                "hit", key=cache_key, video_path=video_path,
                selector=selector_name, ready=was_ready, wait_ms=wait_ms,
                worker_ms=float(wrapped.worker_ms),
                worker_pid=int(wrapped.worker_pid))

        try:
            return clone_prepared_for_question(wrapped.result, video_path, str(select_kwargs.get("question", "")))
        except CPUPreparationViolation as error:
            with self._lock:
                if self._cache.get(cache_key) is entry:
                    self._cache.pop(cache_key, None)
                self._stats["errors"] += 1
                self._append_timeline_locked("invalid_prepared_identity", key=cache_key, video_path=video_path, error=str(error))
            raise

    def stats(self) -> Dict[str, Any]:
        """Return counters plus a bounded producer/consumer timeline."""
        with self._lock:
            total = self._stats["hits"] + self._stats["misses"]
            hit_rate = self._stats["hits"] / total if total else 0.0
            ready_hit_rate = (
                self._stats["ready_hits"] / self._stats["hits"]
                if self._stats["hits"] else 0.0
            )
            return {
                **self._stats,
                "hit_rate": hit_rate,
                "ready_hit_rate": ready_hit_rate,
                "cache_size": len(self._cache),
                "capacity": self._capacity,
                "closed": self._closed,
                "timeline_dropped": self._timeline_dropped,
                "timeline": [dict(item) for item in self._timeline],
            }

    def shutdown(self, wait: bool = True) -> None:
        """Idempotently cancel pending work and close worker processes."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for entry in self._cache.values():
                if not entry.is_ready():
                    entry.future.cancel()
            self._cache.clear()
            executor = self._executor
            self._executor = None
            self._append_timeline_locked("shutdown", wait=bool(wait))

        if executor is not None:
            executor.shutdown(wait=wait, cancel_futures=True)
        self._sync_worker.close()

    def __enter__(self) -> "PrefetchRingBuffer":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.shutdown(wait=True)
