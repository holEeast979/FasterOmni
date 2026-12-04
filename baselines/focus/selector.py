"""Exact upstream FOCUS selection with explicit pixels/timestamps and counters.

Core reference: vendor/FOCUS/focus.py at d469757cd89976117467294fd1f177026d1a627d.
Only its runtime Decord type annotation import is replaced by a protocol object;
all algorithm statements are compiled unchanged from the immutable source AST.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "vendor/FOCUS/focus.py"
CORE_SHA = "404e266328f051c0377688eac72fe5f24b777f52c008bf1103337b261c34beeb"


def question_stem(formatted_question: str, num_options: int) -> str:
    """Extract only the frozen MCQ stem from its exact known formatting.

    Caller retains the immutable original question for the main model. This
    selector API accepts no answer and derives no signals from answer options.
    """
    if not isinstance(formatted_question, str) or num_options not in (2, 3, 4, 5):
        raise ValueError("FOCUS requires the validated two-to-five-option MCQ format")
    lines = formatted_question.strip().splitlines()
    letters = [chr(65 + index) for index in range(num_options)]
    named_suffix = "Answer with the option letter only (" + ", ".join(letters[:-1]) + ", or " + letters[-1] + ")."
    if len(lines) < num_options + 2 or lines[-1].strip() not in {"Answer with the option letter only.", named_suffix}:
        raise ValueError("Unrecognized frozen MCQ suffix")
    body = lines[:-1]
    while body and not body[-1].strip():
        body.pop()
    option_lines = body[-num_options:]
    for index, line in enumerate(option_lines):
        if not re.fullmatch(rf"{chr(65 + index)}\.\s+\S.*", line.strip()):
            raise ValueError("Unrecognized or multiline frozen option block")
    stem = "\n".join(body[:-num_options]).strip()
    if not stem or any(re.match(r"^[A-E]\.\s+", line.strip()) for line in stem.splitlines()):
        raise ValueError("Ambiguous option-like content inside question stem")
    return stem


def request_seed(dataset: str, sample_id: str, seed: int = 42) -> int:
    """Stable per-ID seed; batching/order and prior requests cannot change it."""
    payload = f"FOCUS-v1\0{seed}\0{dataset}\0{sample_id}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def load_core():
    raw = CORE.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != CORE_SHA:
        raise RuntimeError("Pinned upstream FOCUS core checksum mismatch")
    tree = ast.parse(raw, filename=str(CORE))
    # Decord is used only in annotations in the upstream algorithm. Avoid
    # importing a native decoder into the selection process merely for typing.
    tree.body = [node for node in tree.body if not (isinstance(node, ast.ImportFrom) and node.module == "decord")]
    namespace = {"VideoReader": Any, "__name__": "frozen_focus_core"}
    exec(compile(tree, str(CORE), "exec"), namespace)
    return namespace["FOCUS"]


@dataclass(frozen=True)
class FocusSelection:
    indices: tuple[int, ...]
    frame_times_sec: tuple[float, ...]
    pixels: np.ndarray
    metadata: dict


class PyAVIndexedReader:
    """Exact one-pass CPU decoder for tests and explicit diagnostic fallback.

    All frames are decoded once; decoded_frames is measured explicitly. This
    implementation exposes the real decode work separately from scorer reads.
    """
    def __init__(self, video_path):
        import av
        started = time.perf_counter()
        frames, times = [], []
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.base_rate or 0)
            for frame in container.decode(stream):
                if frame.pts is None or frame.time_base is None:
                    raise ValueError("Every decoded candidate requires an actual presentation timestamp")
                frames.append(frame.to_ndarray(format="rgb24"))
                times.append(float(frame.pts * frame.time_base))
        if not frames or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video requires finite positive frame count/fps")
        self._pixels, self._times, self._fps = np.stack(frames), tuple(times), fps
        self.decoded_frames = len(frames)
        self.decode_ms = (time.perf_counter() - started) * 1000
        self.backend = "pyav_exact_one_pass"
        self.read_indices = []

    def __len__(self):
        return len(self._times)

    def get_avg_fps(self):
        return self._fps

    def read(self, indices):
        indices = [int(index) for index in indices]
        if any(index < 0 or index >= len(self) for index in indices):
            raise IndexError("FOCUS selected a frame outside the source")
        self.read_indices.extend(indices)
        return self._pixels[indices].copy(), tuple(self._times[index] for index in indices)


class DecordIndexedReader:
    """Public indexed decoder APIs; dependency frame count remains unknown.

    Reference: vendor/FOCUS/select_keyframe.py:138 and production
    time_alignment.read_uniform_video public get_batch/get_frame_timestamp APIs.
    """
    def __init__(self, video_path, *, num_threads=1, reader_factory=None):
        self._timestamp_offset = 0.0
        self.probe_decoded_frames = 0
        if reader_factory is None:
            import av
            with av.open(str(video_path)) as container:
                first = next(container.decode(video=0), None)
                if first is None or first.pts is None or first.time_base is None:
                    raise ValueError("Native reader requires a real first-frame timestamp")
                actual_first = float(first.pts * first.time_base)
                self.probe_decoded_frames = 1
            from decord import VideoReader, cpu
            reader_factory = lambda path: VideoReader(path, ctx=cpu(0), num_threads=num_threads)
        self._reader = reader_factory(str(video_path))
        if len(self._reader) <= 0:
            raise ValueError("Video contains no frames")
        self.decoded_frames = None
        self.decode_ms = 0.0
        self.backend = "decord_indexed_actual_pts"
        self.read_indices = []
        if self.probe_decoded_frames:
            native_first = np.asarray(self._reader.get_frame_timestamp([0]), dtype=float)
            if native_first.shape != (1, 2) or not np.isfinite(native_first).all():
                raise ValueError("Native reader first timestamp is invalid")
            self._timestamp_offset = actual_first - float(native_first[0, 0])

    def __len__(self):
        return len(self._reader)

    def get_avg_fps(self):
        return float(self._reader.get_avg_fps())

    def read(self, indices):
        indices = [int(index) for index in indices]
        started = time.perf_counter()
        batch = self._reader.get_batch(indices)
        pixels = np.asarray(batch.asnumpy() if hasattr(batch, "asnumpy") else batch)
        stamps = np.asarray(self._reader.get_frame_timestamp(indices), dtype=float)
        self.decode_ms += (time.perf_counter() - started) * 1000
        self.read_indices.extend(indices)
        if stamps.shape != (len(indices), 2) or not np.isfinite(stamps).all():
            raise ValueError("Decoder requires actual finite paired timestamps")
        return pixels.copy(), tuple(float(value) + self._timestamp_offset for value in stamps[:, 0])

    def close(self):
        # Decord exposes resource release through destruction, not a documented
        # close method. Drop this reader's owned reference without guessing APIs.
        self._reader = None


class FocusSelector:
    def __init__(self, scorer, *, core_factory=None, **focus_options):
        self.scorer = scorer
        self.core_factory = core_factory
        self.focus_options = focus_options

    def choose(self, video_path, question_stem, max_frames=32, seed=42, mediareader=None):
        if not isinstance(question_stem, str) or not question_stem.strip():
            raise ValueError("FOCUS requires a nonempty question stem")
        if any(re.match(r"^[A-E]\.\s+", line.strip()) for line in question_stem.splitlines()) or "Answer with the option letter only" in question_stem:
            raise ValueError("FOCUS scorer accepts question stem only")
        if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
            raise ValueError("Positive integer output-frame budget required")
        started = time.perf_counter()
        reader = mediareader if mediareader is not None else DecordIndexedReader(video_path)
        response_start = len(getattr(self.scorer, "responses", ()))
        scored, scorer_calls, scorer_ms = [], 0, 0.0

        def similarity(video, query, indices):
            nonlocal scorer_calls, scorer_ms
            if query != question_stem:
                raise RuntimeError("Unexpected query mutation")
            tick = time.perf_counter()
            scores = list(self.scorer(video, query, list(indices)))
            scorer_ms += (time.perf_counter() - tick) * 1000
            scorer_calls += 1
            scored.extend(int(index) for index in indices)
            if len(scores) != len(indices) or not np.isfinite(scores).all():
                raise ValueError("Scorer must return one finite score per candidate")
            return scores

        core = (self.core_factory or load_core())(similarity_fn=similarity, **self.focus_options)
        k = 1 if len(reader) == 1 else min(max_frames, len(reader)) // 2 * 2
        if k < 1:
            raise ValueError("Temporal patch sampling requires max_frames>=2 for multi-frame videos")
        fps = float(reader.get_avg_fps())
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Reader fps must be positive and finite")
        # Copy the official CLI's adaptive min-gap policy exactly.
        average_spacing = (len(reader) / max(1.0, fps)) / max(1, k)
        min_gap_sec = 0.0 if average_spacing <= .2 else min(.25 * average_spacing, 1.0)
        indices, details = core.select_keyframes(reader, question_stem, k=k, min_gap_sec=min_gap_sec,
                                               rng=np.random.default_rng(seed))
        indices = tuple(int(index) for index in indices)
        if not indices or len(indices) > k or tuple(sorted(set(indices))) != indices:
            raise ValueError("Upstream selector must return sorted unique budgeted indices")
        pixels, stamps = reader.read(indices)
        pixels = np.asarray(pixels)
        if pixels.ndim != 4 or pixels.shape[0] != len(indices) or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
            raise ValueError("Selected payload requires uint8 CPU THWC RGB pixels")
        stamps = tuple(float(value) for value in stamps)
        if len(stamps) != len(indices) or not np.isfinite(stamps).all() or any(b < a for a, b in zip(stamps, stamps[1:])):
            raise ValueError("Selected payload requires matching ordered actual PTS")
        metadata = dict(selector="FOCUS", core_commit="d469757cd89976117467294fd1f177026d1a627d",
                        core_sha256=hashlib.sha256(CORE.read_bytes()).hexdigest(), seed=int(seed),
                        selected_count=len(indices), output_frame_budget=k,
                        candidate_score_calls=scorer_calls, scorer_calls=scorer_calls, scored_frame_queries=len(scored),
                        unique_scored_frames=len(set(scored)), candidate_indices=scored,
                        read_requests=len(reader.read_indices), unique_read_frames=len(set(reader.read_indices)),
                        decoder_returned_frames_observed=len(reader.read_indices),
                        actual_decoded_frames=reader.decoded_frames,
                        actual_decoded_frames_known=reader.decoded_frames is not None,
                        decoder_backend=reader.backend, decoder_ms=reader.decode_ms,
                        scorer_ms=scorer_ms, selector_total_ms=(time.perf_counter()-started)*1000,
                        sampling_details=details, secondary_sampling=False,
                        question_signal="stem_only", audio_policy="caller_preserves_original_audio")
        responses = list(getattr(self.scorer, "responses", ()))[response_start:]
        metadata["scorer_timing_calls"] = responses
        for field in ("scorer_forward_ms", "worker_payload_load_ms", "model_input_preprocess_ms",
                      "model_input_transfer_ms", "score_postprocess_ms", "worker_request_ms",
                      "ipc_payload_encode_ms", "ipc_roundtrip_ms", "ipc_response_decode_ms", "reader_decode_ms"):
            metadata[field + "_total"] = sum(float(row.get(field, 0.) or 0.) for row in responses)
        pixels = np.array(pixels, copy=True)
        pixels.setflags(write=False)
        return FocusSelection(indices, stamps, pixels, metadata)
