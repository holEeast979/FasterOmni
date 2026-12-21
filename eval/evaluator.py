"""Source-bound declarative evaluator, retaining every predeclared denominator.

Model/weights/CUDA initialization is explicit behind --execute-gpu. Local tests
inject a CPU fixture runtime and exercise this same arm/group/error machinery.
API patterns come from the validated pipeline and gpu_run/run_plan.py (10/11).
"""
from __future__ import annotations
from collections import Counter, defaultdict
import copy
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

from .experiment import configure_imports

configure_imports()

from .arm_config import ALL_ARMS, Arm, cohort_rows


class GlobalFatal(RuntimeError):
    pass


class MethodUnavailable(RuntimeError):
    pass


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def atomic(path, value):
    temporary = Path(path).with_suffix(Path(path).suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    temporary.replace(path)


def digest(value):
    import torch
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        return hashlib.sha256(str((tuple(tensor.shape), tensor.dtype)).encode()
            + tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
    if isinstance(value, dict):
        return hashlib.sha256(json.dumps({k: digest(v) for k, v in sorted(value.items())}, sort_keys=True).encode()).hexdigest()
    if isinstance(value, (tuple, list)):
        return hashlib.sha256(json.dumps([digest(v) for v in value]).encode()).hexdigest()
    if hasattr(value, "tobytes"):
        return hashlib.sha256(value.tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def choice(text, target, options):
    match = re.match(r"^\s*[\[(]?([A-E])[\])]?\s*(?:[.:：、]|$)", str(text), re.I)
    if match is None:
        match = re.search(r"(?:answer|答案|选项)\s*[:：]\s*[\[(]?([A-E])\b", str(text), re.I)
    prediction = match.group(1).upper() if match and match.group(1).upper() in "ABCDE"[:options] else None
    return prediction, prediction == target


def question_stem(sample):
    # Selectors receive only the question, with answer options/key excluded.
    explicit = sample.get("source_annotation_question")
    if explicit:
        return str(explicit).strip()
    from baselines.focus.selector import question_stem as extract
    return extract(str(sample["question"]), sample["num_options"])


def error_scope(error):
    value = str(error).split("\nTraceback", 1)[0].lower()
    if value.strip() == "oom" or any(s in value for s in ("cuda out of memory", "cuda unavailable", "device-side assert", "illegal memory", "no space left", "model load")):
        return "global"
    if any(s in value for s in ("alignmenterror", "position mismatch", "coordinate mismatch", "shared input identity")):
        return "global"
    return "sample"


def expected_forced_iframe_no_frames(row):
    """One scoped scientific failure for a forced-I-frame source with zero extractable frames."""
    metadata = (row.get("input_metadata") or {}).get("prepared_metadata") or {}
    stats = metadata.get("decoder_stats") or {}
    exact_zero=lambda mapping,key:key in mapping and type(mapping[key]) is int and mapping[key]==0
    return (row.get("arm") == "forced_iframe_mvbench" and row.get("status") == "error"
        and str(row.get("error", "")).split("\nTraceback", 1)[0] in {
            "No frames extracted", "RuntimeError: No frames extracted", "Selection failed: No frames extracted"}
        and exact_zero(row,"num_frames_input") and metadata.get("selection_error") == "No frames extracted"
        and exact_zero(metadata,"selected_gops") and exact_zero(stats,"returned_frames"))


def decoder_evidence(metadata):
    stats = metadata.get("decoder_stats") or {}
    return {"actual_reader_backend": metadata.get("actual_reader_backend", metadata.get("decoder_backend")),
        "reader_fallback_reason": metadata.get("fallback_reason"),
        "source_frame_count": metadata.get("total_reader_frames", metadata.get("total_frames")),
        "decoder_returned_frames_observed": stats.get("decoded_frames", metadata.get("decoder_returned_frames_observed")),
        "actual_decoded_frames": stats.get("decoded_frames", metadata.get("actual_decoded_frames", metadata.get("decoder_returned_frames_observed"))),
        "decoder_internal_work_frames": None,
        "decoder_work_count_scope": "PyAV_frame_objects_observed" if "decoded_frames" in stats else metadata.get("decoder_work_count_scope", "unknown"),
        "decode_method": stats.get("method"), "decode_fallback_reason": stats.get("fallback_reason"),
        "seek_emitted_frames": stats.get("seek_emitted_frames"), "sequential_emitted_frames": stats.get("sequential_emitted_frames"),
        "timestamp_scan_entries": metadata.get("timestamp_scan_entries"), "timestamp_scan_decoder_work_frames": None,
        "auxiliary_scoring_ms": metadata.get("auxiliary_scoring_ms", metadata.get("scorer_ms", 0.)),
        "auxiliary_scoring_calls": metadata.get("auxiliary_scoring_calls", metadata.get("candidate_score_calls", 0)),
        "candidate_frame_reads": metadata.get("candidate_frame_reads", metadata.get("read_requests")),
        "focus_scorer_model_call_ms": metadata.get("scorer_forward_ms_total"),
        "focus_model_input_preprocess_ms": metadata.get("model_input_preprocess_ms_total"),
        "focus_model_input_transfer_ms": metadata.get("model_input_transfer_ms_total"),
        "focus_score_postprocess_ms": metadata.get("score_postprocess_ms_total"),
        "focus_ipc_roundtrip_ms": metadata.get("ipc_roundtrip_ms_total"),
        "focus_reader_decode_ms": metadata.get("reader_decode_ms_total"),
        "selector_metadata": metadata.get("focus", {})}


class RealRuntime:
    """One persistent model, separate request-scoped policy/cache objects per arm."""
    def __init__(self, model_dir, *, focus_selector=None, focus_reader_factory=None, focus_config=None, audit_pixels=False):
        import torch
        from fasteromni.pipeline import SparseInferencePipeline
        self.focus_selector = focus_selector
        self.focus_reader_factory = focus_reader_factory
        self.focus_config = focus_config
        self._injected_focus = focus_selector is not None
        self.audit_pixels = audit_pixels
        self.focus_owner = None
        self.focus_arm_startup = None
        self.base = SparseInferencePipeline(model_dir=str(model_dir), dtype="bf16")
        started = time.perf_counter()
        try:
            self.base.load_model()
        except Exception as error:
            raise GlobalFatal("Model load failure: " + str(error)) from error
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.model_load_ms = (time.perf_counter() - started) * 1000
        self.pipe = None
        self.current = {}
        self.trace_events = []
        self.inferences = []

    def open_arm(self, arm):
        if arm.name in getattr(self, "blocked_methods", {}):
            raise MethodUnavailable(self.blocked_methods[arm.name]["reason"])
        from fasteromni.pipeline import SparseInferencePipeline
        from fasteromni.encoder_cache import EncoderCacheHook
        self.focus_arm_startup = None
        if arm.selector == "focus" and self.focus_selector is None and hasattr(self, "focus_config"):
            if self.focus_config is None:
                raise MethodUnavailable("FOCUS arm requires explicit audited worker/checkpoint configuration")
            started = time.perf_counter()
            try:
                from baselines.focus.runtime import build_focus_runtime
                self.focus_owner = build_focus_runtime(self.focus_config)
            except BaseException as error:
                if isinstance(error, KeyboardInterrupt) or error_scope(str(error)) == "global":
                    raise GlobalFatal("Global FOCUS startup resource failure: " + str(error)) from error
                raise MethodUnavailable("FOCUS startup failed: " + str(error)) from error
            self.focus_selector = self.focus_owner.selector
            self.focus_reader_factory = self.focus_owner.reader_factory
            self.focus_arm_startup = {"startup_wall_ms": (time.perf_counter()-started)*1000,
                                      "worker": self.focus_owner.startup_receipt}
        self.arm = arm
        self.pipe = SparseInferencePipeline(model_dir=self.base.model_dir, dtype="bf16",
            prefetch_capacity=2 if arm.async_prefetch else 0, encoder_cache_capacity=2,
            token_module=arm.token_module, enable_pruning=arm.token_module != "none",
            vtw_layers=arm.vtw_layers, visual_keep_ratio=arm.visual_keep_ratio,
            audio_keep_ratio=arm.audio_keep_ratio)
        self.pipe._model, self.pipe._proc, self.pipe._fe = self.base._model, self.base._proc, self.base._fe
        if arm.encoder_reuse:
            self.pipe._encoder_cache = EncoderCacheHook(self.pipe._model, max_media_entries=2)
            self.pipe._encoder_cache.enable()
        self.current, self.trace_events, self.inferences = {}, [], []
        original = self.pipe._run_inference
        def capture(selected, result, *args, **kwargs):
            self.current = {"cache_identity": selected.cache_identity, "frame_indices": selected.frame_indices,
                "frame_pts": selected.frame_pts, "frame_times_sec": selected.frame_times_sec,
                "media_pixels_hash": digest(selected.videos) if self.audit_pixels else None,
                "waveform_hash": digest(selected.audio) if self.audit_pixels else None,
                "prepared_metadata": copy.deepcopy(selected.metadata)}
            started = time.perf_counter()
            try:
                return original(selected, result, *args, **kwargs)
            finally:
                self.inferences.append({"start_perf": started, "end_perf": time.perf_counter(), "video_path": selected.video_path})
        self.pipe._run_inference = capture
        append = self.pipe._prefetch_buffer._append_timeline_locked
        def event(name, **fields):
            append(name, **fields)
            self.trace_events.append(dict(self.pipe._prefetch_buffer._timeline[-1]))
        self.pipe._prefetch_buffer._append_timeline_locked = event

    def health_check(self, sample):
        """Fixed nonformal none-module request after method cleanup."""
        result = self.base.run_baseline(sample["video_path"], sample["question"], max_frames=32,
            max_new_tokens=4, token_module="none")
        if result.error:
            raise GlobalFatal("Fixed post-method health check failed: " + result.error)
        return {"dataset": sample["dataset"], "id": sample["id"], "status": "ok"}

    def selector(self, sample):
        arm = self.arm
        common = dict(video_path=sample["video_path"], question="", max_frames=arm.max_frames, skip_audio=False)
        if arm.selector == "uniform":
            return self.pipe._select_baseline, common
        if arm.selector == "gated":
            return self.pipe._prepare_gated, dict(common, n_min=arm.n_min, n_floor=arm.n_floor, strategy="iframe_uniform", keep_ratio=arm.frame_keep_ratio, seed=arm.seed)
        if arm.selector == "uniform_matched_k":
            return self.pipe._select_uniform_matched_k, dict(common, n_min=arm.n_min, n_floor=arm.n_floor, keep_ratio=arm.frame_keep_ratio)
        if arm.selector == "forced_iframe":
            return self.pipe._select_naive, dict(common, strategy="iframe_uniform", n_floor=arm.n_floor, keep_ratio=arm.frame_keep_ratio, seed=arm.seed)
        raise ValueError("FOCUS uses its explicit question-conditioned preparation bridge")

    def prepare(self, sample):
        if self.arm.selector == "focus":
            return self.prepare_focus(sample)
        selector, kwargs = self.selector(sample)
        return self.pipe._prefetch_buffer.get(sample["video_path"], selector, kwargs)

    def prepare_focus(self, sample):
        if self.focus_selector is None or self.focus_reader_factory is None:
            raise MethodUnavailable("FOCUS checkpoint/scorer/reader has not been explicitly configured")
        import numpy as np
        import torch
        from fasteromni.pipeline import SelectedFrames, extract_audio_from_video
        from baselines.focus.selector import request_seed
        started = time.perf_counter()
        allocator_before = {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved()}
        torch.cuda.empty_cache()
        allocator_after = {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved()}
        reader = self.focus_reader_factory(sample["video_path"])
        try:
            from fasteromni.time_alignment import legal_uniform_frame_count
            legal_budget = legal_uniform_frame_count(len(reader), self.arm.max_frames, video_fps=reader.get_avg_fps())
            selection_seed = request_seed(sample["dataset"], str(sample["id"]), self.arm.seed)
            try:
                selection = self.focus_selector.choose(sample["video_path"], question_stem(sample),
                    max_frames=legal_budget, seed=selection_seed, mediareader=reader)
            except Exception as error:
                scorer = getattr(self.focus_selector, "scorer", None)
                if getattr(scorer, "closed", False):
                    raise MethodUnavailable("FOCUS scoring worker failed: " + str(error)) from error
                raise
        finally:
            if hasattr(reader, "close"):
                reader.close()
        indices = list(selection.indices)
        if len(set(indices)) != len(indices) or indices != sorted(indices) or not 1 <= len(indices) <= 32:
            raise ValueError("FOCUS must return sorted unique source indices within 32cap")
        pixels = torch.from_numpy(np.array(selection.pixels, copy=True)).permute(0, 3, 1, 2)
        if len(indices) != int(pixels.shape[0]) or len(selection.frame_times_sec) != len(indices):
            raise ValueError("FOCUS selected pixels/indices/timestamps differ")
        media = self.pipe._probe_media(sample["video_path"])
        waveform, sample_rate = (None, 16000)
        if media["audio_first_sec"] is not None:
            waveform, sample_rate = extract_audio_from_video(sample["video_path"], sr=16000)
            if waveform is None or len(waveform) == 0:
                raise ValueError("Source audio stream exists but FOCUS waveform extraction failed")
        metadata = dict(selection.metadata)
        metadata["focus"] = copy.deepcopy(selection.metadata)
        metadata["focus_allocator_cache_release"] = {"before": allocator_before, "after": allocator_after,
            "scope": "included_in_question_selection_wall_time", "selection_values_changed": False}
        metadata["audio_sample_rate"] = sample_rate
        metadata["preparation_policy"] = {"mode": "focus", "max_frames": 32, "seed": selection_seed,
            "question_stem_sha256": hashlib.sha256(question_stem(sample).encode()).hexdigest(),
            "selector_source": metadata.get("selector_source")}
        # The adapter contract returns source absolute PTS seconds; canonical
        # pipeline timelines use the common media origin shared with audio.
        times = tuple(float(t) - float(media["common_origin_sec"]) for t in selection.frame_times_sec)
        selected = SelectedFrames(conversation=[{"role": "user", "content": [
            {"type": "video", "video": sample["video_path"]}, {"type": "text", "text": ""}]}],
            videos=[self.pipe._resize_video_tensor(pixels)], audio=[waveform] if waveform is not None else None,
            use_audio_in_video=waveform is not None,
            num_frames_input=len(indices), video_path=sample["video_path"], max_frames=32,
            keep_ratio=1., selection_strategy="focus", frame_indices=indices, frame_times_sec=times,
            metadata=metadata, preprocess_ms=(time.perf_counter() - started) * 1000)
        return self.pipe._finalize_prepared(selected)

    def warmup(self, sample):
        import torch
        started = time.perf_counter()
        prepared = self.prepare(sample) if self.arm.selector == "focus" else None
        row = self.infer(sample, prepared)
        if row.get("error"):
            if error_scope(row["error"]) == "global":
                raise GlobalFatal(row["error"])
            raise MethodUnavailable("Fixed nonformal warmup failed: " + row["error"])
        if self.pipe._encoder_cache is not None:
            self.pipe._encoder_cache.clear_cache()
        self.cache_before = self.pipe._encoder_cache.stats() if self.pipe._encoder_cache is not None else {}
        self.prefetch_before = self.pipe.prefetch_stats()
        self.trace_events.clear()
        self.inferences.clear()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return {"sample_dataset": sample["dataset"], "sample_id": sample["id"],
                "warmup_ms": (time.perf_counter()-started)*1000, "status": "ok"}

    def prefetch(self, sample):
        selector, kwargs = self.selector(sample)
        return self.pipe.prefetch_video(sample["video_path"], select_fn_name={
            "uniform": "baseline", "gated": "gated", "forced_iframe": "naive",
            "uniform_matched_k": "uniform_matched_k"}[self.arm.selector], **{k: v for k, v in kwargs.items() if k != "video_path"})

    def infer(self, sample, prepared=None):
        import torch
        from fasteromni.backends import resolve_backend
        arm, pipe = self.arm, self.pipe
        self.current = {}
        generated = {}
        backend = resolve_backend(pipe._model)
        policy = dict(token_module=arm.token_module, max_new_tokens=arm.max_new_tokens,
            vtw_layers=arm.vtw_layers, visual_keep_ratio=arm.visual_keep_ratio, audio_keep_ratio=arm.audio_keep_ratio)
        torch.manual_seed(arm.seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with backend.capture_generation(pipe._model, generated, digest):
            if prepared is not None:
                result = pipe.consume_prepared(prepared, sample["question"], **policy)
            elif arm.selector == "uniform":
                result = pipe.run_baseline(sample["video_path"], sample["question"], max_frames=32, **policy)
            elif arm.selector == "gated":
                result = pipe.run_iframe_gated(sample["video_path"], sample["question"], n_min=arm.n_min, n_floor=arm.n_floor,
                    strategy="iframe_uniform", keep_ratio=arm.frame_keep_ratio, max_frames=32, seed=arm.seed, **policy)
            elif arm.selector == "uniform_matched_k":
                selector, select_kwargs = self.selector(sample)
                result = pipe._execute_prepared(sample["video_path"], sample["question"], selector, select_kwargs,
                                                result_mode=arm.selector, **policy)
            elif arm.selector == "forced_iframe":
                result = pipe.run_naive(sample["video_path"], sample["question"], strategy="iframe_uniform", n_floor=arm.n_floor,
                    keep_ratio=arm.frame_keep_ratio, max_frames=32, seed=arm.seed, **policy)
            else:
                raise ValueError("FOCUS requires explicit prepared payload")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if result.error is None:
            generated.update(backend.generation_evidence(result.time_metadata))
        row = asdict(result)
        metadata = self.current.get("prepared_metadata", {})
        row.update(decoder_evidence(metadata))
        row.update(generated, input_metadata=self.current, request_wall_ms=(time.perf_counter()-started)*1000,
            frame_identity_hash=digest({k: self.current.get(k) for k in ("cache_identity", "frame_indices", "frame_pts", "frame_times_sec")}),
            position_hash=(row.get("time_metadata") or {}).get("position_hash"),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
        intentional_forced_audio_skip = (arm.name == "forced_iframe_mvbench" and sample["audio_present"] is True
            and result.error is None and result.has_audio is False and metadata.get("audio_intentionally_skipped") is True)
        row["intentional_forced_audio_ablation"] = intentional_forced_audio_skip
        if result.error is None and result.has_audio != sample["audio_present"] and not intentional_forced_audio_skip:
            raise GlobalFatal("Actual selected waveform applicability differs from frozen audio")
        return row

    def release(self, sample, row=None, handle=None):
        if row and row.get("cache_identity"):
            self.pipe.release_media(row["cache_identity"], prefetch_handle=handle)
        elif handle is not None:
            self.pipe.release_prefetch(handle)

    def arm_stats(self):
        gaps = [max(0, b["start_perf"]-a["end_perf"])*1000 for a, b in zip(self.inferences, self.inferences[1:])]
        cache = self.pipe._encoder_cache.stats() if self.pipe._encoder_cache else {}
        prefetch = self.pipe.prefetch_stats()
        numeric_delta = lambda after, before: {k: v-before.get(k, 0) for k, v in after.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        return {"encoder_cache": cache, "encoder_cache_delta": numeric_delta(cache, getattr(self, "cache_before", {})),
            "prefetch": prefetch, "prefetch_delta": numeric_delta(prefetch, getattr(self, "prefetch_before", {})), "host_non_inference_gap_ms": sum(gaps),
            "consumer_wait_ms": sum(float(e.get("wait_ms", 0)) for e in self.trace_events if e.get("event") in {"hit", "timeout", "error"}),
            "gpu_idle_exact_available": False, "bubble_definition": "host gap/wait proxies",
            "timeline": self.trace_events, "inferences": self.inferences,
            "focus_startup_separate": self.focus_arm_startup}

    def close_arm(self):
        try:
            if self.pipe is not None:
                self.pipe.close()
                self.pipe = None
        finally:
            if self.focus_owner is not None:
                self.focus_owner.close()
                self.focus_owner = None
                if not getattr(self, "_injected_focus", False):
                    self.focus_selector = None
                    self.focus_reader_factory = None

    def close(self):
        try:
            self.close_arm()
            self.base.close()
        finally:
            if self.focus_owner is not None:
                self.focus_owner.close()


class Evaluator:
    def __init__(self, result, runtime, *, scope, guard=None, warmup_sample=None, stage="formal"):
        self.root = Path(result)
        self.root.mkdir(parents=True, exist_ok=True)
        self.runtime, self.scope, self.guard = runtime, scope, guard
        self.warmup_sample = warmup_sample
        self.stage = stage
        self.identity_pairs = []
        self.rows, self.summaries = [], []
        self.disk_min = shutil.disk_usage(self.root).free

    def event(self, arm, state):
        with (self.root / "progress.log").open("a") as stream:
            stream.write(datetime.now(timezone.utc).isoformat() + f" {state} {arm}\n")
            stream.flush()

    def append(self, row):
        row.setdefault("stage", "engineeringAD" if row["arm"].startswith("cache_") else "gate_diagnostic" if row["arm"] == "forced_iframe_mvbench" else self.stage)
        row.setdefault("module", row["arm_config"]["token_module"])
        row.setdefault("system_mode", "on" if all(row["arm_config"].get(k) for k in ("input_reuse", "async_prefetch", "encoder_reuse"))
            else "off" if not any(row["arm_config"].get(k) for k in ("input_reuse", "async_prefetch", "encoder_reuse")) else "custom")
        self.rows.append(row)
        with (self.root / "per_sample.jsonl").open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        fields = ("arm", "stage", "module", "system_mode", "repetition", "dataset", "id", "video_path", "status", "correct", "error", "failure_scope",
            "generate_ms", "total_ms", "request_wall_ms", "query_wall_ms_including_selection", "query_wall_ms_with_first_prepare", "consumer_total_ms", "prepare_once_ms", "num_frames_input", "visual_tokens", "kept_vis_tokens",
            "audio_tokens", "gate_route", "gate_expected_retained", "actual_reader_backend", "decoder_returned_frames_observed",
            "actual_decoded_frames", "decoder_internal_work_frames", "decoder_work_count_scope", "seek_emitted_frames",
            "sequential_emitted_frames", "timestamp_scan_entries", "auxiliary_scoring_ms", "auxiliary_scoring_calls", "candidate_frame_reads",
            "focus_scorer_model_call_ms", "focus_model_input_preprocess_ms", "focus_model_input_transfer_ms",
            "focus_score_postprocess_ms", "focus_ipc_roundtrip_ms", "focus_reader_decode_ms")
        target = self.root / "per_sample.csv"
        exists = target.exists()
        with target.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def report(self):
        atomic(self.root / "run_status.json", {"evidence_scope": self.scope, "arms": self.summaries,
            "rows": len(self.rows), "minimum_free_bytes": self.disk_min,
            "identity_pairs": self.identity_pairs})
        text = ["# Baseline comparison execution", "", "Evidence scope: " + self.scope, "",
            "|Arm|Rep|Planned|Attempted|OK|Errors|Correct|Accuracy %|Arm wall ms|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for summary in self.summaries:
            text.append("|" + "|".join(str(summary.get(k)) for k in
                ("arm", "repetition", "planned", "attempted", "ok", "errors", "correct", "accuracy_pct", "arm_wall_ms")) + "|")
        text.extend(["", "Group/arm timers include first input preparation, waits, inference and final release/drain.",
            "Model/scorer startup is recorded separately. Source frame counts and candidate reads carry separate names from observed decoder work.",
            "Host gap/wait measurements are bubble proxies; exact GPU idle is unmeasured."])
        (self.root / "FINAL_REPORT.md").write_text("\n".join(text) + "\n")

    def run_arm(self, arm, rows, repetition=0):
        self.event(arm.name, "START")
        selected = list(rows)
        groups = [[r for r in selected if r["video_path"] == path] for path in sorted({r["video_path"] for r in selected})]
        arm_rows, prepare_records = [], []
        started = None
        opened = False
        method_error = None
        warmup = None
        try:
            self.runtime.open_arm(arm)
            opened = True
            if self.warmup_sample is not None:
                warmup = self.runtime.warmup(self.warmup_sample)
            started = time.perf_counter()
            handle = self.runtime.prefetch(groups[0][0]) if arm.async_prefetch and groups else None
            for index, group in enumerate(groups):
                if self.guard is not None:
                    self.guard()
                next_handle = self.runtime.prefetch(groups[index+1][0]) if arm.async_prefetch and index+1 < len(groups) else None
                prepared, prepare_ms, preparation_error, last_row = None, 0., None, None
                if arm.input_reuse and not arm.async_prefetch:
                    before = time.perf_counter()
                    try:
                        prepared = self.runtime.prepare(group[0])
                    except Exception as error:
                        preparation_error = error
                    prepare_ms = (time.perf_counter()-before)*1000
                    prepare_records.append({"video_path": group[0]["video_path"], "prepare_ms": prepare_ms})
                for position, sample in enumerate(group):
                    request_start = time.perf_counter()
                    request_prepared = None
                    try:
                        if preparation_error is not None:
                            raise preparation_error
                        request_prepared = self.runtime.prepare(sample) if arm.selector == "focus" else prepared
                        row = self.runtime.infer(sample, request_prepared)
                        row["status"] = "error" if row.get("error") else "ok"
                    except (GlobalFatal, KeyboardInterrupt):
                        raise
                    except MethodUnavailable as error:
                        method_error = error
                        raise
                    except Exception as error:
                        row = {"status": "error", "error": f"{type(error).__name__}: {error}",
                            "traceback": traceback.format_exc(), "request_wall_ms": (time.perf_counter()-request_start)*1000}
                    if row.get("error") and error_scope(row["error"]) == "global":
                        raise GlobalFatal(row["error"])
                    prediction, correct = choice(row.get("output_text", ""), sample["gt_answer"], sample["num_options"])
                    row.update(arm=arm.name, repetition=repetition, dataset=sample["dataset"], id=sample["id"],
                        video_path=sample["video_path"], gt_answer=sample["gt_answer"], prediction=prediction,
                        correct=correct and row["status"] == "ok", evidence_scope=self.scope,
                        arm_config=arm.asdict(), audio_applicable_frozen=sample["audio_present"],
                        failure_scope="sample" if row["status"] != "ok" else None,
                        prepare_once_ms=prepare_ms if position == 0 else 0.)
                    row["frozen_input_contract"] = {k: sample.get(k) for k in
                        ("question", "gt_answer", "video_path", "file_size", "file_mtime_ns", "num_options", "audio_present")}
                    # Preserve request cost around selector+infer, including FOCUS.
                    row["query_wall_ms_including_selection"] = (time.perf_counter()-request_start)*1000
                    row["query_wall_ms_with_first_prepare"] = row["query_wall_ms_including_selection"] + row["prepare_once_ms"]
                    row["consumer_total_ms"] = row.get("total_ms") if request_prepared is not None else None
                    row["total_ms_scope"] = "consumer_only_prepared_input" if request_prepared is not None else "prepare_plus_inference"
                    self.append(row)
                    arm_rows.append(row)
                    last_row = row
                    if len(arm_rows) % 10 == 0:
                        self.report()
                self.runtime.release(group[0], last_row, handle)
                handle = next_handle
            stats = self.runtime.arm_stats()
        except MethodUnavailable as error:
            # Explicit method failure preserves each scheduled ID; unaffected arms continue.
            method_error = error
            done = {(r["dataset"], r["id"]) for r in arm_rows}
            for sample in selected:
                if (sample["dataset"], sample["id"]) in done:
                    continue
                row = dict(arm=arm.name, repetition=repetition, dataset=sample["dataset"], id=sample["id"],
                    video_path=sample["video_path"], gt_answer=sample["gt_answer"], prediction=None, correct=False,
                    status="error", error=str(error), failure_scope="method", evidence_scope=self.scope, arm_config=arm.asdict())
                self.append(row)
                arm_rows.append(row)
            stats = {"method_unavailable": str(error)}
        except BaseException as error:
            self.summaries.append(dict(arm=arm.name, repetition=repetition, planned=len(selected),
                attempted=len(arm_rows), ok=sum(r["status"] == "ok" for r in arm_rows),
                errors=sum(r["status"] != "ok" for r in arm_rows), correct=sum(bool(r["correct"]) for r in arm_rows),
                accuracy_pct=None, status="globally_aborted", error=str(error),
                remaining_planned=len(selected)-len(arm_rows), evidence_scope=self.scope))
            self.report()
            self.event(arm.name, "FAILED")
            raise
        finally:
            if opened:
                try:
                    self.runtime.close_arm()
                except BaseException as error:
                    atomic(self.root/"CLEANUP_FAILED.json", {"arm": arm.name, "error": str(error),
                        "evidence_scope": self.scope, "traceback": traceback.format_exc()})
                    self.report()
                    self.event(arm.name, "CLEANUP_FAILED")
                    raise GlobalFatal("Owned arm cleanup failed: " + str(error)) from error
        elapsed = (time.perf_counter()-started)*1000 if started is not None else 0.
        health = self.runtime.health_check(self.warmup_sample) if method_error is not None and self.warmup_sample is not None else None
        self.disk_min = min(self.disk_min, shutil.disk_usage(self.root).free)
        correct = sum(bool(r["correct"]) for r in arm_rows)
        summary = dict(arm=arm.name, repetition=repetition, planned=len(selected), attempted=len(arm_rows),
            ok=sum(r["status"] == "ok" for r in arm_rows), errors=sum(r["status"] != "ok" for r in arm_rows),
            correct=correct, accuracy_pct=100*correct/len(selected) if selected else None,
            arm_wall_ms=elapsed, unique_videos=len(groups), prepare_once_records=prepare_records,
            arm_wall_definition="first preparation through final group release and owned arm cleanup; recovery health excluded",
            input_reuse=arm.input_reuse, async_prefetch=arm.async_prefetch, encoder_reuse=arm.encoder_reuse,
            method_error=str(method_error) if method_error else None, warmup=warmup, post_method_health=health, **stats)
        self.summaries.append(summary)
        self.report()
        self.event(arm.name, "END")
        if len(arm_rows) != len(selected):
            raise GlobalFatal("Declared denominator mismatch")
        return summary

    def verify_identity_pairs(self, *, report=True):
        signatures = ("frame_identity_hash", "position_hash", "input_ids_hash", "generated_ids")
        for reference, trial in (("fasteromni_off", "fasteromni_full"),
                ("fasteromni_off_nf24", "fasteromni_full_nf24"),
                ("cache_A", "cache_B"), ("cache_A", "cache_C"), ("cache_A", "cache_D")):
            repetitions = sorted({r["repetition"] for r in self.rows})
            for repetition in repetitions:
                a = {(r["dataset"], str(r["id"])): r for r in self.rows if r["arm"] == reference and r["repetition"] == repetition}
                b = {(r["dataset"], str(r["id"])): r for r in self.rows if r["arm"] == trial and r["repetition"] == repetition}
                if not a or not b:
                    continue
                checked, differences = 0, []
                for identifier in sorted(set(a) & set(b)):
                    if a[identifier]["status"] != "ok" or b[identifier]["status"] != "ok":
                        continue
                    checked += 1
                    mini = (a[identifier].get("time_metadata") or {}).get("policy") == "minicpmo_interleaved"
                    if any(a[identifier].get(k) != b[identifier].get(k)
                           or (mini and a[identifier].get(k) is None) for k in signatures):
                        differences.append(identifier)
                    left, right = a[identifier].get("input_metadata", {}), b[identifier].get("input_metadata", {})
                    for field in ("media_pixels_hash", "waveform_hash"):
                        if (left.get(field) is not None or right.get(field) is not None) and left.get(field) != right.get(field):
                            differences.append((identifier, field))
                self.identity_pairs.append(dict(reference=reference, trial=trial, repetition=repetition,
                    planned_pair_count=len(set(a)&set(b)), successful_checked=checked,
                    differing_ids=differences, passed=not differences))
                if differences:
                    if report:
                        self.report()
                    raise GlobalFatal("Shared input identity/output changed under reuse policy: " + repr(differences[:5]))
        if report:
            self.report()

    def compare_historical_gate(self, historical_rows, historical_source_sha256):
        """Paired-ID evidence; historical gated result remains explicitly labeled."""
        reference = {(r["dataset"], str(r["id"])): r for r in historical_rows
            if r.get("stage") == "formal" and r.get("system_mode") == "off"
            and r.get("module") == "vtw" and r.get("dataset") == "MVBench"}
        trial = {(r["dataset"], str(r["id"])): r for r in self.rows if r["arm"] == "forced_iframe_mvbench" and r["repetition"] == 0}
        if not trial:
            return None
        if len(reference) != 238 or set(reference) != set(trial):
            raise GlobalFatal("Historical gated MVBench pairing requires the exact same 238 IDs")
        for identifier in reference:
            left, right = reference[identifier].get("frozen_input_contract"), trial[identifier].get("frozen_input_contract")
            if left is not None and left != right:
                raise GlobalFatal("Historical gate original file/prompt/GT contract differs: " + repr(identifier))
        lost = sum(bool(reference[k]["correct"]) and not bool(trial[k]["correct"]) for k in reference)
        gained = sum(not bool(reference[k]["correct"]) and bool(trial[k]["correct"]) for k in reference)
        n = lost + gained
        result = {"paired_questions": 238, "historical_source_sha256": historical_source_sha256,
            "reference_scope": "preserved 20261012 gated VTW off predictions; different boot",
            "comparison_scope": self.scope, "historical_gate_correct": sum(bool(r["correct"]) for r in reference.values()),
            "forced_iframe_correct": sum(bool(r["correct"]) for r in trial.values()),
            "gate_correct_forced_wrong": lost, "gate_wrong_forced_correct": gained,
            "mcnemar_exact_two_sided_p": min(1., 2*sum(math.comb(n, i) for i in range(min(lost, gained)+1))/2**n) if n else 1.,
            "input_policy": "same original file IDs, prompts, N_min4 gate/reference vs forced-I-frame; selected frame sets may differ"}
        atomic(self.root/"historical_gate_pairing.json", result)
        return result

    def run(self, arms, formal, engineering, smoke, *, repeats=1):
        for repetition in range(repeats):
            # Balanced forward/reverse order without response-dependent selection.
            for arm in (tuple(arms) if repetition % 2 == 0 else tuple(reversed(arms))):
                rows = cohort_rows(formal, arm.cohort, engineering, smoke)
                self.run_arm(arm, rows, repetition)
        self.verify_identity_pairs()
        return self.summaries


def verify_frozen(data, *, actual_media):
    ready = json.loads((data / "FROZEN_READY.json").read_text())
    for name, expected in ready["manifest_sha256"].items():
        if hashlib.sha256((data/name).read_bytes()).hexdigest() != expected:
            raise GlobalFatal("Frozen manifest SHA changed: " + name)
    formal, engineering, smoke = [jsonl(data/name) for name in ("formal_holdout.jsonl", "engineering_96.jsonl", "smoke_18.jsonl")]
    if (len(formal), len(engineering), len(smoke)) != (500, 96, 18):
        raise GlobalFatal("Frozen denominator changed")
    if Counter(r["dataset"] for r in formal) != {"Video-MME": 24, "NExT-QA": 238, "MVBench": 238}:
        raise GlobalFatal("Frozen dataset quotas changed")
    if sum(r["audio_present"] for r in formal) != 368:
        raise GlobalFatal("Frozen audio cohort changed")
    if actual_media:
        from freeze_manifests import validate
        for rows in (formal, engineering, smoke, jsonl(data/"format_boundaries.jsonl")):
            validate(rows)
        for source, expected in ready["source_sha256"].items():
            if hashlib.sha256(Path(source).read_bytes()).hexdigest() != expected:
                raise GlobalFatal("Frozen source changed: " + source)
    return formal, engineering, smoke


def independent_review(data, result):
    source = Path(__file__).parent/"formal_review.py"
    expected = "2f03b44c926597ffb1d22416e6c79071adae68c66a1efbc9a2c7a744963a752d"
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise GlobalFatal("Independent CPU-v3 review source changed")
    frozen = json.loads((data/"FROZEN_READY.json").read_text())
    known_dirs = sorted({str(Path(name).parent) for name in frozen["known_source_sha256"]})
    command = [sys.executable, str(source), "--formal-root", str(data), "--receipt", str(result/"FORMAL_REVIEW_PASS.json")]
    for folder in known_dirs:
        command.extend(["--known-dir", folder])
    run = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    (result/"formal_review.log").write_text(run.stdout+"\n"+run.stderr)
    if run.returncode:
        raise GlobalFatal("Prediction-free independent review failed")


def pilot_rows(engineering):
    """Predeclared 30-question duration/format-containing engineering subset."""
    selected = []
    for dataset in ("Video-MME", "NExT-QA", "MVBench"):
        selected.extend(sorted((r for r in engineering if r["dataset"] == dataset), key=lambda r: str(r["id"]))[:10])
    if len(selected) != 30:
        raise ValueError("Engineering cohort cannot supply fixed 10-per-dataset pilot")
    return selected


