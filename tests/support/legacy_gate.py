"""Historical zero-floor gate for regression parity tests."""
import copy
import os
import time
from fasteromni import pipeline

def _prepare_gated(self, video_path, question="", n_min=4, strategy="iframe_uniform",
                   keep_ratio=0.5, max_frames=32, seed=42, gop_filter_mode="fixed",
                   min_gop_frames=10, min_frames=8, question_weight_mode="fixed",
                   question_type="", skip_audio=False):
    """CPU-only route producer. It owns no model, processor or CUDA state."""
    self._ensure_open()
    pipeline.configure_media_runtime(preload_video_dependencies=True)
    started = time.perf_counter()
    if n_min < 1:
        raise ValueError("n_min must be positive")
    path = os.path.realpath(video_path)
    stat = os.stat(path)
    count_key = f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
    counts = self._iframe_gate_cache.get(count_key)
    if counts is None:
        analysis = pipeline.parse_gops(video_path)
        counts = [int(g.num_frames) for g in analysis.gops]
        self._iframe_gate_cache[count_key] = counts
    retained, valid, effective = pipeline.compute_retained_frames(
        counts, keep_ratio, max_frames, gop_filter_mode, min_gop_frames, min_frames)
    gate_ms = (time.perf_counter()-started)*1000
    if retained >= n_min:
        selected = self._select_naive(video_path, question, strategy=strategy, keep_ratio=keep_ratio,
            max_frames=max_frames, seed=seed, skip_audio=skip_audio, gop_filter_mode=gop_filter_mode,
            min_gop_frames=min_gop_frames, min_frames=min_frames, question_weight_mode=question_weight_mode,
            question_type=question_type)
        route = "frame_token"
    else:
        selected = self._select_baseline(video_path, question, max_frames=max_frames, skip_audio=skip_audio)
        route = "token_only"
    selected.gate_route = route
    selected.metadata = copy.deepcopy(selected.metadata)
    selected.metadata.update(gate_enabled=True, gate_n_min=int(n_min), gate_iframes=len(counts),
                             gate_expected_retained=int(retained), gate_route=route, gate_ms=gate_ms,
                             gate_valid_gops=int(valid), gate_effective_min_gop=int(effective))
    selected.preprocess_ms += gate_ms
    policy = dict(selected.metadata.get("preparation_policy", {}), gate_n_min=n_min,
                  gate_route=route, gop_filter_mode=gop_filter_mode, min_gop_frames=min_gop_frames,
                  min_frames=min_frames, requested_keep_ratio=keep_ratio)
    # Route and preparation policy are canonical cache inputs. Existing
    # payload media remain CPU-owned and read-only across questions.
    selected.timeline = None
    selected.cache_identity = ""
    return self._finalize_prepared(selected, policy)
