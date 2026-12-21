"""Hook-based encoder cache for FasterOmni repeated-query inference.

这个模块只做一件事：hook `model.thinker.get_video_features()` 和
`model.thinker.get_audio_features()`，缓存同一视频第一次查询的 encoder 输出，
后续重复查询直接返回缓存结果。

刻意不做的事：
- 不自己调用 processor
- 不自己调用 model.generate
- 不自己传 video_path 给 processor

原因很简单：FasterOmni 的核心价值在 GOP 解析 + I 帧选择。测试和集成都应该
继续走 `SparseInferencePipeline` 现有链路，让 `_run_inference()` 里那条
`videos=selected.videos` 的路径保持不变。
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass, replace
import functools
import gc
import hashlib
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import torch

from .backends import resolve_backend


def _safe_detach(result: Any, *, drop_last_hidden_state: bool = False) -> Any:
    """Keep pure feature copies with their native container/return type."""
    if torch.is_tensor(result):
        return result.detach().clone()
    if isinstance(result, tuple):
        values = [_safe_detach(value) for value in result]
        return type(result)(*values) if hasattr(result, "_fields") else tuple(values)
    if isinstance(result, list):
        return [_safe_detach(value) for value in result]
    if is_dataclass(result):
        values = {
            field.name: _safe_detach(getattr(result, field.name))
            for field in fields(result)
            if field.init and not (drop_last_hidden_state and field.name == "last_hidden_state")
        }
        if drop_last_hidden_state:
            values["last_hidden_state"] = None
        return replace(result, **values)
    if isinstance(result, Mapping):
        return type(result)({
            key: None if drop_last_hidden_state and key == "last_hidden_state" else _safe_detach(value)
            for key, value in result.items()
        })
    return result


def _slim_video_output(result: Any) -> Any:
    """Cache pooled visual tokens without their unmerged encoder states."""
    return _safe_detach(result, drop_last_hidden_state=(
        getattr(result, "pooler_output", None) is not None
        and getattr(result, "last_hidden_state", None) is not None
    ))


def _audio_signature(value: Any) -> Any:
    """Freeze small signature metadata so caller mutation cannot change a key."""
    if torch.is_tensor(value):
        dense = value.detach().cpu().contiguous()
        digest = hashlib.sha256(dense.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        return ("tensor", tuple(dense.shape), str(dense.dtype), digest)
    if isinstance(value, Mapping):
        return ("mapping", tuple((str(key), _audio_signature(item)) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))))
    if isinstance(value, (list, tuple)):
        return ("sequence", tuple(_audio_signature(item) for item in value))
    if value is None or isinstance(value, (str, bytes, bool, int, float)):
        return value
    raise TypeError(f"Unsupported audio signature metadata: {type(value).__name__}")


def _sync_cuda_features(value: Any) -> None:
    if torch.is_tensor(value):
        if value.is_cuda:
            torch.cuda.synchronize(value.device)
    elif isinstance(value, Mapping):
        for item in value.values():
            _sync_cuda_features(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _sync_cuda_features(item)


def _tensor_bytes(value: Any) -> int:
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, Mapping):
        return sum(_tensor_bytes(item) for item in value.values())
    if is_dataclass(value):
        return sum(_tensor_bytes(getattr(value, field.name)) for field in fields(value))
    if isinstance(value, (tuple, list)):
        return sum(_tensor_bytes(item) for item in value)
    return 0


def _tensor_shape(value: Any) -> Optional[Tuple[int, ...]]:
    if torch.is_tensor(value):
        return tuple(int(dim) for dim in value.shape)
    return None


def _nested_tensor_specs(values):
    if torch.is_tensor(values):
        return _tensor_shape(values), values.dtype
    return tuple(_nested_tensor_specs(value) for value in values)


def _clone_meta(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    return value


def _same_meta(lhs: Any, rhs: Any) -> bool:
    if lhs is None and rhs is None:
        return True
    if lhs is None or rhs is None:
        return False
    if torch.is_tensor(lhs) and torch.is_tensor(rhs):
        return lhs.shape == rhs.shape and torch.equal(lhs.detach().cpu(), rhs.detach().cpu())
    return lhs == rhs


def _coerce_frame_indices(frame_indices: Any) -> Optional[Tuple[int, ...]]:
    if frame_indices is None:
        return None
    if torch.is_tensor(frame_indices):
        return tuple(int(item) for item in frame_indices.detach().cpu().reshape(-1).tolist())
    try:
        return tuple(int(item) for item in frame_indices)
    except TypeError:
        return (int(frame_indices),)


def _coerce_number(value: Any, cast_type: type) -> Optional[Any]:
    if value is None:
        return None
    try:
        return cast_type(value)
    except (TypeError, ValueError):
        return None


def _first_attr(source: Any, *names: str) -> Any:
    if source is None:
        return None
    for name in names:
        if isinstance(source, Mapping):
            value = source.get(name)
        elif hasattr(source, name):
            value = getattr(source, name)
        else:
            continue
        if value is not None:
            return value
    return None


def _first_identity_value(source: Any, *names: str) -> Any:
    """Read an identity field from an object/dict, then its metadata dict."""
    value = _first_attr(source, *names)
    if value is not None:
        return value
    return _first_attr(_first_attr(source, "metadata"), *names)


@dataclass
class CachedFeatures:
    """缓存的 encoder 输出，以及命中校验用的轻量 metadata。"""

    video_embeds: Any = None
    audio_features: Any = None
    video_grid_thw: Optional[torch.Tensor] = None
    audio_feature_lengths: Optional[torch.Tensor] = None
    video_input_shape: Optional[Tuple[int, ...]] = None
    audio_input_shape: Optional[Tuple[int, ...]] = None
    created_at: float = 0.0
    last_access_at: float = 0.0
    video_hits: int = 0
    audio_hits: int = 0
    # Real audio-tower Q/K importance shares the pure-feature entry lifecycle.
    audio_aux_scores: Optional[torch.Tensor] = None
    audio_aux_signature: Any = None
    minicpm_video_signature: Any = None
    minicpm_audio_signature: Any = None

    def matches_video_request(self, pixel_values_videos: Any, video_grid_thw: Any) -> bool:
        return (
            self.video_embeds is not None
            and self.video_input_shape == _tensor_shape(pixel_values_videos)
            and _same_meta(self.video_grid_thw, video_grid_thw)
        )

    def matches_audio_request(self, input_features: Any, audio_feature_lengths: Any) -> bool:
        return (
            self.audio_features is not None
            and self.audio_input_shape == _tensor_shape(input_features)
            and _same_meta(self.audio_feature_lengths, audio_feature_lengths)
        )



# --- Model Registry ---
ENCODER_REGISTRY = {
    "MiniCPMO": {"video": "get_vision_embedding", "audio": "get_audio_embedding"},
    "Qwen2_5OmniForConditionalGeneration": {
        "video": "thinker.get_video_features",
        "audio": "thinker.get_audio_features",
    },
    "Qwen2_5OmniModel": {
        "video": "thinker.get_video_features",
        "audio": "thinker.get_audio_features",
    },
    "InternVLChatModel": {
        "video": "vision_model.forward",
        "audio": None,
    },
    "LlavaNextVideoForConditionalGeneration": {
        "video": "model.vision_tower.forward",
        "audio": None,
    },
}


def _legacy_encoder_paths(model):
    cls_name = type(model).__name__
    if cls_name in ENCODER_REGISTRY:
        return ENCODER_REGISTRY[cls_name]
    for reg_name, paths in ENCODER_REGISTRY.items():
        if reg_name.lower() in cls_name.lower():
            return paths
    return None


def auto_detect_encoder_paths(model):
    """Auto-detect encoder method paths from the backend or legacy class name."""
    backend = resolve_backend(model)
    if backend.name == "qwen-omni" and not backend.matches(model):
        return _legacy_encoder_paths(model)
    config = backend.encoder_cache_config(model)
    return {"video": config["video"], "audio": config["audio"]} if config else None


class EncoderCacheHook:
    """只负责 hook encoder，不负责构造输入。"""

    def __init__(
        self,
        model: Any,
        processor: Any | None = None,
        video_encoder_path: Optional[str] = None,
        audio_encoder_path: Optional[str] = None,
        max_media_entries: Optional[int] = 2,
    ) -> None:
        self.model = model
        self.processor = processor
        backend = resolve_backend(model)
        backend_config = backend.encoder_cache_config(model)
        self._encoder_mode = backend_config["mode"] if backend_config else "generic"

        # Auto-detect or use specified encoder paths
        if video_encoder_path is None or audio_encoder_path is None:
            detected = backend_config
            if backend.name == "qwen-omni" and not backend.matches(model):
                detected = _legacy_encoder_paths(model) or detected
            if detected is not None:
                video_encoder_path = video_encoder_path or detected["video"]
                audio_encoder_path = audio_encoder_path or detected["audio"]
            else:
                video_encoder_path = video_encoder_path or "thinker.get_video_features"
                audio_encoder_path = audio_encoder_path or "thinker.get_audio_features"
        self._video_encoder_path = video_encoder_path
        self._audio_encoder_path = audio_encoder_path

        if max_media_entries is not None and (isinstance(max_media_entries, bool) or int(max_media_entries) != max_media_entries or int(max_media_entries) < 0):
            raise ValueError("max_media_entries must be None or a nonnegative integer")
        # 0 disables feature/aux storage; None is an explicit unbounded opt-in.
        self.max_media_entries = None if max_media_entries is None else int(max_media_entries)
        self.cache: Dict[str, CachedFeatures] = OrderedDict()
        self.evictions = 0
        self._cache_key_context: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
            f"encoder_cache_key_{id(self)}",
            default=None,
        )
        self._original_get_video: Optional[Any] = None
        self._original_get_audio: Optional[Any] = None
        self._hook_enabled = False
        self._lock = threading.RLock()

        self.video_cache_hits = 0
        self.video_cache_misses = 0
        self.audio_cache_hits = 0
        self.audio_cache_misses = 0
        self.audio_aux_hits = 0
        self.audio_aux_misses = 0
        self.audio_aux_stores = 0
        self.audio_aux_recomputes = 0
        self.audio_aux_recompute_ms = 0.0
        self._audio_aux_request: contextvars.ContextVar[Any] = contextvars.ContextVar(
            f"encoder_audio_aux_request_{id(self)}", default=None,
        )

    @property
    def hook_enabled(self) -> bool:
        return self._hook_enabled


    @staticmethod
    def _resolve_path(model: Any, dotted_path: str) -> Tuple[Any, str]:
        """Resolve 'thinker.get_video_features' to (model.thinker, 'get_video_features')."""
        parts = dotted_path.split(".")
        obj = model
        for part in parts[:-1]:
            obj = getattr(obj, part)
        return obj, parts[-1]

    def enable(self) -> None:
        """安装 hook。"""
        with self._lock:
            if self._hook_enabled:
                return

            video_obj, video_attr = self._resolve_path(self.model, self._video_encoder_path)
            self._original_get_video = getattr(video_obj, video_attr)
            self._video_hook_target = (video_obj, video_attr)

            if self._audio_encoder_path is not None:
                audio_obj, audio_attr = self._resolve_path(self.model, self._audio_encoder_path)
                self._original_get_audio = getattr(audio_obj, audio_attr)
                self._audio_hook_target = (audio_obj, audio_attr)

            def cached_get_video(*args: Any, **kwargs: Any) -> Any:
                return self._dispatch_video(*args, **kwargs)

            def cached_get_audio(*args: Any, **kwargs: Any) -> Any:
                return self._dispatch_audio(*args, **kwargs)

            setattr(video_obj, video_attr, cached_get_video)
            if self._audio_encoder_path is not None:
                setattr(audio_obj, audio_attr, cached_get_audio)
            self._hook_enabled = True

    def disable(self, clear_cache: bool = False) -> None:
        """恢复原始 encoder 方法。"""
        with self._lock:
            if not self._hook_enabled:
                if clear_cache:
                    self.cache.clear()
                return

            if self._original_get_video is not None and hasattr(self, "_video_hook_target"):
                obj, attr = self._video_hook_target
                setattr(obj, attr, self._original_get_video)
            if self._original_get_audio is not None and hasattr(self, "_audio_hook_target"):
                obj, attr = self._audio_hook_target
                setattr(obj, attr, self._original_get_audio)

            self._hook_enabled = False
            if clear_cache:
                self.cache.clear()

    def _entry_for_store(self, cache_key: str) -> Optional[CachedFeatures]:
        """Lock-held LRU insertion evicts complete media entries atomically."""
        if self.max_media_entries == 0:
            return None
        cached = self.cache.get(cache_key)
        if cached is None:
            if self.max_media_entries is not None:
                while len(self.cache) >= self.max_media_entries:
                    self.cache.popitem(last=False)
                    self.evictions += 1
            cached = CachedFeatures(created_at=time.perf_counter())
            self.cache[cache_key] = cached
        self.cache.move_to_end(cache_key)
        return cached

    def _dispatch_minicpm(self, modality, feature_name, signature, encoder, args, kwargs):
        cache_key = self._cache_key_context.get()
        signature_name = f"minicpm_{modality}_signature"
        hits_name, misses_name = f"{modality}_cache_hits", f"{modality}_cache_misses"
        entry_hits = f"{modality}_hits"
        with self._lock:
            cached = self.cache.get(cache_key)
            if cached is not None and getattr(cached, signature_name) == signature:
                cached.last_access_at = time.perf_counter()
                setattr(cached, entry_hits, getattr(cached, entry_hits) + 1)
                setattr(self, hits_name, getattr(self, hits_name) + 1)
                self.cache.move_to_end(cache_key)
                return _safe_detach(getattr(cached, feature_name))
            setattr(self, misses_name, getattr(self, misses_name) + 1)
        result = encoder(*args, **kwargs)
        if cache_key is not None:
            with self._lock:
                cached = self._entry_for_store(cache_key)
                if cached is not None:
                    setattr(cached, feature_name, _safe_detach(result))
                    setattr(cached, signature_name, signature)
                    cached.last_access_at = time.perf_counter()
        return result

    def _dispatch_video(self, *args: Any, **kwargs: Any) -> Any:
        data = kwargs.get("data", args[0] if args else None)
        if self._encoder_mode == "minicpm" and isinstance(data, Mapping):
            if "vision_hidden_states" in data:
                return self._original_get_video(*args, **kwargs)
            if "pixel_values" in data:
                signature = (_nested_tensor_specs(data["pixel_values"]), _audio_signature(data.get("tgt_sizes")))
                return self._dispatch_minicpm("video", "video_embeds", signature, self._original_get_video, args, kwargs)
        pixel_values_videos = kwargs.get("pixel_values_videos", args[0] if args else None)
        video_grid_thw = kwargs.get("video_grid_thw", args[1] if len(args) > 1 else None)

        with self._lock:
            cache_key = self._cache_key_context.get()
            cached = self.cache.get(cache_key) if cache_key is not None else None
            if (
                cache_key is not None
                and cached is not None
                and cached.matches_video_request(pixel_values_videos, video_grid_thw)
            ):
                cached.last_access_at = time.perf_counter()
                cached.video_hits += 1
                self.video_cache_hits += 1
                self.cache.move_to_end(cache_key)
                return _safe_detach(cached.video_embeds)

            self.video_cache_misses += 1

        result = self._original_get_video(*args, **kwargs)

        with self._lock:
            cache_key = self._cache_key_context.get()
            if cache_key is None:
                return result

            cached = self._entry_for_store(cache_key)
            if cached is None:
                return result
            cached.video_embeds = _slim_video_output(result)
            cached.video_grid_thw = _clone_meta(video_grid_thw)
            cached.video_input_shape = _tensor_shape(pixel_values_videos)
            cached.last_access_at = time.perf_counter()

        return result

    def _dispatch_audio(self, *args: Any, **kwargs: Any) -> Any:
        data = kwargs.get("data", args[0] if args else None)
        if self._encoder_mode == "minicpm" and isinstance(data, Mapping) and (
                "audio_features" in data or "input_features" not in data):
            features = data.get("audio_features", [])
            if len(features) == 0:
                return self._original_get_audio(*args, **kwargs)
            chunk_length = kwargs.get("chunk_length", args[1] if len(args) > 1 else -1)
            signature = (_tensor_shape(features), _audio_signature(data.get("audio_feature_lens")), chunk_length)
            return self._dispatch_minicpm("audio", "audio_features", signature, self._original_get_audio, args, kwargs)
        input_features = kwargs.get("input_features", args[0] if args else None)
        audio_feature_lengths = kwargs.get(
            "audio_feature_lengths",
            args[2] if len(args) > 2 else None,
        )

        with self._lock:
            cache_key = self._cache_key_context.get()
            cached = self.cache.get(cache_key) if cache_key is not None else None
            feature_hit = (
                cache_key is not None
                and cached is not None
                and cached.matches_audio_request(input_features, audio_feature_lengths)
            )
            required = self._audio_aux_request.get()
            if required is not None and required[0] != cache_key:
                raise ValueError("Audio auxiliary key differs from the active feature-cache key")
            auxiliary_missing = bool(required is not None and (
                cached is None or cached.audio_aux_scores is None
                or not _same_meta(cached.audio_aux_signature, required[1])
            ))
            if feature_hit and not auxiliary_missing:
                cached.last_access_at = time.perf_counter()
                cached.audio_hits += 1
                self.audio_cache_hits += 1
                self.cache.move_to_end(cache_key)
                return _safe_detach(cached.audio_features)

            self.audio_cache_misses += 1
            cold_aux_refresh = bool(feature_hit and auxiliary_missing)
            if cold_aux_refresh:
                self.audio_aux_recomputes += 1

        if cold_aux_refresh:
            _sync_cuda_features(input_features)
        started = time.perf_counter()
        try:
            result = self._original_get_audio(*args, **kwargs)
        except BaseException:
            if cache_key is not None:
                self.clear_audio_aux(cache_key)
            raise

        with self._lock:
            cache_key = self._cache_key_context.get()
            if cache_key is None:
                return result

            cached = self._entry_for_store(cache_key)
            if cached is None:
                return result
            cached.audio_features = _safe_detach(result)
            cached.audio_feature_lengths = _clone_meta(audio_feature_lengths)
            cached.audio_input_shape = _tensor_shape(input_features)
            cached.last_access_at = time.perf_counter()
            if cold_aux_refresh:
                _sync_cuda_features(cached.audio_features)
                self.audio_aux_recompute_ms += (time.perf_counter() - started) * 1000
            if required is not None and (
                cached.audio_aux_scores is None
                or not _same_meta(cached.audio_aux_signature, required[1])
            ):
                cached.audio_features = None
                raise RuntimeError("Audio encoder returned without required real auxiliary importance")

        return result

    def get_audio_aux(self, cache_key: str, signature: Any) -> Optional[torch.Tensor]:
        """Return a detached copy of matching real audio importance, or None."""
        with self._lock:
            cached = self.cache.get(str(cache_key))
            if (cached is None or cached.audio_features is None or cached.audio_aux_scores is None
                    or cached.audio_aux_signature != _audio_signature(signature)):
                self.audio_aux_misses += 1
                return None
            self.audio_aux_hits += 1
            self.cache.move_to_end(str(cache_key))
            return cached.audio_aux_scores.detach().clone()

    def put_audio_aux(self, cache_key: str, signature: Any, scores: torch.Tensor) -> None:
        """Store capture-provided finite importance with no graph/caller alias.

        The model bridge owns the real Q/K source. This API validates its tensor
        shape, finiteness, signature and cache lifecycle rather than its origin.
        """
        if not torch.is_tensor(scores) or scores.ndim != 1 or not torch.is_floating_point(scores):
            raise ValueError("Audio auxiliary importance must be a floating 1-D tensor")
        if scores.numel() == 0 or not bool(torch.isfinite(scores).all()):
            raise ValueError("Audio auxiliary importance must be nonempty and finite")
        copied = scores.detach().clone()
        with self._lock:
            cached = self._entry_for_store(str(cache_key))
            if cached is None:
                return
            cached.audio_aux_signature = _audio_signature(signature)
            cached.audio_aux_scores = copied
            self.audio_aux_stores += 1

    def clear_audio_aux(self, cache_key: Optional[str] = None) -> None:
        """Invalidate importance/signature while retaining pure encoder features."""
        with self._lock:
            selected = self.cache.values() if cache_key is None else [self.cache.get(str(cache_key))]
            for cached in selected:
                if cached is not None:
                    cached.audio_aux_scores = None
                    cached.audio_aux_signature = None

    @contextmanager
    def require_audio_aux(self, cache_key: str, signature: Any) -> Iterable[None]:
        """Refresh missing audio importance through one real audio encoder pass.

        The real attention hook calls put_audio_aux during that forward. Request
        ContextVar isolation matches the existing active_cache_key contract.
        """
        token = self._audio_aux_request.set((str(cache_key), _audio_signature(signature)))
        try:
            yield
        finally:
            self._audio_aux_request.reset(token)

    # Public descriptive names; short aliases preserve the integration bridge
    # contract. Both spellings use this single cache and request ContextVar.
    lookup_audio_auxiliary = get_audio_aux
    store_audio_auxiliary = put_audio_aux
    clear_audio_auxiliary = clear_audio_aux
    require_audio_auxiliary = require_audio_aux

    @contextmanager
    def active_cache_key(self, cache_key: str) -> Iterable[None]:
        """在当前上下文里设置缓存键，避免并发请求互相踩 key。"""
        token = self._cache_key_context.set(cache_key)
        try:
            yield
        finally:
            self._cache_key_context.reset(token)

    def make_cache_key(
        self,
        video_path: str,
        *,
        max_frames: int,
        keep_ratio: float = 0.5,
        selection_strategy: str = "naive_iframe",
        frame_indices: Optional[Sequence[int]] = None,
        frame_pts: Optional[Sequence[int]] = None,
        frame_ids: Optional[Sequence[int]] = None,
        audio_start_ms: Optional[float] = None,
        audio_end_ms: Optional[float] = None,
    ) -> str:
        """生成缓存键，默认兼容旧调用，但允许把真实选择信息一起编码进去。"""
        key_parts = [
            f"video={video_path}",
            f"max_frames={int(max_frames)}",
            f"keep_ratio={float(keep_ratio):.6f}",
            f"strategy={selection_strategy}",
        ]

        frame_kind = None
        normalized_frames = None
        for candidate_kind, candidate_value in (
            ("pts", frame_pts),
            ("indices", frame_indices),
            ("ids", frame_ids),
        ):
            normalized_frames = _coerce_frame_indices(candidate_value)
            if normalized_frames is not None:
                frame_kind = candidate_kind
                break
        if normalized_frames is not None:
            frame_key = ",".join(str(index) for index in normalized_frames)
            frame_fingerprint = hashlib.md5(frame_key.encode("utf-8")).hexdigest()[:8]
            key_parts.append(f"{frame_kind}={frame_fingerprint}")

        if audio_start_ms is not None or audio_end_ms is not None:
            start = "none" if audio_start_ms is None else f"{float(audio_start_ms):.0f}"
            end = "none" if audio_end_ms is None else f"{float(audio_end_ms):.0f}"
            key_parts.append(f"audio={start}-{end}")

        key_str = "|".join(key_parts)
        return hashlib.md5(key_str.encode("utf-8")).hexdigest()

    def resolve_cache_key(
        self,
        fallback_cache_key: Optional[str],
        *,
        selected: Any = None,
        result: Any = None,
    ) -> str:
        """优先从当前选择结果里拼更细的 key，拿不到信息时退回旧 key。"""
        prepared_identity = _first_identity_value(selected, "cache_identity", "media_identity")
        if prepared_identity is not None and str(prepared_identity).strip():
            return str(prepared_identity)
        video_path = _first_identity_value(result, "video_path", "path")
        if video_path is None:
            video_path = _first_identity_value(selected, "video_path", "path")

        max_frames_value = _first_identity_value(
            selected, "max_frames", "requested_max_frames", "nframes"
        )
        if max_frames_value is None:
            max_frames_value = _first_identity_value(
                result, "max_frames", "requested_max_frames", "nframes"
            )
        max_frames = _coerce_number(max_frames_value, int)

        keep_ratio_value = _first_identity_value(
            selected, "keep_ratio", "kr_requested", "frame_keep_ratio"
        )
        if keep_ratio_value is None:
            keep_ratio_value = _first_identity_value(
                result, "keep_ratio", "kr_requested", "frame_keep_ratio"
            )
        keep_ratio = _coerce_number(keep_ratio_value, float)

        selection_strategy = _first_identity_value(
            selected, "selection_strategy", "strategy", "selection_mode"
        )
        if selection_strategy is None:
            selection_strategy = _first_identity_value(result, "selection_strategy")
        if selection_strategy is None:
            selection_strategy = _first_identity_value(result, "mode")
        if selection_strategy is None:
            selection_strategy = "naive_iframe"
        frame_pts = _coerce_frame_indices(
            _first_identity_value(
                selected,
                "frame_pts",
                "returned_pts",
                "selected_frame_pts",
                "selected_pts",
                "i_frame_pts",
            )
        )
        frame_indices = _coerce_frame_indices(
            _first_identity_value(
                selected,
                "frame_indices",
                "selected_frame_indices",
                "selected_indices",
                "kept_frame_indices",
                "i_frame_indices",
            )
        )
        frame_ids = _coerce_frame_indices(
            _first_identity_value(selected, "frame_ids", "selected_frame_ids")
        )
        audio_start_ms = _coerce_number(
            _first_identity_value(
                selected, "audio_start_ms", "selected_audio_start_ms", "audio_begin_ms"
            ),
            float,
        )
        audio_end_ms = _coerce_number(
            _first_identity_value(
                selected, "audio_end_ms", "selected_audio_end_ms", "audio_stop_ms"
            ),
            float,
        )

        if video_path is None or max_frames is None:
            if fallback_cache_key is None:
                raise ValueError("cache key metadata is incomplete and no fallback cache key was provided")
            return fallback_cache_key

        return self.make_cache_key(
            video_path,
            max_frames=max_frames,
            keep_ratio=0.5 if keep_ratio is None else keep_ratio,
            selection_strategy=str(selection_strategy),
            frame_indices=frame_indices,
            frame_pts=frame_pts,
            frame_ids=frame_ids,
            audio_start_ms=audio_start_ms,
            audio_end_ms=audio_end_ms,
        )

    def has_cache(
        self,
        video_path: str,
        *,
        max_frames: int,
        keep_ratio: float = 0.5,
        selection_strategy: str = "naive_iframe",
        frame_indices: Optional[Sequence[int]] = None,
        frame_pts: Optional[Sequence[int]] = None,
        frame_ids: Optional[Sequence[int]] = None,
        audio_start_ms: Optional[float] = None,
        audio_end_ms: Optional[float] = None,
    ) -> bool:
        cache_key = self.make_cache_key(
            video_path,
            max_frames=max_frames,
            keep_ratio=keep_ratio,
            selection_strategy=selection_strategy,
            frame_indices=frame_indices,
            frame_pts=frame_pts,
            frame_ids=frame_ids,
            audio_start_ms=audio_start_ms,
            audio_end_ms=audio_end_ms,
        )
        return cache_key in self.cache

    def clear_cache(self, cache_key: Optional[str] = None) -> None:
        with self._lock:
            keys = [cache_key] if cache_key is not None else list(self.cache.keys())
            for key in keys:
                cached = self.cache.pop(key, None)
                if cached is None:
                    continue
                cached.video_embeds = None
                cached.audio_features = None
                cached.video_grid_thw = None
                cached.audio_feature_lengths = None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self.cache),
                "video_cache_hits": self.video_cache_hits,
                "video_cache_misses": self.video_cache_misses,
                "audio_cache_hits": self.audio_cache_hits,
                "audio_cache_misses": self.audio_cache_misses,
                "audio_aux_hits": self.audio_aux_hits,
                "audio_aux_misses": self.audio_aux_misses,
                "audio_aux_stores": self.audio_aux_stores,
                "audio_aux_recomputes": self.audio_aux_recomputes,
                "audio_aux_recompute_ms": self.audio_aux_recompute_ms,
                "max_media_entries": self.max_media_entries,
                "evictions": self.evictions,
                "resident_media": len(self.cache),
                "resident_bytes": sum(_tensor_bytes(entry.video_embeds) + _tensor_bytes(entry.audio_features) + _tensor_bytes(entry.audio_aux_scores)
                                      for entry in self.cache.values()),
            }

    def _deprecated_error(self) -> RuntimeError:
        return RuntimeError(
            "Deprecated: 不能在 EncoderCacheHook 里自己调用 processor/generate。"
            "请继续走 FasterOmni 的 GOP 解析 + I 帧选择链路，"
            "在 SparseInferencePipeline._run_inference() 外层用 "
            "`with cache.active_cache_key(cache_key): ...` 包住原始推理。"
        )

    def _build_inputs(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - 明确禁用
        raise self._deprecated_error()

    def generate_with_cache(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - 明确禁用
        raise self._deprecated_error()


def patch_pipeline_run_inference(pipeline: Any, cache: EncoderCacheHook, cache_key: str):
    """给 pipeline._run_inference 打一层轻量补丁。

    这层补丁不改 FasterOmni 原有逻辑，只是在原始 `_run_inference()` 外层
    设置当前 cache key。真正的缓存命中仍发生在 `model.generate()` 内部。
    """
    original_run_inference = pipeline._run_inference

    @functools.wraps(original_run_inference)
    def patched_run_inference(selected, result, *args, **kwargs):
        resolved_cache_key = cache.resolve_cache_key(
            cache_key,
            selected=selected,
            result=result,
        )
        with cache.active_cache_key(resolved_cache_key):
            return original_run_inference(selected, result, *args, **kwargs)

    pipeline._run_inference = patched_run_inference
    return original_run_inference


def restore_pipeline_run_inference(pipeline: Any, original_run_inference: Any) -> None:
    """恢复 `_run_inference()` 原始实现。"""
    pipeline._run_inference = original_run_inference
