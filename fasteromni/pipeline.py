"""
FasterOmni 串行 Pipeline

串联选帧策略与 Qwen2.5-Omni 推理，将 GOP 解析 → 帧选择 → I 帧解码 → 模型推理 拧成一条流水线。
支持多种运行模式（生产主路径 / 对比基线 / 模态消融 / 归档分支），并接入两层缓存与显存优化组件。

主要模式：
- baseline:                         原生 Qwen2.5-Omni 全量帧推理（对比基线）
- naive(strategy=iframe_uniform):   主方案——GOP 级等间隔选 I 帧，不打分
- naive(strategy=iframe_codec):     Codec-aware GOP 选帧，packet_size 加权 + 时间覆盖
- naive(strategy=uniform|random):   对照方案——全视频等间隔/随机采样
- text/audio/video_only:            模态消融实验（1 黑帧 / 仅音频 / 仅视频）
- sparse / adaptive:                [已归档] AV-LRM 打分分支，保留用于复现实验

Usage:
    from fasteromni.pipeline import SparseInferencePipeline
    pipe = SparseInferencePipeline(model_dir="/path/to/model")
    result = pipe.run_naive(video_path, question, strategy="iframe_uniform", keep_ratio=0.5)
"""
from __future__ import annotations

import gc
import copy
from contextlib import ExitStack, nullcontext
import json as _json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    from typing_extensions import deprecated
except ImportError:
    def deprecated(_reason: str):
        def _decorator(func):
            return func
        return _decorator

import numpy as np
import torch

SCRIPT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCRIPT_ROOT not in sys.path:
    sys.path.insert(0, SCRIPT_ROOT)

from fasteromni.prefetch_buffer import PrefetchRingBuffer
from .backends import resolve_backend
from .token_manager import TokenModuleConfig, TokenModuleManager
from .media_runtime import configure_media_runtime
from .time_alignment import (MediaTimeline, AlignmentError, native_time_request,
                             probe_media, read_uniform_video, timeline_for_selected, canonical_media_identity)


def parse_gops(video_path):
    from .modules.gop_parser import parse_gops as parser
    configure_media_runtime()
    return parser(video_path)


def decode_i_frames(*args, **kwargs):
    from .modules.frame_decoder import decode_i_frames as decoder
    configure_media_runtime()
    return decoder(*args, **kwargs)


def extract_audio_from_video(video_path, sr=16000):
    # The historical extractor imports librosa before opening PyAV. Preload
    # that dependency so the final callback guard follows all its side effects.
    import librosa
    configure_media_runtime()
    try:
        import av
        container = av.open(video_path)
        has_audio = len(container.streams.audio) != 0
        container.close()
        if not has_audio:
            return None, sr
    except Exception:
        return None, sr
    with tempfile.TemporaryDirectory() as directory:
        tmp_wav = os.path.join(directory, "audio.wav")
        try:
            cmd = ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
                   "-ar", str(sr), "-ac", "1", tmp_wav]
            result = subprocess.run(cmd, capture_output=True, timeout=60)
            if result.returncode != 0 or not os.path.exists(tmp_wav):
                return None, sr
            audio, _ = librosa.load(tmp_wav, sr=sr)
            return audio, sr
        except Exception:
            return None, sr


def configure_allocator():
    raise NotImplementedError("Archived experimental memory optimization is unavailable.")


def install_defrag_hook(*args, **kwargs):
    raise NotImplementedError("Archived experimental memory optimization is unavailable.")


def temporary_truncate_decoder_layers(model, exit_layer):
    if exit_layer is not None and int(exit_layer) >= 0:
        raise NotImplementedError("Archived decoder truncation is unavailable.")
    return nullcontext()


def temporary_skip_decoder_layers(model, skip_layers):
    if skip_layers:
        raise NotImplementedError("Archived decoder skipping is unavailable.")
    return nullcontext()


@dataclass
class SelectedGOP:
    """Structural selector transport; archived sparse scoring remains separate."""
    gop: Any
    visual_score: float
    audio_score: float
    combined_score: float
    selected: bool


_DEFAULT_CODEC_WEIGHTS = (0.35, 0.30, 0.20, 0.15)
_QUESTION_CODEC_WEIGHTS = {
    # Provisional, predeclared profiles for the pilot. Each tuple is
    # (motion, spatial, bitrate, novelty) and sums to one.
    "static": (0.20, 0.50, 0.20, 0.10),
    "dynamic": (0.45, 0.20, 0.10, 0.25),
}


def classify_question_weight_mode(question: str = "", question_type: str = "") -> str:
    """Map benchmark task labels/text to a transparent weighting profile."""
    raw = f"{question_type or ''} {question or ''}".lower().replace("_", " ")
    if raw.strip().startswith("manual static"):
        return "static"
    if raw.strip().startswith("manual dynamic"):
        return "dynamic"
    dynamic_terms = (
        "action", "sequence", "prediction", "direction", "transition",
        "state change", "unexpected", "localization", "navigation",
        "interaction", "shuffle", "counterfactual", "temporal", "before",
        "after", "first", "then", "next", "while", "what happens", "why",
        "cause", "reason", "result", "change", "move", "moving", "walk",
        "run", "turn", "wave", "happen",
    )
    static_terms = (
        "object existence", "object count", "appearance", "color", "shape",
        "wearing", "where is", "what is visible", "how many objects", "visible",
        "attribute",
    )
    if any(term in raw for term in dynamic_terms):
        return "dynamic"
    if any(term in raw for term in static_terms):
        return "static"
    return "default"


def classify_task_label_weight_mode(dataset: str = "", question_type: str = "") -> str:
    """Map only benchmark-provided task labels to a weighting profile."""
    label = str(question_type or "").strip().lower().replace("_", " ")
    if label in {"ch", "cw", "tn", "tc", "tp"}:
        return "dynamic"
    if label in {"dc", "dl", "do"}:
        return "static"
    if label in {
        "attribute perception", "object recognition", "object reasoning",
        "spatial perception", "spatial reasoning", "ocr problems", "counting problem",
    }:
        return "static"
    if label in {"action reasoning", "action recognition", "temporal reasoning", "temporal perception"}:
        return "dynamic"
    if label in {"object existence", "moving attribute", "moving count"}:
        return "static"
    if label in {"action antonym", "action count", "action localization", "action prediction", "action sequence", "character order", "counterfactual inference", "egocentric navigation", "fine grained action", "moving direction", "object interaction", "object shuffle", "scene transition", "state change", "unexpected action"}:
        return "dynamic"
    return "default"


def codec_weights_for_question(
    question_weight_mode: str = "fixed",
    question_type: str = "",
    question: str = "",
) -> tuple[float, float, float, float]:
    if question_weight_mode == "fixed":
        return _DEFAULT_CODEC_WEIGHTS
    if question_weight_mode not in {"task", "text"}:
        raise ValueError(f"Unknown question_weight_mode: {question_weight_mode}")
    if question_weight_mode == "task":
        profile = classify_task_label_weight_mode("", question_type)
    else:
        profile = classify_question_weight_mode(question, "")
    return _QUESTION_CODEC_WEIGHTS.get(profile, _DEFAULT_CODEC_WEIGHTS)


def compute_retained_frames(
    gop_frame_counts,
    keep_ratio: float = 0.5,
    max_frames: int = 32,
    gop_filter_mode: str = "fixed",
    min_gop_frames: int = 10,
    min_frames: int = 8,
    n_floor: int = 0,
) -> Tuple[int, int, int]:
    """Return the retained frame count and the exact GOP filtering inputs."""
    if n_floor < 0:
        raise ValueError("n_floor must be non-negative")
    counts = list(gop_frame_counts or [])
    median_gop_frames = float(np.median(counts)) if counts else 0.0
    if gop_filter_mode not in {"fixed", "adaptive"}:
        raise ValueError(f"Unknown gop_filter_mode: {gop_filter_mode}")

    if gop_filter_mode == "adaptive":
        effective_min_gop = max(2, int(median_gop_frames * 0.5))
    else:
        effective_min_gop = min_gop_frames

    n_valid = sum(1 for count in counts if count >= effective_min_gop)

    if gop_filter_mode == "adaptive":
        if max_frames > 0 and n_valid > 0:
            adaptive_ratio = min(keep_ratio, max_frames / n_valid)
        else:
            adaptive_ratio = keep_ratio
        retained = max(min_frames, math.ceil(n_valid * adaptive_ratio))
        retained = min(retained, n_valid) if n_valid > 0 else min_frames
    else:
        scaled = math.ceil(n_valid * keep_ratio)
        retained = max(1, scaled)
        if n_floor > 0 and n_valid > 0:
            retained = min(n_valid, max(int(n_floor), scaled))

    if max_frames > 0:
        retained = min(retained, max_frames)
    return retained, n_valid, effective_min_gop


def _ffprobe_info(path: str, timeout: int = 15) -> dict:
    """获取视频元数据（fps、总帧数、分辨率）"""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration", "-of", "json", path,
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}")
    info = _json.loads(r.stdout)
    stream = info["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    rfr = stream.get("r_frame_rate", "30/1")
    num, den = rfr.split("/")
    fps = float(num) / float(den) if float(den) != 0 else 30.0
    nb = stream.get("nb_frames", "N/A")
    if nb not in ("N/A", "0"):
        total_frames = int(nb)
    else:
        dur = float(stream.get("duration", 0)
                     or info.get("format", {}).get("duration", 0) or 0)
        total_frames = max(1, int(dur * fps))
    return {"width": width, "height": height, "fps": fps,
            "total_frames": total_frames}


def _extract_frames_ffmpeg(path: str, indices: list, width: int, height: int,
                           timeout: int = 60) -> "list[Image.Image]":
    """通过 ffmpeg select 滤镜提取指定帧，返回 PIL Image 列表"""
    from PIL import Image
    select_expr = "+".join(f"eq(n\\,{idx})" for idx in indices)
    cmd = [
        "ffmpeg", "-y", "-i", path,
        "-vf", f"select='{select_expr}'",
        "-vsync", "vfr", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed: {r.returncode}")
    raw = r.stdout
    frame_size = width * height * 3
    n_got = len(raw) // frame_size
    frames = []
    for i in range(n_got):
        fb = raw[i * frame_size:(i + 1) * frame_size]
        arr = np.frombuffer(fb, dtype=np.uint8).reshape(height, width, 3)
        frames.append(Image.fromarray(arr))
    return frames


def _uniform_frame_indices(total_frames: int, selected_frames: int) -> List[int]:
    """Match Qwen's rounded linspace sampling and expose absolute frame ids."""
    if total_frames <= 0 or selected_frames <= 0:
        return []
    return np.linspace(0, total_frames - 1, selected_frames).round().astype(int).tolist()


def _audio_span_ms(audio_waveform: Any, sample_rate: int = 16000) -> Tuple[Optional[float], Optional[float]]:
    """Return the materialized audio interval for cache identity."""
    if audio_waveform is None:
        return None, None
    try:
        sample_count = int(audio_waveform.shape[-1])
    except (AttributeError, IndexError, TypeError, ValueError):
        try:
            sample_count = len(audio_waveform)
        except TypeError:
            return None, None
    if sample_count <= 0 or sample_rate <= 0:
        return None, None
    return 0.0, sample_count * 1000.0 / float(sample_rate)


@dataclass
class PipelineResult:
    """单次推理的完整结果"""
    mode: str                           # "baseline" or "sparse"
    video_path: str
    question: str

    # 模型输出
    output_text: str = ""

    # 耗时分解 (ms)
    gop_parse_ms: float = 0.0
    audio_extract_ms: float = 0.0
    scoring_ms: float = 0.0
    i_frame_decode_ms: float = 0.0
    preprocess_ms: float = 0.0          # 包括 process_mm_info 或 I 帧解码
    tokenize_ms: float = 0.0            # processor tokenize
    audio_feature_ms: float = 0.0       # whisper feature extraction
    generate_ms: float = 0.0             # model.generate() 延迟（max_new_tokens=1 时即为 TTFT）
    total_ms: float = 0.0               # 端到端总时间

    # Token 统计
    visual_tokens: int = 0
    audio_tokens: int = 0
    total_tokens: int = 0
    pruned_vis_tokens: int = 0
    kept_vis_tokens: int = 0
    prune_ms: float = 0.0
    generated_tokens: int = 0
    exit_layer: int = -1
    skip_layers: str = ""
    num_frames_input: int = 0           # 实际送入模型的帧数

    # I-frame supply gate statistics
    gate_enabled: bool = False
    gate_n_min: int = 0
    gate_iframes: int = 0
    gate_expected_retained: int = 0
    gate_n_floor: int = 0
    gate_base_retained: int = 0
    gate_route: str = ""
    gate_ms: float = 0.0

    # 稀疏化统计（仅 sparse 模式）
    total_gops: int = 0
    selected_gops: int = 0
    total_frames: int = 0
    keep_ratio_actual: float = 0.0
    kr_requested: float = 0.0
    kr_adaptive: float = 0.0

    # 修复相关字段
    adaptive_min_gop: int = 0
    effective_min_gop: int = 0
    gop_filter_mode: str = ""
    min_frames: int = 0

    # 选择策略信息（adaptive 模式用）
    selection_strategy: str = ""       # "top_k" / "uniform"
    score_variance: float = 0.0
    question_weight_mode: str = "fixed"
    question_type: str = ""
    codec_weight_motion: float = 0.35
    codec_weight_spatial: float = 0.30
    codec_weight_bitrate: float = 0.20
    codec_weight_novelty: float = 0.15

    # Training-free semantic preview statistics
    semantic_probe_ms: float = 0.0
    semantic_decode_ms: float = 0.0
    semantic_model_ms: float = 0.0
    semantic_load_ms: float = 0.0
    semantic_candidate_gops: int = 0
    semantic_score_margin: float = 0.0
    semantic_fallback: str = ""

    token_module: str = "none"
    token_module_stats: Dict[str, Any] = field(default_factory=dict)
    time_metadata: Dict[str, Any] = field(default_factory=dict)
    cache_identity: str = ""
    has_audio: bool = False
    source_has_audio: bool = False
    effective_vtw_completed_layers: Optional[int] = None
    effective_visual_keep_ratio: Optional[float] = None
    effective_audio_keep_ratio: Optional[float] = None

    # 错误
    error: Optional[str] = None


@dataclass
class SelectedFrames:
    """帧选择的输出 = 统一推理引擎的输入"""
    conversation: list
    videos: list
    audio: Optional[list]
    use_audio_in_video: bool
    num_frames_input: int

    preprocess_ms: float = 0.0
    tokenize_overhead_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Encoder-cache identity.  These describe the materialized input rather
    # than only its tensor shape, so two questions over the same video reuse
    # features exactly when their selected media are identical.
    video_path: str = ""
    max_frames: int = 0
    keep_ratio: float = 1.0
    selection_strategy: str = ""
    frame_indices: Optional[List[int]] = None
    frame_pts: Optional[List[int]] = None
    audio_start_ms: Optional[float] = None
    audio_end_ms: Optional[float] = None
    frame_times_sec: Optional[Tuple[float, ...]] = None
    timeline: Optional[MediaTimeline] = None
    cache_identity: str = ""
    has_audio: bool = False
    source_has_audio: bool = False
    gate_route: str = ""


PreparedMedia = SelectedFrames


class SparseInferencePipeline:
    """FasterOmni 串行推理 Pipeline"""

    def __init__(
        self,
        model_dir: str = "Qwen/Qwen2.5-Omni-7B",
        dtype: str = "bf16",
        prefetch_capacity: int = 0,
        memory_optimize: bool = False,
        enable_pruning: bool = False,
        token_module: Optional[str] = None,
        vtw_layers: int = 19,
        visual_keep_ratio: float = 0.7,
        audio_keep_ratio: float = 0.7,
        encoder_cache_enabled: bool = False,
        encoder_cache_capacity: Optional[int] = 2,
    ):
        if encoder_cache_capacity is not None and (isinstance(encoder_cache_capacity, bool)
                or int(encoder_cache_capacity) != encoder_cache_capacity or encoder_cache_capacity < 0):
            raise ValueError("encoder_cache_capacity must be None or a nonnegative integer")
        self._closed = False
        self._close_completed = False
        self.model_dir = model_dir
        self.dtype = dtype
        self.memory_optimize = memory_optimize
        self._model = None
        self._proc = None
        self._fe = None
        self._defrag_hook = None
        self._prefetch_buffer = PrefetchRingBuffer(capacity=prefetch_capacity)
        self._iframe_gate_cache: Dict[str, List[int]] = {}
        self._media_probe_cache: Dict[str, dict] = {}
        self.enable_pruning = bool(enable_pruning)
        self.token_module = token_module
        self._token_manager = TokenModuleManager(TokenModuleConfig(
            completed_full_layers=vtw_layers, visual_keep_ratio=visual_keep_ratio,
            audio_keep_ratio=audio_keep_ratio))
        self.encoder_cache_enabled = bool(encoder_cache_enabled)
        self.encoder_cache_capacity = encoder_cache_capacity
        self._encoder_cache = None

    def load_model(self):
        """加载模型（只加载一次）"""
        self._ensure_open()
        if self._model is not None:
            return

        # Layer 0: 分配器调优（必须在第一次 CUDA 分配前）
        if self.memory_optimize:
            configure_allocator()

        backend = resolve_backend(self.model_dir)
        print(f"Loading {backend.name} model...", flush=True)
        t0 = time.perf_counter()
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(self.dtype)
        if dtype is None:
            raise ValueError("dtype must be bf16/fp16/fp32")
        model, proc, fe = backend.load_model(self.model_dir, dtype)
        load_ms = (time.perf_counter() - t0) * 1000
        print(f"Model loaded in {load_ms:.0f}ms", flush=True)

        self._model = model
        self._proc = proc
        self._fe = fe
        if self.encoder_cache_enabled:
            from .encoder_cache import EncoderCacheHook
            self._encoder_cache = EncoderCacheHook(model, max_media_entries=self.encoder_cache_capacity)
            self._encoder_cache.enable()

        # Layer 1: ViT 编码后 defrag hook
        if self.memory_optimize:
            self._defrag_hook = install_defrag_hook(model, force_defrag=True)

    def _clear_gpu(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def prefetch_video(self, video_path: str, select_fn_name: str = "naive", **kwargs) -> Optional[str]:
        """提交后台预取任务（在GPU推理期间预取下一个视频的CPU预处理结果）

        Args:
            video_path: 下一个视频的路径
            select_fn_name: 帧选择函数名 ("naive", "sparse", "baseline")
            **kwargs: 传给对应 _select_* 方法的参数
        """
        self._ensure_open()
        fn_map = {
            "naive": self._select_naive,
            "sparse": self._select_sparse,
            "baseline": self._select_baseline,
            "gated": self._prepare_gated,
            "uniform_matched_k": self._select_uniform_matched_k,
        }
        select_fn = fn_map.get(select_fn_name)
        if select_fn is None:
            return None
        kwargs['video_path'] = video_path
        return self._prefetch_buffer.submit_prefetch(video_path, select_fn, kwargs)

    def release_prefetch(self, handle: Optional[str]) -> bool:
        """Release only CPU prepared-input reuse; encoder/aux features stay warm."""
        return self._prefetch_buffer.release(handle)

    def release_media(self, media_identity_or_prepared, *, prefetch_handle=None) -> dict:
        """End a video group: release all encoder/aux features for its identity.

        Multiple questions may share the prepared payload. Call this once at
        group end; prefetch_handle optionally releases its CPU buffer slot too.
        Cleanup remains harmless after close() and after LRU eviction.
        """
        identity = (media_identity_or_prepared.cache_identity if isinstance(media_identity_or_prepared, SelectedFrames)
                    else str(media_identity_or_prepared))
        if not identity:
            raise ValueError("release_media requires the canonical prepared media identity")
        cache = self._encoder_cache
        if self._token_manager._active:
            raise RuntimeError("Finish the active GPU request before releasing its media group")
        present = identity in cache.cache if cache is not None else False
        if cache is not None:
            cache.clear_cache(identity)
        cpu_released = self.release_prefetch(prefetch_handle) if prefetch_handle is not None else False
        return {"media_identity": identity, "encoder_entry_released": present, "prefetch_released": cpu_released}

    def prefetch_stats(self) -> dict:
        """返回预取缓冲区统计信息"""
        return self._prefetch_buffer.stats()

    @property
    def closed(self):
        return self._closed

    def _ensure_open(self):
        if getattr(self, "_closed", False):
            raise RuntimeError("Pipeline is closed; create a new instance for another request")

    def close(self, *, wait=True):
        """Explicitly finish CPU workers and restore model-owned encoder hooks.

        The model/processor remain available to their external owner. Weight
        tensors and original model methods are preserved; this instance rejects
        further preparation/inference. wait=True is the normal group/batch exit.
        """
        if getattr(self, "_close_completed", False):
            return
        manager = getattr(self, "_token_manager", None)
        if manager is not None and manager._active:
            raise RuntimeError("Finish the active GPU request before closing its pipeline")
        self._closed = True
        try:
            buffer = getattr(self, "_prefetch_buffer", None)
            if buffer is not None:
                buffer.shutdown(wait=wait)
        finally:
            try:
                cache = getattr(self, "_encoder_cache", None)
                if cache is not None:
                    cache.disable(clear_cache=True)
            finally:
                hook = getattr(self, "_defrag_hook", None)
                if hook is not None:
                    hook.disable()
                    self._defrag_hook = None
                for name in ("_media_probe_cache", "_iframe_gate_cache"):
                    mapping = getattr(self, name, None)
                    if mapping is not None:
                        mapping.clear()
        self._close_completed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __del__(self):
        try:
            self.close(wait=False)
        except Exception:
            # Explicit close/context-manager exits surface cleanup failures;
            # interpreter-finalization destructors only provide a best effort.
            pass

    def _sync_devices(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _frames_to_video_tensor(self, frames_pil: List[Any]) -> torch.Tensor:
        """将 PIL Image 列表转为 video tensor (T, C, H, W) float32，已 resize。"""
        # 转为 tensor 并 resize（复用 fetch_video 的 resize 逻辑）
        from qwen_omni_utils.v2_5.vision_process import (
            FRAME_FACTOR, smart_resize,
        )
        # 兼容新版 qwen_omni_utils
        try:
            from qwen_omni_utils.v2_5.vision_process import IMAGE_FACTOR
        except ImportError:
            IMAGE_FACTOR = 28
        try:
            from qwen_omni_utils.v2_5.vision_process import (
                VIDEO_MIN_PIXELS, VIDEO_MAX_PIXELS, VIDEO_TOTAL_PIXELS
            )
        except ImportError:
            from qwen_omni_utils.v2_5.vision_process import (
                VIDEO_MIN_TOKEN_NUM, VIDEO_MAX_TOKEN_NUM
            )
            VIDEO_MIN_PIXELS = VIDEO_MIN_TOKEN_NUM * IMAGE_FACTOR * IMAGE_FACTOR
            VIDEO_MAX_PIXELS = VIDEO_MAX_TOKEN_NUM * IMAGE_FACTOR * IMAGE_FACTOR
            VIDEO_TOTAL_PIXELS = 24883200
        from torchvision.transforms.functional import resize as tv_resize
        from torchvision.transforms import InterpolationMode

        configure_media_runtime()

        nframes = len(frames_pil)
        first = frames_pil[0]
        width, height = first.size  # PIL: (W, H)

        # 计算 max_pixels（与 fetch_video 一致）
        max_pixels = max(
            min(VIDEO_MAX_PIXELS, VIDEO_TOTAL_PIXELS / nframes * FRAME_FACTOR),
            int(VIDEO_MIN_PIXELS * 1.05)
        )
        resized_height, resized_width = smart_resize(
            height, width,
            factor=IMAGE_FACTOR,
            min_pixels=VIDEO_MIN_PIXELS,
            max_pixels=max_pixels,
        )

        # PIL → tensor (T, C, H, W) float32
        frame_tensors = []
        for img in frames_pil:
            arr = np.array(img)  # (H, W, C) uint8
            t = torch.from_numpy(arr).permute(2, 0, 1).float()  # (C, H, W)
            frame_tensors.append(t)
        video_tensor = torch.stack(frame_tensors)  # (T, C, H, W)

        # Resize（与 fetch_video 一致）
        video_tensor = tv_resize(
            video_tensor,
            [resized_height, resized_width],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ).float()
        return video_tensor

    def _count_tokens(self, inputs) -> Tuple[int, int, int]:
        """统计 visual / audio / total tokens"""
        if "input_ids" not in inputs:
            return 0, 0, 0
        
        ids = inputs["input_ids"][0]
        
        # Qwen2.5-Omni 的 special token IDs（硬编码，避免依赖 profiling_utils）
        # Vision: <|vision_bos|>=151652, <|vision_eos|>=151653, <|vision_pad|>=151654, <|IMAGE|>=151655, <|VIDEO|>=151656
        # Audio: <|AUDIO|>=151646, <|audio_bos|>=151647, <|audio_eos|>=151648
        vision_ids = {151652, 151653, 151654, 151655, 151656}
        audio_ids = {151646, 151647, 151648}
        
        visual = sum(int((ids == tid).sum().item()) for tid in vision_ids)
        audio = sum(int((ids == tid).sum().item()) for tid in audio_ids)
        total = int(ids.shape[-1])
        
        return visual, audio, total

    def _resize_video_tensor(self, video_tensor):
        """Frozen native qwen resize policy applied to explicit CPU pixels."""
        from qwen_omni_utils.v2_5.vision_process import smart_resize, FRAME_FACTOR
        from qwen_omni_utils.v2_5 import vision_process as vision
        from torchvision.transforms.functional import resize
        from torchvision.transforms import InterpolationMode
        configure_media_runtime()
        factor = int(getattr(vision, "IMAGE_FACTOR", 28))
        min_pixels = getattr(vision, "VIDEO_MIN_PIXELS", None)
        max_pixels_native = getattr(vision, "VIDEO_MAX_PIXELS", None)
        if min_pixels is None:
            min_pixels = vision.VIDEO_MIN_TOKEN_NUM * factor * factor
            max_pixels_native = vision.VIDEO_MAX_TOKEN_NUM * factor * factor
        total_pixels = getattr(vision, "VIDEO_TOTAL_PIXELS", 24883200)
        count, _, height, width = video_tensor.shape
        maximum = max(min(max_pixels_native, total_pixels / count * FRAME_FACTOR), int(min_pixels * 1.05))
        resized_h, resized_w = smart_resize(height, width, factor=factor, min_pixels=min_pixels, max_pixels=maximum)
        return resize(video_tensor, [resized_h, resized_w], interpolation=InterpolationMode.BICUBIC,
                      antialias=True).float()

    def _probe_media(self, video_path):
        self._ensure_open()
        return probe_media(video_path, self._media_probe_cache)

    def _finalize_prepared(self, selected, preparation_policy=None):
        self._ensure_open()
        for value in [*(selected.videos or []), *(selected.audio or [])]:
            if torch.is_tensor(value) and value.device.type != "cpu":
                raise AlignmentError("Prepared media is CPU-only; model/CUDA ownership belongs to the consumer")
        if selected.timeline is not None:
            if not selected.cache_identity:
                raise AlignmentError("Prepared timeline is missing canonical media identity")
            return selected
        media = self._probe_media(selected.video_path)
        timeline, has_audio, source_has_audio = timeline_for_selected(selected, media)
        selected.timeline = timeline
        selected.frame_times_sec = timeline.frame_times_sec
        selected.has_audio = has_audio
        selected.source_has_audio = source_has_audio
        selected.use_audio_in_video = has_audio
        if not has_audio:
            selected.audio = None
        selected.audio_start_ms = timeline.audio_start_sec * 1000 if has_audio else None
        selected.audio_end_ms = timeline.audio_end_sec * 1000 if has_audio else None
        policy = preparation_policy or selected.metadata.get("preparation_policy", {})
        selected.metadata = copy.deepcopy(selected.metadata)
        selected.metadata.update(preparation_policy=copy.deepcopy(policy), has_audio=has_audio,
                                 source_has_audio=source_has_audio, media_origin=copy.deepcopy(media),
                                 media_runtime=configure_media_runtime())
        selected.cache_identity = canonical_media_identity(selected, policy)
        return selected

    @staticmethod
    def _request_copy(prepared, question):
        selected = copy.copy(prepared)
        selected.metadata = copy.deepcopy(prepared.metadata)
        selected.conversation = copy.deepcopy(prepared.conversation)
        for turn in selected.conversation:
            if turn.get("role") == "user":
                content = turn.get("content", [])
                texts = [item for item in content if item.get("type") == "text"]
                if texts:
                    texts[-1]["text"] = question
                else:
                    content.append({"type": "text", "text": question})
        return selected

    def consume_prepared(self, prepared, question, *, token_module=None, max_new_tokens=256,
                         vtw_layers=None, visual_keep_ratio=None, audio_keep_ratio=None,
                         prune_layer=-1, score_mode="last_token", score_k=8,
                         exit_layer=-1, skip_layers=None):
        """GPU consumer; one immutable CPU payload can serve independent questions."""
        self._ensure_open()
        self.load_model()
        started = time.perf_counter()
        selected = self._request_copy(prepared, question)
        result = PipelineResult(mode=selected.gate_route or selected.selection_strategy,
                                video_path=selected.video_path, question=question)
        for name in result.__dataclass_fields__:
            if name in selected.metadata:
                setattr(result, name, copy.deepcopy(selected.metadata[name]))
        result.preprocess_ms = selected.preprocess_ms
        result.num_frames_input = selected.num_frames_input
        result.gate_route = selected.gate_route
        try:
            if selected.metadata.get("selection_error"):
                raise AlignmentError(selected.metadata["selection_error"])
            self._run_inference(selected, result, max_new_tokens=max_new_tokens, token_module=token_module,
                                vtw_layers=vtw_layers, visual_keep_ratio=visual_keep_ratio,
                                audio_keep_ratio=audio_keep_ratio, prune_layer=prune_layer,
                                score_mode=score_mode, score_k=score_k, exit_layer=exit_layer,
                                skip_layers=skip_layers)
        except torch.cuda.OutOfMemoryError:
            result.error = "OOM"
            self._clear_gpu()
        except Exception as error:
            result.error = str(error) or repr(error)
        result.total_ms = (time.perf_counter() - started) * 1000
        return result

    def _run_inference(self, selected, result, max_new_tokens=256, prune_layer=-1,
                       prune_keep_ratio=None, score_mode="last_token", score_k=8,
                       exit_layer=-1, skip_layers=None, *, token_module=None,
                       token_config=None, vtw_layers=None, visual_keep_ratio=None,
                       audio_keep_ratio=None):
        """Common consumer for both gate routes, with one request token module."""
        self._ensure_open()
        model, proc = self._model, self._proc
        if selected.timeline is None:
            if not selected.video_path:
                raise AlignmentError("Archived synthetic text/audio selectors require an explicit synthetic media timeline; use their frozen historical pipeline")
            # Compatibility for historical selectors. Main prepare/gate methods
            # finalize inside the CPU producer before invoking this consumer.
            selected = self._finalize_prepared(selected)
        selected = self._request_copy(selected, result.question)
        result.num_frames_input = selected.num_frames_input
        result.exit_layer, result.skip_layers = int(exit_layer), skip_layers or ""
        result.cache_identity = selected.cache_identity
        result.has_audio, result.source_has_audio = selected.has_audio, selected.source_has_audio
        backend = resolve_backend(model)
        started = time.perf_counter()
        prepared = backend.prepare_inputs(model, proc, selected, result.question)
        result.tokenize_ms = selected.tokenize_overhead_ms + (time.perf_counter() - started) * 1000
        inputs = prepared.inputs
        result.time_metadata = dict(prepared.time_metadata)
        result.visual_tokens, result.audio_tokens = prepared.visual_tokens, prepared.audio_tokens
        result.total_tokens = prepared.total_tokens
        request_masks = dict(visual_mask=prepared.visual_mask, audio_mask=prepared.audio_mask)
        request_masks.update(prepared.request_masks)
        if visual_keep_ratio is None:
            visual_keep_ratio = prune_keep_ratio
        module = self.token_module if token_module is None else token_module
        config = token_config or self._token_manager.resolve(
            enable_pruning=self.enable_pruning, token_module=module, vtw_layers=vtw_layers,
            visual_keep_ratio=visual_keep_ratio, audio_keep_ratio=audio_keep_ratio,
            prune_layer=prune_layer, score_mode=score_mode, score_k=score_k)
        self._sync_devices()
        started = time.perf_counter()
        stats = {}
        try:
            with ExitStack() as stack:
                if self._encoder_cache is not None and self._encoder_cache.hook_enabled:
                    stack.enter_context(self._encoder_cache.active_cache_key(selected.cache_identity))
                if prepared.use_native_time_hook:
                    stack.enter_context(native_time_request(model, inputs["input_ids"], prepared.positions, prepared.delta))
                stats = stack.enter_context(self._token_manager.request(
                    model, config, inputs, timeline=selected.timeline,
                    media_identity=selected.cache_identity, has_audio=selected.has_audio,
                    audio_salience_provider=self._encoder_cache if self._encoder_cache is not None and self._encoder_cache.hook_enabled else None,
                    **request_masks))
                stack.enter_context(temporary_truncate_decoder_layers(model, exit_layer))
                stack.enter_context(temporary_skip_decoder_layers(model, skip_layers))
                with torch.no_grad():
                    generated = backend.generate(model, proc, inputs, max_new_tokens=max_new_tokens)
        finally:
            result.token_module_stats = copy.deepcopy(stats)
            result.token_module = config.mode
            result.effective_vtw_completed_layers = config.completed_full_layers if config.mode == "vtw" else None
            result.effective_visual_keep_ratio = config.visual_keep_ratio if config.mode in {"omnizip_visual", "omnizip_joint", "legacy", "fastv"} else None
            result.effective_audio_keep_ratio = config.audio_keep_ratio if config.mode == "omnizip_joint" else None
            result.kept_vis_tokens = int(stats.get("kept_vis_tokens", result.visual_tokens))
            result.pruned_vis_tokens = result.visual_tokens - result.kept_vis_tokens
            result.prune_ms = float(stats.get("prune_ms", stats.get("compression_ms", 0.0)))
        self._sync_devices()
        result.generate_ms = (time.perf_counter() - started) * 1000
        result.generated_tokens = generated.generated_tokens
        result.output_text = generated.output_text
        if generated.generated_token_ids is not None:
            result.time_metadata["generated_token_ids"] = generated.generated_token_ids

    def _select_baseline(self, video_path, question="", max_frames=0, skip_audio=False, *, exact_count=False):
        """Explicit native uniform reader: pixels, IDs and actual timestamps."""
        self._ensure_open()
        configure_media_runtime(preload_video_dependencies=True)
        started = time.perf_counter()
        media = self._probe_media(video_path)
        pixels, reader_metadata = read_uniform_video(video_path, max_frames, media=media, exact_count=exact_count)
        waveform = None
        audio_started = time.perf_counter()
        sample_rate = 16000
        if not skip_audio and media["audio_first_sec"] is not None:
            waveform, sample_rate = extract_audio_from_video(video_path, sr=sample_rate)
            if waveform is None or len(waveform) == 0:
                raise AlignmentError("Source audio stream exists but extraction failed")
        audio_ms = (time.perf_counter() - audio_started) * 1000
        video_tensor = self._resize_video_tensor(pixels)
        metadata = dict(reader_metadata, audio_extract_ms=audio_ms, audio_sample_rate=sample_rate,
                        audio_intentionally_skipped=bool(skip_audio),
                        preparation_policy={"mode":"baseline_uniform","max_frames":max_frames,
                                            "skip_audio":bool(skip_audio),"reader":"native_actual_timestamps_v1"})
        selected = SelectedFrames(
            conversation=[{"role":"user","content":[{"type":"video","video":str(video_path)},
                                                   {"type":"text","text":question}]}],
            videos=[video_tensor], audio=[waveform] if waveform is not None else None,
            use_audio_in_video=waveform is not None, num_frames_input=int(video_tensor.shape[0]),
            video_path=video_path, max_frames=max_frames, keep_ratio=1.0,
            selection_strategy="baseline_uniform", frame_indices=reader_metadata["frame_indices"],
            frame_times_sec=reader_metadata["frame_times_sec"], metadata=metadata,
            preprocess_ms=(time.perf_counter()-started)*1000)
        return self._finalize_prepared(selected)

    def _prepare_gated(self, video_path, question="", n_min=4, strategy="iframe_uniform",
                       keep_ratio=0.5, max_frames=32, seed=42, gop_filter_mode="fixed",
                       min_gop_frames=10, min_frames=8, question_weight_mode="fixed",
                       question_type="", skip_audio=False, n_floor: int = 0, *, uniform_matched_k=False):
        """CPU-only route producer. It owns no model, processor or CUDA state."""
        self._ensure_open()
        configure_media_runtime(preload_video_dependencies=True)
        started = time.perf_counter()
        if n_min < 1:
            raise ValueError("n_min must be positive")
        path = os.path.realpath(video_path)
        stat = os.stat(path)
        count_key = f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
        counts = self._iframe_gate_cache.get(count_key)
        if counts is None:
            analysis = parse_gops(video_path)
            counts = [int(g.num_frames) for g in analysis.gops]
            self._iframe_gate_cache[count_key] = counts
        base_retained, valid, effective = compute_retained_frames(
            counts, keep_ratio, max_frames, gop_filter_mode, min_gop_frames, min_frames, n_floor=0)
        retained, _, _ = compute_retained_frames(
            counts, keep_ratio, max_frames, gop_filter_mode, min_gop_frames, min_frames, n_floor=n_floor)
        gate_ms = (time.perf_counter()-started)*1000
        if base_retained >= n_min:
            if uniform_matched_k:
                selected = self._select_baseline(
                    video_path, question, max_frames=retained, skip_audio=skip_audio, exact_count=True,
                )
            else:
                selected = self._select_naive(video_path, question, strategy=strategy, keep_ratio=keep_ratio,
                    max_frames=max_frames, seed=seed, skip_audio=skip_audio, gop_filter_mode=gop_filter_mode,
                    min_gop_frames=min_gop_frames, min_frames=min_frames, question_weight_mode=question_weight_mode,
                    question_type=question_type, n_floor=n_floor)
            route = "frame_token"
            expected_retained = retained
        else:
            selected = self._select_baseline(video_path, question, max_frames=max_frames, skip_audio=skip_audio)
            route = "token_only"
            expected_retained = base_retained
        selected.gate_route = route
        selected.metadata = copy.deepcopy(selected.metadata)
        selected.metadata.update(gate_enabled=True, gate_n_min=int(n_min), gate_iframes=len(counts),
                                 gate_expected_retained=int(expected_retained), gate_route=route, gate_ms=gate_ms,
                                 gate_n_floor=int(n_floor), gate_base_retained=int(base_retained),
                                 gate_valid_gops=int(valid), gate_effective_min_gop=int(effective))
        selected.preprocess_ms += gate_ms
        policy = dict(selected.metadata.get("preparation_policy", {}), gate_n_min=n_min,
                      gate_route=route, gop_filter_mode=gop_filter_mode, min_gop_frames=min_gop_frames,
                      min_frames=min_frames, requested_keep_ratio=keep_ratio)
        if n_floor > 0:
            policy["gate_n_floor"] = int(n_floor)
        if uniform_matched_k:
            selected.selection_strategy = "uniform_matched_k"
            selected.metadata["selection_strategy"] = selected.selection_strategy
            policy["mode"] = selected.selection_strategy
        # Route and preparation policy are canonical cache inputs. Existing
        # payload media remain CPU-owned and read-only across questions.
        selected.timeline = None
        selected.cache_identity = ""
        return self._finalize_prepared(selected, policy)

    def _select_uniform_matched_k(self, video_path, question="", n_min=4, n_floor=24,
                                  keep_ratio=0.5, max_frames=32, skip_audio=False):
        return self._prepare_gated(video_path, question, n_min=n_min, n_floor=n_floor,
                                   keep_ratio=keep_ratio, max_frames=max_frames, skip_audio=skip_audio,
                                   uniform_matched_k=True)

    def _select_sparse(
        self,
        video_path: str,
        question: str,
        alpha: float = 0.5,
        keep_ratio: float = 0.5,
        variance_threshold: float = 0.05,
        min_gop_frames: int = 10,
        skip_audio: bool = False,
        max_frames: int = 32,
        max_audio_sec: float = 0,
        min_frames: int = 8,
    ) -> SelectedFrames:
        # === Step 1: GOP 解析 ===
        self._ensure_open()
        try:
            from .modules.audio_energy import extract_audio_energy_per_gop
        except ImportError as error:
            raise NotImplementedError(
                "Exploratory audio_energy / semantic_selector modules are archived and not part of the FasterOmni release pipeline."
            ) from error
        configure_media_runtime(preload_video_dependencies=True)
        from .modules.sparse import score_gops, select_gops, get_selection_summary
        t0 = time.perf_counter()
        gop_analysis = parse_gops(video_path)
        gop_parse_ms = (time.perf_counter() - t0) * 1000
        total_frames = gop_analysis.total_frames
        total_gops = gop_analysis.num_gops

        # === Step 2: 音频提取 + 能量计算 ===
        t0 = time.perf_counter()
        audio_waveform, sr = extract_audio_from_video(video_path, sr=16000)
        audio_energies = extract_audio_energy_per_gop(video_path, gop_analysis.gops, audio=audio_waveform)
        audio_extract_ms = (time.perf_counter() - t0) * 1000

        # === Step 3: AV-LRM 打分 + 选择 ===
        t0 = time.perf_counter()
        all_gop_frames = [g.num_frames for g in gop_analysis.gops]
        median_gop_frames = float(np.median(all_gop_frames)) if all_gop_frames else 0
        adaptive_min_gop = max(2, int(median_gop_frames * 0.5))
        scored_gops = score_gops(gop_analysis.gops, audio_energies,
                                 alpha=alpha, min_gop_frames=adaptive_min_gop)
        valid_gops_list = [sg for sg in scored_gops if sg.combined_score >= 0]
        n_valid = len(valid_gops_list)
        if max_frames > 0 and n_valid > 0:
            kr_adaptive = min(keep_ratio, max_frames / n_valid)
        else:
            kr_adaptive = keep_ratio
        scored_gops = select_gops(scored_gops, keep_ratio=kr_adaptive,
                                  variance_threshold=variance_threshold,
                                  min_frames=min_frames)
        scoring_ms = (time.perf_counter() - t0) * 1000

        summary = get_selection_summary(scored_gops)
        selected_gops = summary["selected_gops"]
        keep_ratio_actual = summary["keep_ratio_actual"]

        # === Step 4: I 帧解码 ===
        t0 = time.perf_counter()
        decode_stats: Dict[str, Any] = {}
        i_frames, decode_ms = decode_i_frames(
            video_path, scored_gops, stats=decode_stats
        )
        frame_pts = list(decode_stats.get("returned_pts", []))
        # 如果 I 帧数超过 max_frames，等间隔降采样
        if max_frames > 0 and len(i_frames) > max_frames:
            indices = np.linspace(0, len(i_frames) - 1, max_frames).astype(int)
            i_frames = [i_frames[i] for i in indices]
            frame_pts = [frame_pts[i] for i in indices]
        i_frame_decode_ms = decode_ms
        num_frames_input = len(i_frames)
        preprocess_ms = gop_parse_ms + audio_extract_ms + scoring_ms + i_frame_decode_ms

        score_variance = summary.get("score_variance", 0.0)
        selection_strategy = "uniform_boosted" if score_variance > variance_threshold else "uniform"

        metadata = {
            "gop_parse_ms": gop_parse_ms,
            "audio_extract_ms": audio_extract_ms,
            "scoring_ms": scoring_ms,
            "i_frame_decode_ms": i_frame_decode_ms,
            "total_gops": total_gops,
            "selected_gops": selected_gops,
            "selection_strategy": selection_strategy,
            "score_variance": score_variance,
            "min_gop_frames": min_gop_frames,
            "adaptive_min_gop": adaptive_min_gop,
            "total_frames": total_frames,
            "keep_ratio_actual": keep_ratio_actual,
            "kr_requested": keep_ratio,
            "kr_adaptive": kr_adaptive,
            "adaptive_triggered": kr_adaptive < keep_ratio,
            "min_frames": min_frames,
            "score_variance": score_variance,
            "selection_strategy": selection_strategy,
            "frame_pts": list(frame_pts),
            "decoder_stats": copy.deepcopy(decode_stats),
        }

        # 当只有 1 个有效 GOP 时，音频与 1 帧视频在 processor 中可能无法对齐
        # 自动跳过音频，避免 Qwen2.5-Omni processor 的 StopIteration
        if len(valid_gops_list) <= 1:
            skip_audio = True

        if not i_frames:
            return SelectedFrames(
                conversation=[],
                videos=[],
                audio=None,
                use_audio_in_video=(not skip_audio),
                num_frames_input=num_frames_input,
                preprocess_ms=preprocess_ms,
                metadata={**metadata, "selection_error": "No I-frames decoded"},
                video_path=video_path,
                max_frames=max_frames,
                keep_ratio=keep_ratio,
                selection_strategy=f"sparse_{selection_strategy}",
                frame_pts=frame_pts,
            )

        # === Step 5: 构造模型输入 ===
        # 将 I 帧转为 video tensor (T, C, H, W)，走 video 处理路径
        # 保证与 baseline 使用相同的 tokenization 逻辑
        t0 = time.perf_counter()
        video_tensor = self._frames_to_video_tensor(i_frames)

        # 使用 video conversation template
        video_ele = {"type": "video", "video": str(video_path)}
        conversation = [{"role": "user", "content": [video_ele, {"type": "text", "text": question}]}]

        # 音频截断：避免长视频音频 token 过多导致 OOM
        # max_audio_sec=0 表示自动匹配选中帧的时间跨度
        if audio_waveform is not None and not skip_audio:
            if max_audio_sec > 0:
                max_samples = int(max_audio_sec * sr)
            else:
                # 自动计算：取选中 GOP 的最大结束时间
                selected = [sg for sg in scored_gops if sg.selected]
                if selected:
                    # 确保至少保留到最后一个选中 GOP 的音频
                    max_end = max(sg.gop.end_time_sec or 0 for sg in selected)
                    # 如果最后一个有效 GOP 不在选中列表，也保留其音频（避免丢尾）
                    valid_gops = [sg for sg in scored_gops if sg.combined_score >= 0]
                    if valid_gops and valid_gops[-1] not in selected:
                        max_end = max(max_end, valid_gops[-1].gop.end_time_sec or 0)
                    max_samples = int((max_end + 1.0) * sr)  # +1s 余量
                else:
                    max_samples = len(audio_waveform)
            if len(audio_waveform) > max_samples:
                audio_waveform = audio_waveform[:max_samples]

        audio_arg = None if skip_audio else ([audio_waveform] if audio_waveform is not None else None)
        audio_start_ms, audio_end_ms = _audio_span_ms(
            audio_waveform if audio_arg is not None else None, sr
        )
        tokenize_overhead_ms = (time.perf_counter() - t0) * 1000

        return SelectedFrames(
            conversation=conversation,
            videos=[video_tensor],
            audio=audio_arg,
            use_audio_in_video=(not skip_audio),
            num_frames_input=num_frames_input,
            preprocess_ms=preprocess_ms,
            tokenize_overhead_ms=tokenize_overhead_ms,
            metadata=metadata,
            video_path=video_path,
            max_frames=max_frames,
            keep_ratio=keep_ratio,
            selection_strategy=f"sparse_{selection_strategy}",
            frame_pts=frame_pts,
            audio_start_ms=audio_start_ms,
            audio_end_ms=audio_end_ms,
        )

    def _select_naive(
        self,
        video_path: str,
        question: str,
        strategy: str = "uniform",
        keep_ratio: float = 0.5,
        max_frames: int = 32,
        seed: int = 42,
        skip_audio: bool = False,
        gop_filter_mode: str = "fixed",
        min_gop_frames: int = 10,
        min_frames: int = 8,
        question_weight_mode: str = "fixed",
        question_type: str = "",
        n_floor: int = 0,
    ) -> SelectedFrames:
        # === Step 1: GOP 解析（确定帧数 K，与 sparse 匹配）===
        self._ensure_open()
        configure_media_runtime(preload_video_dependencies=True)
        t0 = time.perf_counter()
        gop_analysis = parse_gops(video_path)
        gop_parse_ms = (time.perf_counter() - t0) * 1000
        total_gops = gop_analysis.num_gops
        total_frames = gop_analysis.total_frames

        all_gop_frames = [g.num_frames for g in gop_analysis.gops]
        K, n_valid, effective_min_gop = compute_retained_frames(
            all_gop_frames,
            keep_ratio=keep_ratio,
            max_frames=max_frames,
            gop_filter_mode=gop_filter_mode,
            min_gop_frames=min_gop_frames,
            min_frames=min_frames,
            n_floor=n_floor,
        )
        valid_gops = [
            g for g in gop_analysis.gops
            if g.num_frames >= effective_min_gop
        ]
        if gop_filter_mode == "adaptive" and max_frames > 0 and n_valid > 0:
            kr_adaptive = min(keep_ratio, max_frames / n_valid)
        else:
            kr_adaptive = keep_ratio
        selected_gops = K
        keep_ratio_actual = (K / n_valid if n_valid else 0)

        # === Step 2: 帧选择（策略相关）===
        audio_max_end = None
        frame_indices: Optional[List[int]] = None
        frame_pts: Optional[List[int]] = None
        decode_stats: Dict[str, Any] = {}
        if strategy == "iframe_uniform":
            n_valid = len(valid_gops)
            if n_valid > 0:
                gop_indices = np.linspace(
                    0, n_valid - 1, min(K, n_valid)).astype(int)
            else:
                gop_indices = np.array([], dtype=int)
            selected_set = set(gop_indices.tolist())
            scored_all = [
                SelectedGOP(gop=g, visual_score=0, audio_score=0,
                          combined_score=0, selected=(i in selected_set))
                for i, g in enumerate(valid_gops)
            ]
            t0 = time.perf_counter()
            decode_stats: Dict[str, Any] = {}
            frames_pil, decode_ms = decode_i_frames(
                video_path, scored_all, stats=decode_stats)
            frame_pts = list(decode_stats.get("returned_pts", []))
            if max_frames > 0 and len(frames_pil) > max_frames:
                idx = np.linspace(
                    0, len(frames_pil) - 1, max_frames).astype(int)
                frames_pil = [frames_pil[j] for j in idx]
                frame_pts = [frame_pts[j] for j in idx]
            i_frame_decode_ms = decode_ms
            sel_gops = [valid_gops[i] for i in gop_indices]
            if sel_gops:
                audio_max_end = max(
                    g.end_time_sec or 0 for g in sel_gops)

        elif strategy == "iframe_codec":
            n_valid = len(valid_gops)

            def _zscore(arr):
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                s = arr.std()
                out = (arr - arr.mean()) / s if s > 1e-9 else np.zeros_like(arr)
                return np.clip(out, -3.0, 3.0)

            if n_valid > 0:
                raw_motion = np.array([
                    max(g.total_packet_size - g.i_frame_size, 0) / max(g.num_frames - 1, 1)
                    for g in valid_gops
                ], dtype=float)
                raw_spatial = np.array([
                    math.log(max(g.i_frame_size, 1))
                    for g in valid_gops
                ], dtype=float)
                raw_bitrate = np.array([
                    g.total_packet_size / max(float(g.duration_sec or 0.001), 0.001)
                    for g in valid_gops
                ], dtype=float)
                raw_novelty = np.zeros(n_valid, dtype=float)
                for ni in range(1, n_valid):
                    raw_novelty[ni] = abs(raw_motion[ni] - raw_motion[ni - 1])

                weights = codec_weights_for_question(
                    question_weight_mode=question_weight_mode,
                    question_type=question_type,
                    question=question,
                )
                scores = (
                    weights[0] * _zscore(raw_motion)
                    + weights[1] * _zscore(raw_spatial)
                    + weights[2] * _zscore(raw_bitrate)
                    + weights[3] * _zscore(raw_novelty)
                )
            else:
                weights = codec_weights_for_question(
                    question_weight_mode=question_weight_mode,
                    question_type=question_type,
                    question=question,
                )
                scores = np.array([], dtype=float)

            if n_valid == 0:
                gop_indices = np.array([], dtype=int)
            elif n_valid <= K:
                gop_indices = np.arange(n_valid, dtype=int)
            else:
                selected_indices = []
                remaining = set(range(n_valid))

                if K >= 2:
                    selected_indices.extend([0, n_valid - 1])
                    remaining.discard(0)
                    remaining.discard(n_valid - 1)

                target = K - len(selected_indices)
                times = np.array([float(g.start_time_sec or 0.0) for g in valid_gops], dtype=float)
                t_min, t_max = times.min(), times.max()

                if target > 0 and t_max > t_min:
                    bucket_edges = np.linspace(t_min, t_max + 1e-6, target + 1)
                    for b in range(target):
                        lo, hi = bucket_edges[b], bucket_edges[b + 1]
                        cands = sorted(i for i in remaining if lo <= times[i] < hi)
                        if cands:
                            best = max(cands, key=lambda i: (scores[i], -i))
                            selected_indices.append(best)
                            remaining.discard(best)

                if len(selected_indices) < K and remaining:
                    for idx in sorted(remaining, key=lambda i: (-scores[i], i)):
                        if len(selected_indices) >= K:
                            break
                        selected_indices.append(idx)

                gop_indices = np.array(sorted(selected_indices[:K]), dtype=int)

            selected_set = set(gop_indices.tolist())
            scored_all = [
                SelectedGOP(
                    gop=g,
                    visual_score=float(scores[i]) if len(scores) > 0 else 0.0,
                    audio_score=0,
                    combined_score=float(scores[i]) if len(scores) > 0 else 0.0,
                    selected=(i in selected_set),
                )
                for i, g in enumerate(valid_gops)
            ]
            decode_stats = {}
            frames_pil, decode_ms = decode_i_frames(
                video_path, scored_all, stats=decode_stats
            )
            frame_pts = list(decode_stats.get("returned_pts", []))
            if max_frames > 0 and len(frames_pil) > max_frames:
                idx = np.linspace(
                    0, len(frames_pil) - 1, max_frames).astype(int)
                frames_pil = [frames_pil[j] for j in idx]
                frame_pts = [frame_pts[j] for j in idx]
            i_frame_decode_ms = decode_ms
            selected_gops = len(gop_indices)
            keep_ratio_actual = (len(gop_indices) / n_valid if n_valid else 0)
            sel_gops = [valid_gops[i] for i in gop_indices]
            if sel_gops:
                audio_max_end = max(
                    g.end_time_sec or 0 for g in sel_gops)

        elif strategy in ("iframe_semantic", "iframe_semantic_safe"):
            try:
                from .semantic_selector import score_images
            except ImportError as error:
                raise NotImplementedError(
                    "Exploratory audio_energy / semantic_selector modules are archived and not part of the FasterOmni release pipeline."
                ) from error
            from PIL import Image
            # Candidate generation stays cheap and temporally covered. The
            # frozen MobileCLIP probe sees low-resolution previews; full Qwen
            # visual encoding is applied only to selected GOPs.
            n_valid = len(valid_gops)
            semantic_probe_ms = 0.0
            semantic_decode_ms = 0.0
            semantic_model_ms = 0.0
            semantic_load_ms = 0.0
            semantic_fallback = ""
            semantic_margin = 0.0
            semantic_candidate_gops = 0
            max_candidates = max(1, int(os.environ.get("SEMANTIC_MAX_CANDIDATES", "32")))

            if n_valid == 0:
                gop_indices = np.array([], dtype=int)
                frames_pil = []
                semantic_fallback = "no_valid_gop"
            elif n_valid <= K:
                gop_indices = np.arange(n_valid, dtype=int)
                probe_scored = [
                    SelectedGOP(gop=g, visual_score=0, audio_score=0,
                              combined_score=0, selected=True)
                    for g in valid_gops
                ]
                decode_stats = {}
                frames_pil, semantic_decode_ms = decode_i_frames(
                    video_path, probe_scored, stats=decode_stats)
                frame_pts = list(decode_stats.get("returned_pts", []))
                semantic_fallback = "all_valid"
            else:
                # Include exact uniform positions in the probe set, then add
                # a coarse temporal cover. The safe variant can return these
                # positions when semantic confidence is low.
                uniform_idx = np.linspace(0, n_valid - 1, min(K, n_valid)).astype(int)
                coarse_idx = np.linspace(0, n_valid - 1,
                                         min(max_candidates, n_valid)).astype(int)
                candidate_idx = sorted(set(uniform_idx.tolist()) | set(coarse_idx.tolist()))
                semantic_candidate_gops = len(candidate_idx)
                probe_set = set(candidate_idx)
                probe_scored = [
                    SelectedGOP(gop=g, visual_score=0, audio_score=0,
                              combined_score=0, selected=(i in probe_set))
                    for i, g in enumerate(valid_gops)
                ]
                decode_stats = {}
                probe_frames, semantic_decode_ms = decode_i_frames(
                    video_path, probe_scored, stats=decode_stats)
                idx_by_pts = {
                    int(g.i_frame_pts): idx
                    for idx, g in enumerate(valid_gops)
                    if g.i_frame_pts is not None
                }
                image_by_idx = {
                    idx_by_pts[int(pts)]: image
                    for pts, image in zip(
                        decode_stats.get("returned_pts", []), probe_frames
                    )
                    if int(pts) in idx_by_pts
                }
                if len(image_by_idx) < len(candidate_idx):
                    gop_indices = uniform_idx
                    frames_pil = [image_by_idx[i] for i in uniform_idx if i in image_by_idx]
                    semantic_fallback = "probe_decode_mismatch"
                else:
                    probe_size = max(32, int(os.environ.get("SEMANTIC_THUMB_SIZE", "112")))
                    probe_images = [
                        image_by_idx[i].convert("RGB").resize(
                            (probe_size, probe_size), Image.BILINEAR
                        )
                        for i in candidate_idx
                    ]
                    scores, semantic_model_ms, _, semantic_load_ms = score_images(
                        probe_images,
                        question,
                        batch_size=int(os.environ.get("SEMANTIC_BATCH_SIZE", "32")),
                    )
                    score_arr = np.asarray(scores, dtype=float)
                    if score_arr.size:
                        top_n = min(K, score_arr.size)
                        ordered = np.sort(score_arr)[::-1]
                        top_mean = float(np.mean(ordered[:top_n]))
                        rest = ordered[top_n:]
                        rest_mean = float(np.mean(rest)) if rest.size else float(np.mean(ordered))
                        semantic_margin = float(
                            (top_mean - rest_mean) / (float(np.std(score_arr)) + 1e-6)
                        )
                    safe_threshold = float(os.environ.get("SEMANTIC_SAFE_MARGIN", "0.35"))
                    use_uniform = (
                        strategy == "iframe_semantic_safe"
                        and semantic_margin < safe_threshold
                    )
                    if use_uniform:
                        gop_indices = uniform_idx
                        semantic_fallback = "low_margin"
                    else:
                        score_by_idx = {
                            idx: float(score)
                            for idx, score in zip(candidate_idx, scores)
                        }
                        selected_indices = []
                        remaining = set(candidate_idx)
                        if K >= 2:
                            selected_indices.extend([0, n_valid - 1])
                            remaining.discard(0)
                            remaining.discard(n_valid - 1)
                        target = K - len(selected_indices)
                        times = np.array([
                            float(g.start_time_sec or 0.0) for g in valid_gops
                        ], dtype=float)
                        t_min, t_max = times.min(), times.max()
                        if target > 0 and t_max > t_min:
                            edges = np.linspace(t_min, t_max + 1e-6, target + 1)
                            for b in range(target):
                                lo, hi = edges[b], edges[b + 1]
                                cands = [
                                    i for i in remaining
                                    if lo <= times[i] < hi and i in score_by_idx
                                ]
                                if cands:
                                    best = max(cands, key=lambda i: (score_by_idx[i], -i))
                                    selected_indices.append(best)
                                    remaining.discard(best)
                        if len(selected_indices) < K:
                            for idx in sorted(
                                remaining,
                                key=lambda i: (-score_by_idx.get(i, -1e9), i),
                            ):
                                if len(selected_indices) >= K:
                                    break
                                selected_indices.append(idx)
                        gop_indices = np.asarray(sorted(selected_indices[:K]), dtype=int)
                    frames_pil = [image_by_idx[i] for i in gop_indices]
                    frame_pts = [
                        int(valid_gops[int(i)].i_frame_pts)
                        for i in gop_indices
                    ]

            selected_set = set(int(i) for i in np.asarray(gop_indices).tolist())
            scored_all = [
                SelectedGOP(
                    gop=g,
                    visual_score=0,
                    audio_score=0,
                    combined_score=0,
                    selected=(i in selected_set),
                )
                for i, g in enumerate(valid_gops)
            ]
            # If the probe failed, decode the exact fallback set now.
            if len(frames_pil) < len(selected_set):
                fallback_stats: Dict[str, Any] = {}
                frames_pil, fallback_decode_ms = decode_i_frames(
                    video_path, scored_all, stats=fallback_stats
                )
                frame_pts = list(fallback_stats.get("returned_pts", []))
                semantic_decode_ms += fallback_decode_ms
            elif frame_pts is None:
                frame_pts = [
                    int(valid_gops[int(i)].i_frame_pts)
                    for i in gop_indices
                    if valid_gops[int(i)].i_frame_pts is not None
                ]
            i_frame_decode_ms = semantic_decode_ms
            semantic_probe_ms = semantic_model_ms
            selected_gops = len(gop_indices)
            keep_ratio_actual = (len(gop_indices) / n_valid if n_valid else 0)
            sel_gops = [valid_gops[i] for i in gop_indices]
            if sel_gops:
                audio_max_end = max(g.end_time_sec or 0 for g in sel_gops)

        elif strategy in ("uniform", "random"):
            t0 = time.perf_counter()
            info = _ffprobe_info(video_path)
            total = info["total_frames"]
            if strategy == "uniform":
                frame_indices = np.linspace(
                    0, total - 1, K).astype(int).tolist()
            else:
                rng = np.random.RandomState(seed)
                frame_indices = sorted(
                    rng.choice(
                        total, size=min(K, total), replace=False
                    ).tolist()
                )
            frames_pil = _extract_frames_ffmpeg(
                video_path, frame_indices,
                info["width"], info["height"])
            # ffmpeg emits selected frames in ascending source order.
            frame_indices = frame_indices[:len(frames_pil)]
            i_frame_decode_ms = (time.perf_counter() - t0) * 1000
        else:
            raise ValueError(f"Unknown naive strategy: {strategy}")

        num_frames_input = len(frames_pil)
        metadata = {
            "gop_parse_ms": gop_parse_ms,
            "audio_extract_ms": 0.0,
            "i_frame_decode_ms": i_frame_decode_ms,
            "total_gops": total_gops,
            "selected_gops": selected_gops,
            "total_frames": total_frames,
            "keep_ratio_actual": keep_ratio_actual,
            "kr_requested": keep_ratio,
            "kr_adaptive": kr_adaptive,
            "adaptive_triggered": kr_adaptive < keep_ratio,
            "gop_filter_mode": gop_filter_mode,
            "min_gop_frames": min_gop_frames,
            "min_frames": min_frames,
            "adaptive_min_gop": effective_min_gop if gop_filter_mode == "adaptive" else 0,
            "effective_min_gop": effective_min_gop,
            "question_weight_mode": question_weight_mode,
            "question_type": question_type,
            "codec_weights": list(weights) if strategy == "iframe_codec" else list(_DEFAULT_CODEC_WEIGHTS),
            "semantic_probe_ms": float(locals().get("semantic_probe_ms", 0.0)),
            "semantic_decode_ms": float(locals().get("semantic_decode_ms", 0.0)),
            "semantic_model_ms": float(locals().get("semantic_model_ms", 0.0)),
            "semantic_load_ms": float(locals().get("semantic_load_ms", 0.0)),
            "semantic_candidate_gops": int(locals().get("semantic_candidate_gops", 0)),
            "semantic_score_margin": float(locals().get("semantic_margin", 0.0)),
            "semantic_fallback": str(locals().get("semantic_fallback", "")),
            "frame_indices": list(frame_indices) if frame_indices is not None else None,
            "frame_pts": list(frame_pts) if frame_pts is not None else None,
            "decoder_stats": copy.deepcopy(decode_stats),
        }
        if not frames_pil:
            preprocess_ms = gop_parse_ms + i_frame_decode_ms
            return SelectedFrames(
                conversation=[],
                videos=[],
                audio=None,
                use_audio_in_video=(not skip_audio),
                num_frames_input=num_frames_input,
                preprocess_ms=preprocess_ms,
                metadata={**metadata, "selection_error": "No frames extracted"},
                video_path=video_path,
                max_frames=max_frames,
                keep_ratio=keep_ratio,
                selection_strategy=strategy,
                frame_indices=frame_indices,
                frame_pts=frame_pts,
            )

        # 当只有 1 个有效 GOP 时，音频与 1 帧视频在 processor 中可能无法对齐
        # 自动跳过音频，避免 Qwen2.5-Omni processor 的 StopIteration
        if len(valid_gops) <= 1:
            skip_audio = True

        metadata["audio_intentionally_skipped"] = bool(skip_audio)
        metadata["audio_sample_rate"] = 16000

        # === Step 3: 音频提取 ===
        t0 = time.perf_counter()
        audio_waveform, sr = extract_audio_from_video(
            video_path, sr=16000)
        audio_extract_ms = (time.perf_counter() - t0) * 1000

        if (audio_waveform is not None and not skip_audio
                and audio_max_end is not None):
            max_samples = int((audio_max_end + 1.0) * sr)
            if len(audio_waveform) > max_samples:
                audio_waveform = audio_waveform[:max_samples]

        preprocess_ms = (gop_parse_ms
                         + audio_extract_ms
                         + i_frame_decode_ms
                         + float(metadata.get("semantic_probe_ms", 0.0)))
        metadata["audio_extract_ms"] = audio_extract_ms

        # === Step 4: 构造模型输入（与 sparse 路径一致）===
        t0 = time.perf_counter()
        video_tensor = self._frames_to_video_tensor(frames_pil)

        video_ele = {"type": "video", "video": str(video_path)}
        conversation = [{"role": "user", "content": [
            video_ele, {"type": "text", "text": question}]}]

        audio_arg = (None if skip_audio
                     else ([audio_waveform]
                           if audio_waveform is not None else None))
        audio_start_ms, audio_end_ms = _audio_span_ms(
            audio_waveform if audio_arg is not None else None, sr
        )
        tokenize_overhead_ms = (time.perf_counter() - t0) * 1000

        prepared = SelectedFrames(
            conversation=conversation,
            videos=[video_tensor],
            audio=audio_arg,
            use_audio_in_video=bool(audio_arg),
            num_frames_input=num_frames_input,
            preprocess_ms=preprocess_ms,
            tokenize_overhead_ms=tokenize_overhead_ms,
            metadata=metadata,
            video_path=video_path,
            max_frames=max_frames,
            keep_ratio=keep_ratio,
            selection_strategy=strategy,
            frame_indices=frame_indices,
            frame_pts=frame_pts,
            audio_start_ms=audio_start_ms,
            audio_end_ms=audio_end_ms,
        )
        policy = dict(mode=strategy, keep_ratio=keep_ratio, max_frames=max_frames, seed=seed,
                      skip_audio=bool(skip_audio), gop_filter_mode=gop_filter_mode,
                      min_gop_frames=min_gop_frames, min_frames=min_frames,
                      question_weight_mode=question_weight_mode, question_type=question_type)
        if n_floor > 0:
            policy["n_floor"] = int(n_floor)
        return self._finalize_prepared(prepared, policy)

    def _select_text_only(self, video_path: str, question: str) -> SelectedFrames:
        """text_only: 1 黑帧 + 无音频 → 测量语言先验下界"""
        from PIL import Image
        # 1. 创建 1 个 640×480 纯黑帧
        black_frame = Image.new("RGB", (640, 480), (0, 0, 0))
        video_tensor = self._frames_to_video_tensor([black_frame])

        # 2. 构造 conversation（需要 video 元素让模板格式正确）
        video_ele = {"type": "video", "video": str(video_path)}
        conversation = [{"role": "user", "content": [video_ele, {"type": "text", "text": question}]}]

        return SelectedFrames(
            conversation=conversation,
            videos=[video_tensor],
            audio=None,
            use_audio_in_video=False,
            num_frames_input=1,
            preprocess_ms=0.0,
        )

    def _select_audio_only(self, video_path: str, question: str) -> SelectedFrames:
        """audio_only: 1 黑帧 + 真实音频 → 测量音频贡献"""
        from PIL import Image
        # 1. 创建 1 个 640×480 纯黑帧
        black_frame = Image.new("RGB", (640, 480), (0, 0, 0))
        video_tensor = self._frames_to_video_tensor([black_frame])

        # 2. 提取真实音频（完整，不截断，与 baseline 一致）
        t0 = time.perf_counter()
        audio_waveform, sr = extract_audio_from_video(video_path, sr=16000)
        audio_extract_ms = (time.perf_counter() - t0) * 1000
        audio_arg = [audio_waveform] if audio_waveform is not None else None

        # 3. 构造 conversation
        video_ele = {"type": "video", "video": str(video_path)}
        conversation = [{"role": "user", "content": [video_ele, {"type": "text", "text": question}]}]

        return SelectedFrames(
            conversation=conversation,
            videos=[video_tensor],
            audio=audio_arg,
            use_audio_in_video=True,
            num_frames_input=1,
            preprocess_ms=audio_extract_ms,
            metadata={"audio_extract_ms": audio_extract_ms},
        )

    def _select_video_only(self, video_path: str, question: str, max_frames: int = 0) -> SelectedFrames:
        """Real video without audio, using the same explicit timestamp reader."""
        return self._select_baseline(video_path, question, max_frames=max_frames, skip_audio=True)

    def _execute_prepared(self, video_path, question, selector, select_kwargs, *, result_mode,
                          token_module=None, max_new_tokens=256, vtw_layers=None,
                          visual_keep_ratio=None, audio_keep_ratio=None, prune_layer=-1,
                          score_mode="last_token", score_k=8, exit_layer=-1,
                          skip_layers=None, prefetch_handle=None):
        # Weight loading has its own startup measurement, as in historical
        # pipeline entry points. Per-request timing begins before preparation.
        self.load_model()
        started = time.perf_counter()
        result = PipelineResult(mode=result_mode, video_path=video_path, question=question)
        try:
            prepared = self._prefetch_buffer.get(video_path, selector, select_kwargs)
            result = self.consume_prepared(
                prepared, question, token_module=token_module, max_new_tokens=max_new_tokens,
                vtw_layers=vtw_layers, visual_keep_ratio=visual_keep_ratio,
                audio_keep_ratio=audio_keep_ratio, prune_layer=prune_layer,
                score_mode=score_mode, score_k=score_k, exit_layer=exit_layer, skip_layers=skip_layers)
            result.mode = result_mode
        except torch.cuda.OutOfMemoryError:
            result.error = "OOM"
            self._clear_gpu()
        except Exception as error:
            result.error = str(error) or repr(error)
        finally:
            if prefetch_handle is not None:
                self._prefetch_buffer.release(prefetch_handle)
        result.total_ms = (time.perf_counter() - started) * 1000
        return result

    def run_baseline(self, video_path, question, max_new_tokens=256, max_frames=0,
                     prune_layer=-1, prune_keep_ratio=None, score_mode="last_token", score_k=8,
                     *, token_module="none", vtw_layers=None, visual_keep_ratio=None,
                     audio_keep_ratio=None, skip_audio=False, prefetch_handle=None):
        """Canonical no-input/no-token optimization; explicit modules reproduce comparisons."""
        return self._execute_prepared(video_path, question, self._select_baseline,
            dict(video_path=video_path, question=question, max_frames=max_frames, skip_audio=skip_audio),
            result_mode="baseline", token_module=token_module, max_new_tokens=max_new_tokens,
            vtw_layers=vtw_layers,
            visual_keep_ratio=visual_keep_ratio if visual_keep_ratio is not None else prune_keep_ratio,
            audio_keep_ratio=audio_keep_ratio, prune_layer=prune_layer,
            score_mode=score_mode, score_k=score_k, prefetch_handle=prefetch_handle)

    @deprecated('Legacy sparse mode is kept only for comparison experiments. Prefer run_naive(strategy="iframe_uniform").')
    def run_sparse(
        self,
        video_path: str,
        question: str,
        max_new_tokens: int = 256,
        alpha: float = 0.5,
        keep_ratio: float = 0.5,
        variance_threshold: float = 0.05,
        min_gop_frames: int = 10,
        skip_audio: bool = False,
        max_frames: int = 32,
        max_audio_sec: float = 0,
        min_frames: int = 8,
    ) -> PipelineResult:
        """
        Deprecated: legacy sparse mode is kept only for comparison experiments.

        人话就是：这条 AV-LRM 稀疏路径先别删，方便复现实验；
        真正推荐走的主路是 `run_naive(strategy="iframe_uniform")`。

        稀疏化推理：GOP 解析 → AV-LRM 打分 → I 帧解码 → 推理。
        只将选中 GOP 的 I 帧送入模型，大幅减少 visual token。
        """
        self.load_model()
        result = PipelineResult(mode="sparse", video_path=video_path, question=question)
        t_start = time.perf_counter()

        try:
            select_kwargs = dict(
                video_path=video_path,
                question=question,
                alpha=alpha,
                keep_ratio=keep_ratio,
                variance_threshold=variance_threshold,
                min_gop_frames=min_gop_frames,
                skip_audio=skip_audio,
                max_frames=max_frames,
                max_audio_sec=max_audio_sec,
                min_frames=min_frames,
            )
            selected = self._prefetch_buffer.get(
                video_path, self._select_sparse, select_kwargs)

            result.gop_parse_ms = float(selected.metadata.get("gop_parse_ms", 0.0))
            result.audio_extract_ms = float(selected.metadata.get("audio_extract_ms", 0.0))
            result.scoring_ms = float(selected.metadata.get("scoring_ms", 0.0))
            result.i_frame_decode_ms = float(selected.metadata.get("i_frame_decode_ms", 0.0))
            result.total_frames = int(selected.metadata.get("total_frames", 0))
            result.total_gops = int(selected.metadata.get("total_gops", 0))
            result.selected_gops = int(selected.metadata.get("selected_gops", 0))
            result.adaptive_min_gop = int(selected.metadata.get("adaptive_min_gop", 0))
            result.min_frames = int(selected.metadata.get("min_frames", 0))
            result.keep_ratio_actual = float(selected.metadata.get("keep_ratio_actual", 0.0))
            result.kr_requested = float(selected.metadata.get("kr_requested", 0.0))
            result.kr_adaptive = float(selected.metadata.get("kr_adaptive", 0.0))
            result.selection_strategy = str(selected.metadata.get("selection_strategy", ""))
            result.score_variance = float(selected.metadata.get("score_variance", 0.0))
            result.preprocess_ms = selected.preprocess_ms
            result.num_frames_input = selected.num_frames_input

            if "selection_error" in selected.metadata:
                result.error = str(selected.metadata["selection_error"])
                result.total_ms = (time.perf_counter() - t_start) * 1000
                return result

            self._run_inference(selected, result, max_new_tokens=max_new_tokens)

        except torch.cuda.OutOfMemoryError:
            result.error = "OOM"
            self._clear_gpu()
        except Exception as e:
            result.error = repr(e) if not str(e) else str(e)
            import traceback
            traceback.print_exc()

        result.total_ms = (time.perf_counter() - t_start) * 1000
        self._clear_gpu()
        return result

    def run_naive(self, video_path, question, strategy="uniform", max_new_tokens=256,
                  keep_ratio=0.5, max_frames=32, seed=42, skip_audio=False,
                  gop_filter_mode="fixed", min_gop_frames=10, min_frames=8,
                  question_weight_mode="fixed", question_type="", prune_layer=-1,
                  prune_keep_ratio=None, score_mode="last_token", score_k=8,
                  exit_layer=-1, skip_layers=None, *, token_module=None, vtw_layers=None,
                  visual_keep_ratio=None, audio_keep_ratio=None, prefetch_handle=None, n_floor: int = 0):
        """Keep existing selectors with one explicit request token policy."""
        kwargs = dict(video_path=video_path, question=question, strategy=strategy,
                      keep_ratio=keep_ratio, max_frames=max_frames, seed=seed, skip_audio=skip_audio,
                      gop_filter_mode=gop_filter_mode, min_gop_frames=min_gop_frames, min_frames=min_frames,
                      question_weight_mode=question_weight_mode, question_type=question_type, n_floor=n_floor)
        return self._execute_prepared(video_path, question, self._select_naive, kwargs,
            result_mode=f"naive_{strategy}", token_module=token_module, max_new_tokens=max_new_tokens,
            vtw_layers=vtw_layers,
            visual_keep_ratio=visual_keep_ratio if visual_keep_ratio is not None else prune_keep_ratio,
            audio_keep_ratio=audio_keep_ratio, prune_layer=prune_layer, score_mode=score_mode,
            score_k=score_k, exit_layer=exit_layer, skip_layers=skip_layers, prefetch_handle=prefetch_handle)

    def run_iframe_gated(self, video_path, question, n_min=4, strategy="iframe_uniform",
                         max_new_tokens=256, keep_ratio=0.5, max_frames=32, seed=42,
                         prune_layer=-1, prune_keep_ratio=None, score_mode="last_token", score_k=8,
                         gop_filter_mode="fixed", min_gop_frames=10, min_frames=8,
                         question_weight_mode="fixed", question_type="", *, token_module=None,
                         vtw_layers=None, visual_keep_ratio=None, audio_keep_ratio=None,
                         skip_audio=False, prefetch_handle=None, n_floor: int = 24):
        """Both gate routes consume the same prepared/cache/prefetch interface."""
        kwargs = dict(video_path=video_path, question=question, n_min=n_min, strategy=strategy,
                      keep_ratio=keep_ratio, max_frames=max_frames, seed=seed, skip_audio=skip_audio,
                      gop_filter_mode=gop_filter_mode, min_gop_frames=min_gop_frames, min_frames=min_frames,
                      question_weight_mode=question_weight_mode, question_type=question_type, n_floor=n_floor)
        return self._execute_prepared(video_path, question, self._prepare_gated, kwargs,
            result_mode="iframe_gated", token_module=token_module, max_new_tokens=max_new_tokens,
            vtw_layers=vtw_layers,
            visual_keep_ratio=visual_keep_ratio if visual_keep_ratio is not None else prune_keep_ratio,
            audio_keep_ratio=audio_keep_ratio, prune_layer=prune_layer,
            score_mode=score_mode, score_k=score_k, prefetch_handle=prefetch_handle)

    def run_adaptive(
        self,
        video_path: str,
        question: str,
        keep_ratio: float = 0.5,
        alpha: float = 0.3,
        max_new_tokens: int = 256,
        max_frames: int = 32,
        min_frames: int = 8,
        variance_threshold: float = 0.05,
    ) -> PipelineResult:
        """
        [已归档] Content-Adaptive 单路径：AV-LRM 打分 → 方差门控(Top-K/均匀) → I 帧推理。

        内部调用已废弃的 run_sparse，保留用于复现实验。主方案请使用 run_naive(strategy="iframe_uniform")。

        所有视频都经过 AV-LRM 打分，由分数方差自动决定 Top-K 还是均匀选择：
        - σ² > variance_threshold → Top-K（信息集中，选分数最高的 K 个）
        - σ² ≤ variance_threshold → 均匀选择（信息均匀，等间距选 K 个）
        """
        result = self.run_sparse(
            video_path=video_path, question=question,
            keep_ratio=keep_ratio, alpha=alpha,
            max_frames=max_frames, min_frames=min_frames,
            max_new_tokens=max_new_tokens,
            variance_threshold=variance_threshold,
        )
        strategy = result.selection_strategy or "unknown"
        variance = result.score_variance
        result.mode = f"adaptive({strategy},var={variance:.4f})"
        return result

    def run_text_only(
        self,
        video_path: str,
        question: str,
        max_new_tokens: int = 256,
    ) -> PipelineResult:
        self.load_model()
        result = PipelineResult(mode="text_only", video_path=video_path, question=question)
        t_start = time.perf_counter()

        try:
            selected = self._select_text_only(video_path, question)
            result.preprocess_ms = selected.preprocess_ms
            result.num_frames_input = selected.num_frames_input
            self._run_inference(selected, result, max_new_tokens=max_new_tokens)

        except torch.cuda.OutOfMemoryError:
            result.error = "OOM"
            self._clear_gpu()
        except Exception as e:
            result.error = str(e)

        result.total_ms = (time.perf_counter() - t_start) * 1000
        self._clear_gpu()
        return result

    def run_audio_only(
        self,
        video_path: str,
        question: str,
        max_new_tokens: int = 256,
    ) -> PipelineResult:
        self.load_model()
        result = PipelineResult(mode="audio_only", video_path=video_path, question=question)
        t_start = time.perf_counter()

        try:
            selected = self._select_audio_only(video_path, question)
            result.audio_extract_ms = float(selected.metadata.get("audio_extract_ms", 0.0))
            result.preprocess_ms = selected.preprocess_ms
            result.num_frames_input = selected.num_frames_input
            self._run_inference(selected, result, max_new_tokens=max_new_tokens)

        except torch.cuda.OutOfMemoryError:
            result.error = "OOM"
            self._clear_gpu()
        except Exception as e:
            result.error = str(e)

        result.total_ms = (time.perf_counter() - t_start) * 1000
        self._clear_gpu()
        return result

    def run_video_only(
        self,
        video_path: str,
        question: str,
        max_new_tokens: int = 256,
        max_frames: int = 0,
    ) -> PipelineResult:
        self.load_model()
        result = PipelineResult(mode="video_only", video_path=video_path, question=question)
        t_start = time.perf_counter()

        try:
            selected = self._select_video_only(video_path, question, max_frames=max_frames)
            result.preprocess_ms = selected.preprocess_ms
            result.num_frames_input = selected.num_frames_input
            self._run_inference(selected, result, max_new_tokens=max_new_tokens)

        except torch.cuda.OutOfMemoryError:
            result.error = "OOM"
            self._clear_gpu()
        except Exception as e:
            result.error = str(e)

        result.total_ms = (time.perf_counter() - t_start) * 1000
        self._clear_gpu()
        return result


def print_result(r: PipelineResult) -> None:
    """打印推理结果摘要"""
    print(f"\n{'='*70}")
    print(f"Mode: {r.mode} | Video: {os.path.basename(r.video_path)}")
    if r.error:
        print(f"ERROR: {r.error}")
        return

    print(f"Question: {r.question[:80]}...")
    print(f"Answer: {r.output_text[:200]}")
    print(f"\n--- Timing (ms) ---")
    print(f"  Preprocess:     {r.preprocess_ms:>8.1f}")
    if r.mode == "sparse":
        print(f"    GOP parse:    {r.gop_parse_ms:>8.1f}")
        print(f"    Audio+Score:  {r.audio_extract_ms + r.scoring_ms:>8.1f}")
        print(f"    I-frame dec:  {r.i_frame_decode_ms:>8.1f}")
    print(f"  Tokenize:       {r.tokenize_ms:>8.1f}")
    print(f"  Audio feature:  {r.audio_feature_ms:>8.1f}")
    print(f"  Generate:       {r.generate_ms:>8.1f}")
    print(f"  Total:          {r.total_ms:>8.1f}")

    print(f"\n--- Tokens ---")
    print(f"  Visual: {r.visual_tokens} | Audio: {r.audio_tokens} | Total: {r.total_tokens}")
    if r.pruned_vis_tokens or r.kept_vis_tokens:
        print(f"  Pruned visual: {r.pruned_vis_tokens} | Kept visual: {r.kept_vis_tokens} | Prune: {r.prune_ms:.1f}ms")
    print(f"  Frames input: {r.num_frames_input}")

    if r.mode == "sparse":
        print(f"\n--- Sparsification ---")
        print(f"  GOPs: {r.selected_gops}/{r.total_gops} | "
              f"Keep ratio: {r.keep_ratio_actual:.1%}")
