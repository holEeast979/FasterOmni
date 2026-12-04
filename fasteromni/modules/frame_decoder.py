"""
I 帧解码模块

使用 PyAV 只解码选中 GOP 的 I 帧（keyframe），跳过 P/B 帧。
输出格式兼容 Qwen2.5-Omni 的 processor 输入（PIL Image 列表）。

关键优化点：
- 只 seek + decode I 帧，不解码整个视频
- 返回 PIL Image 列表，可直接传入 fetch_video 的 list[Image] 分支
"""
from __future__ import annotations

import time
from typing import List, Optional, Tuple, TYPE_CHECKING

import av
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from .sparse import ScoredGOP


def _decode_sequential(video_path: str, selected_pts, stats: dict):
    """原实现：从头顺序解码，命中选中 keyframe 就留下。"""
    container = av.open(video_path)
    vs = container.streams.video[0]
    vs.thread_type = "AUTO"
    pairs = []
    n_dec = 0
    try:
        for frame in container.decode(vs):
            n_dec += 1
            if frame.key_frame and frame.pts in selected_pts:
                pairs.append((frame.pts, frame.to_image()))
                if len(pairs) >= len(selected_pts):
                    break
    finally:
        container.close()
        stats["decoded_frames"] = stats.get("decoded_frames", 0) + n_dec
        stats["sequential_emitted_frames"] = stats.get("sequential_emitted_frames", 0) + n_dec
    return pairs


def _decode_seek(video_path: str, selected_pts, stats: dict):
    """逐个 seek 到目标 I 帧。任一目标无法精确命中即抛错，由上层回退。"""
    container = av.open(video_path)
    vs = container.streams.video[0]
    vs.thread_type = "AUTO"
    pairs = []
    n_dec = 0
    try:
        for target in sorted(selected_pts):
            container.seek(target, stream=vs)
            hit = None
            for frame in container.decode(vs):
                n_dec += 1
                if frame.pts is None:
                    continue
                if frame.pts == target:
                    if not frame.key_frame:
                        raise RuntimeError("pts %s not a keyframe" % target)
                    hit = frame
                    break
                if frame.pts > target:
                    break
            if hit is None:
                raise RuntimeError("seek miss at pts %s" % target)
            pairs.append((target, hit.to_image()))
    finally:
        container.close()
        stats["decoded_frames"] = stats.get("decoded_frames", 0) + n_dec
        stats["seek_emitted_frames"] = stats.get("seek_emitted_frames", 0) + n_dec
    return pairs


def decode_i_frames(
    video_path: str,
    scored_gops: List[ScoredGOP],
    method: str = "auto",
    stats: Optional[dict] = None,
) -> Tuple[List[Image.Image], float]:
    """
    解码选中 GOP 的 I 帧。

    method="auto"（默认）先走 seek，只解目标帧；seek 失败或无法精确命中
    时自动回退到从头顺序解码，保证与旧实现结果一致。
    method="seek" / "sequential" 可强制指定，供等价性验证使用。

    stats 若传入 dict，会被填入 decoded_frames / method / fallback_reason 等，
    用于统计真实解码开销。
    """
    t0 = time.perf_counter()
    if stats is None:
        stats = {}
    selected_pts = {
        sg.gop.i_frame_pts for sg in scored_gops
        if sg.selected and sg.gop.i_frame_pts is not None
    }
    stats["requested_frames"] = len(selected_pts)
    stats["decoded_frames"] = 0
    stats["seek_emitted_frames"] = 0
    stats["sequential_emitted_frames"] = 0
    stats["decoder_internal_work_frames"] = None
    stats["counter_scope"] = "PyAV_video_frame_objects_emitted_including_failed_seek_and_fallback"
    stats["fallback_reason"] = None
    if not selected_pts:
        stats["method"] = "none"
        stats["returned_frames"] = 0
        stats["returned_pts"] = []
        stats["decode_ms"] = 0.0
        return [], 0.0

    pairs = None
    if method in ("auto", "seek"):
        try:
            pairs = _decode_seek(video_path, selected_pts, stats)
            stats["method"] = "seek"
        except Exception as exc:
            if method == "seek":
                raise
            stats["fallback_reason"] = "%s: %s" % (type(exc).__name__, exc)
            pairs = None
    if pairs is None:
        pairs = _decode_sequential(video_path, selected_pts, stats)
        stats["method"] = "sequential"

    pairs.sort(key=lambda p: p[0])
    frames = [img for _, img in pairs]
    stats["returned_frames"] = len(frames)
    # Keep the exact decoder-confirmed identities beside the returned PIL
    # images.  Callers may further subsample both lists together before the
    # identities are used in an encoder-cache key.
    stats["returned_pts"] = [int(pts) for pts, _ in pairs]
    decode_ms = (time.perf_counter() - t0) * 1000
    stats["decode_ms"] = decode_ms
    return frames, decode_ms


def decode_i_frames_seek(
    video_path: str,
    scored_gops: List[ScoredGOP],
) -> Tuple[List[Image.Image], float]:
    """
    使用 seek 方式解码 I 帧（适用于 GOP 数量少、视频很长的场景）。

    对于每个选中的 GOP，seek 到 I 帧位置再解码。
    当选中的 GOP 很少时，比遍历全部 packet 更快。

    Args:
        video_path: 视频文件路径
        scored_gops: 打分后的 GOP 列表

    Returns:
        (frames, decode_ms): PIL Image 列表 + 解码耗时
    """
    t0 = time.perf_counter()

    selected = [sg for sg in scored_gops if sg.selected]
    # 按时间排序
    selected.sort(key=lambda sg: sg.gop.start_time_sec or 0)

    if not selected:
        return [], 0.0

    frames: List[Image.Image] = []
    container = av.open(video_path)
    video_stream = container.streams.video[0]
    video_stream.thread_type = "AUTO"
    time_base = float(video_stream.time_base)

    for sg in selected:
        target_pts = sg.gop.i_frame_pts
        # Seek 到目标 pts 附近（backward seek 到最近的 keyframe）
        try:
            container.seek(target_pts, stream=video_stream)
            for frame in container.decode(video_stream):
                if frame.key_frame:
                    img = frame.to_image()
                    frames.append(img)
                    break
        except Exception:
            # Seek 失败时跳过
            continue

    container.close()

    decode_ms = (time.perf_counter() - t0) * 1000
    return frames, decode_ms


def frames_to_tensor(
    frames: List[Image.Image],
    target_height: Optional[int] = None,
    target_width: Optional[int] = None,
) -> "torch.Tensor":
    """
    将 PIL Image 列表转为 torch.Tensor (T, C, H, W)。

    如果指定了 target_height/target_width，会先 resize。
    否则保持原始尺寸（所有帧必须尺寸一致）。

    Args:
        frames: PIL Image 列表
        target_height: 目标高度
        target_width: 目标宽度

    Returns:
        torch.Tensor (T, C, H, W) float32, 值域 [0, 255]
    """
    import torch

    if not frames:
        return torch.empty(0, 3, 0, 0)

    tensors = []
    for img in frames:
        if target_height and target_width:
            img = img.resize((target_width, target_height), Image.BICUBIC)
        arr = np.array(img)  # (H, W, C)
        t = torch.from_numpy(arr).permute(2, 0, 1).float()  # (C, H, W)
        tensors.append(t)

    return torch.stack(tensors)  # (T, C, H, W)
