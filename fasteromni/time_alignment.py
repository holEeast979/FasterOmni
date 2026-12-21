from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
import functools
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .media_runtime import configure_media_runtime


class AlignmentError(RuntimeError):
    pass


@dataclass(frozen=True)
class MediaTimeline:
    frame_times_sec: tuple[float, ...]
    video_duration_sec: float
    common_origin_sec: float = 0.0
    audio_start_sec: float | None = None
    audio_end_sec: float | None = None
    temporal_patch_size: int = 2
    position_ids_per_second: int = 25
    seconds_per_chunk: float = 2.0
    source: str = "explicit_pts"

    def validate(self):
        if not self.frame_times_sec or any(not math.isfinite(value) for value in self.frame_times_sec):
            raise AlignmentError("A finite nonempty actual-frame timeline is required")
        if any(current < previous for previous, current in zip(self.frame_times_sec, self.frame_times_sec[1:])):
            raise AlignmentError("Frame presentation times must be ordered")
        if self.temporal_patch_size != 2 or self.position_ids_per_second <= 0 or self.seconds_per_chunk <= 0:
            raise AlignmentError("Unsupported temporal patch/clock interface")
        if not math.isfinite(self.video_duration_sec) or self.video_duration_sec <= 0:
            raise AlignmentError("Real video duration must be positive")
        if (self.audio_start_sec is None) != (self.audio_end_sec is None):
            raise AlignmentError("Both audio endpoints are required")
        if self.audio_start_sec is not None and (not math.isfinite(self.audio_start_sec) or not math.isfinite(self.audio_end_sec) or self.audio_end_sec <= self.audio_start_sec):
            raise AlignmentError("Invalid actual audio span")

    @property
    def grid_times_sec(self):
        self.validate()
        padded = list(self.frame_times_sec)
        if len(padded) % 2:
            padded.append(padded[-1])
        return tuple(padded[::2])


def pts_to_seconds(points, time_base, common_origin_sec=0.0):
    scale = Fraction(time_base)
    return tuple(float(Fraction(int(point)) * scale) - float(common_origin_sec) for point in points)


def build_time_metadata(timeline, video_grid_thw, audio_token_count, spatial_merge_size=2):
    timeline.validate()
    if tuple(video_grid_thw.shape) != (1, 3):
        raise AlignmentError("Exactly one video grid is supported")
    temporal, height, width = [int(value) for value in video_grid_thw[0].tolist()]
    if temporal != len(timeline.grid_times_sec) or height % spatial_merge_size or width % spatial_merge_size:
        raise AlignmentError("Actual frame times and processor temporal/spatial grid disagree")
    if temporal < 1 or height < 1 or width < 1 or audio_token_count < 0:
        raise AlignmentError("Invalid grid or audio token count")
    if bool(audio_token_count) != (timeline.audio_start_sec is not None):
        raise AlignmentError("Actual audio placeholders and timeline presence differ")
    per_grid = (height // spatial_merge_size) * (width // spatial_merge_size)
    video_windows = [math.floor(value / timeline.seconds_per_chunk) for value in timeline.grid_times_sec]
    audio_times = [timeline.audio_start_sec + index / timeline.position_ids_per_second for index in range(audio_token_count)]
    audio_windows = [math.floor(value / timeline.seconds_per_chunk + 1e-10) for value in audio_times]
    groups = []
    video_cursor = audio_cursor = 0
    for window in sorted(set(video_windows + audio_windows)):
        video_start, audio_start = video_cursor, audio_cursor
        while video_cursor // per_grid < len(video_windows) and video_windows[video_cursor // per_grid] == window:
            video_cursor += per_grid
        while audio_cursor < len(audio_windows) and audio_windows[audio_cursor] == window:
            audio_cursor += 1
        groups.append(dict(window_index=window, start_seconds=window * timeline.seconds_per_chunk,
                           end_seconds=(window + 1) * timeline.seconds_per_chunk, visual_start=video_start,
                           visual_end=video_cursor, audio_start=audio_start, audio_end=audio_cursor))
    return dict(policy="actual_pts_patch_first_frame_v1", frame_times_sec=list(timeline.frame_times_sec),
                grid_times_sec=list(timeline.grid_times_sec), video_duration_sec=timeline.video_duration_sec,
                common_origin_sec=timeline.common_origin_sec, audio_start_sec=timeline.audio_start_sec,
                audio_end_sec=timeline.audio_end_sec, temporal_patch_size=timeline.temporal_patch_size,
                position_ids_per_second=timeline.position_ids_per_second, seconds_per_chunk=timeline.seconds_per_chunk,
                temporal_groups=groups, tokens_per_grid=per_grid, source=timeline.source,
                odd_last_frame_timestamp_duplicated=bool(len(timeline.frame_times_sec) % 2),
                audio_token_clock="audio_start + arange(N)/position_ids_per_second")


def align_encoded_inputs(inputs, config, timeline):
    ids = inputs["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or not bool(torch.all(inputs["attention_mask"] == 1)):
        raise AlignmentError("Alignment requires batch-one unpadded input")
    config = getattr(config, "thinker_config", config)
    if getattr(config, "position_id_per_seconds", timeline.position_ids_per_second) != timeline.position_ids_per_second or getattr(config, "seconds_per_chunk", timeline.seconds_per_chunk) != timeline.seconds_per_chunk:
        raise AlignmentError("Timeline clock differs from the native model config")
    values = ids[0]
    video_id, audio_id = int(config.video_token_id), int(config.audio_token_id)
    vision_start, vision_end = int(config.vision_start_token_id), int(config.vision_end_token_id)
    audio_start, audio_end = int(config.audio_start_token_id), int(config.audio_end_token_id)
    start_positions = (values == vision_start).nonzero(as_tuple=True)[0]
    end_positions = (values == vision_end).nonzero(as_tuple=True)[0]
    if start_positions.numel() != 1 or end_positions.numel() != 1:
        raise AlignmentError("Exactly one native video block is required")
    start, end = int(start_positions[0]), int(end_positions[0])
    video_positions = (values == video_id).nonzero(as_tuple=True)[0]
    audio_positions = (values == audio_id).nonzero(as_tuple=True)[0]
    with_audio = bool(audio_positions.numel())
    metadata = build_time_metadata(timeline, inputs["video_grid_thw"], int(audio_positions.numel()), getattr(config.vision_config, "spatial_merge_size", 2))
    body_start, body_end = start + 1, end
    if with_audio:
        if int(values[start + 1]) != audio_start or int(values[end - 1]) != audio_end:
            raise AlignmentError("Unknown interleaved video/audio boundary layout")
        body_start, body_end = start + 2, end - 1
    body = values[body_start:body_end]
    if not bool(torch.all((body == video_id) | (body == audio_id))):
        raise AlignmentError("Protected text/boundaries occur inside the video feature block")
    if video_positions.numel() != len(metadata["grid_times_sec"]) * metadata["tokens_per_grid"]:
        raise AlignmentError("Visual feature count differs from the actual temporal grid")
    if video_positions.numel() + audio_positions.numel() != body_end - body_start:
        raise AlignmentError("Additional modality blocks are unsupported")
    grid = inputs["video_grid_thw"][0]
    merge = getattr(config.vision_config, "spatial_merge_size", 2)
    height, width = int(grid[1]) // merge, int(grid[2]) // merge
    base = start + 1
    rate = timeline.position_ids_per_second
    temporal = torch.tensor([math.floor(value * rate + 1e-8) for value in timeline.grid_times_sec], dtype=torch.long, device=ids.device)
    video_coords = torch.stack([temporal.repeat_interleave(height * width),
                                torch.arange(height, device=ids.device).repeat_interleave(width).repeat(len(temporal)),
                                torch.arange(width, device=ids.device).repeat(height).repeat(len(temporal))]) + base
    audio_ticks = math.floor(timeline.audio_start_sec * rate + 1e-8) if with_audio else 0
    audio_coords = (torch.arange(audio_positions.numel(), device=ids.device) + audio_ticks + base).unsqueeze(0).expand(3, -1)
    order = [torch.arange(body_start, device=ids.device)]
    chunks = []
    for group in metadata["temporal_groups"]:
        for modality_positions, coords, prefix in ((video_positions, video_coords, "visual"), (audio_positions, audio_coords, "audio")):
            first, last = group[f"{prefix}_start"], group[f"{prefix}_end"]
            if first != last:
                order.append(modality_positions[first:last])
                chunks.append(coords[:, first:last])
    order.append(torch.arange(body_end, ids.shape[1], device=ids.device))
    permutation = torch.cat(order).long()
    if permutation.numel() != ids.shape[1] or torch.unique(permutation).numel() != ids.shape[1]:
        raise AlignmentError("Aligned token permutation must preserve the complete sequence")
    prefix = torch.arange(start, device=ids.device).unsqueeze(0).expand(3, -1)
    bos = torch.full((3, 2 if with_audio else 1), start, dtype=torch.long, device=ids.device)
    # Native Qwen puts the closing boundary after the last emitted modality
    # chunk. Generation uses the global maximum through delta below.
    eos_start = int(chunks[-1].max()) + 1
    eos = torch.full((3, 2 if with_audio else 1), eos_start, dtype=torch.long, device=ids.device)
    suffix_count = ids.shape[1] - end - 1
    suffix = (torch.arange(suffix_count, device=ids.device) + eos_start + 1).unsqueeze(0).expand(3, -1)
    positions = torch.cat([prefix, bos, *chunks, eos, suffix], dim=1).unsqueeze(1)
    if positions.shape != (3, 1, ids.shape[1]):
        raise AlignmentError("Aligned mRoPE coordinates have an unexpected shape")
    inputs["input_ids"] = ids.index_select(1, permutation)
    delta = (positions.max() + 1 - ids.shape[1]).reshape(1, 1)
    metadata["position_hash"] = hashlib.sha256(positions.detach().cpu().numpy().tobytes()).hexdigest()
    metadata["sequence_permutation"] = permutation.detach().cpu().tolist()
    metadata["position_ids_shape"] = list(positions.shape)
    return inputs, positions, delta, metadata


def tensor_hash(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu().contiguous().numpy()
    array = np.ascontiguousarray(value)
    return hashlib.sha256(str((array.shape, array.dtype)).encode() + array.tobytes()).hexdigest()


def probe_media(path, cache):
    identity = str(Path(path).resolve())
    stat = Path(identity).stat()
    cache_key = (identity, stat.st_size, stat.st_mtime_ns)
    if cache_key in cache:
        return cache[cache_key]
    import av
    configure_media_runtime()
    with av.open(identity) as container:
        video = container.streams.video[0]
        video_frame = next(container.decode(video), None)
        if video_frame is None or video_frame.pts is None:
            raise AlignmentError("First decoded video frame has no presentation timestamp")
        video_first = float(video_frame.pts * video_frame.time_base)
        video_base = Fraction(video.time_base)
        duration = float(video.duration * video.time_base) if video.duration is not None else float(container.duration / av.time_base)
        if len(container.streams.audio) > 1:
            raise AlignmentError("Multiple original audio streams need an explicit extraction mapping")
    audio_first = None
    configure_media_runtime()
    with av.open(identity) as container:
        if container.streams.audio:
            audio_frame = next(container.decode(container.streams.audio[0]), None)
            if audio_frame is None or audio_frame.pts is None:
                raise AlignmentError("First decoded audio sample timestamp is unavailable")
            audio_first = float(audio_frame.pts * audio_frame.time_base)
    result = dict(video_first_sec=video_first, audio_first_sec=audio_first,
                  common_origin_sec=min(value for value in (video_first, audio_first) if value is not None),
                  video_time_base=(video_base.numerator, video_base.denominator), video_duration_sec=duration,
                  origin_source="first_decoded_video_and_audio_pts_after_decoder_priming")
    cache[cache_key] = result
    return result


def legal_uniform_frame_count(total_frames, max_frames=0, *, video_fps=None, sample_fps=2.0):
    """Cap actual reader frames before native temporal-patch padding.

    The verified qwen reader rounds linspace samples and uses FRAME_FACTOR=2.
    An odd 29-frame source under max32 therefore returns 28 actual frames.
    A one-frame source is explicit; the processor duplicates its last frame.
    """
    if total_frames < 1:
        raise AlignmentError("Reader returned no actual video frames")
    if max_frames < 0:
        raise ValueError("max_frames must be nonnegative")
    if total_frames == 1:
        return 1
    if max_frames:
        count = min(int(max_frames), int(total_frames))
    else:
        if video_fps is None or not math.isfinite(video_fps) or video_fps <= 0:
            raise AlignmentError("Default-rate sampling requires reader average fps")
        count = min(int(total_frames), 768, max(4, total_frames / video_fps * sample_fps))
    count = int(count) // 2 * 2
    if count < 2:
        raise AlignmentError("Uniform temporal sampling requires max_frames>=2")
    return count


def read_uniform_video(path, max_frames=0, *, media=None, backend="auto", reader_factory=None, exact_count=False):
    """Read pixels and actual reader timestamps together through public APIs.

    Sources: frozen qwen vision_process _read_video_decord/_torchvision,
    decord VideoReader.get_batch/get_frame_timestamp and torchvision
    read_video/read_video_timestamps. No global reader monkeypatch is used.
    """
    if backend not in {"auto", "decord", "torchvision"}:
        raise AlignmentError("Unverified native reader backend")
    if max_frames < 0:
        raise ValueError("max_frames must be nonnegative")
    if exact_count and max_frames < 1:
        raise ValueError("Exact uniform sampling requires a positive frame count")
    media = probe_media(path, {}) if media is None else media
    requested_backend = backend
    primary_error = None
    fallback_reason = None
    native = reader_factory
    if native is None and backend in {"auto", "decord"}:
        try:
            from decord import VideoReader
            native = VideoReader
        except ImportError as error:
            if backend == "decord":
                raise
            backend = "torchvision"
            fallback_reason = dict(backend="decord", stage="import", exception=type(error).__name__, message=str(error))
    if native is not None:
        configure_media_runtime()
        stage = "construct"
        try:
            reader = native(str(path))
            stage = "len"
            total = len(reader)
            stage = "get_avg_fps"
            fps_value = reader.get_avg_fps()
        except Exception as error:
            runtime_failure = isinstance(error, RuntimeError) or (type(error).__name__ == "DECORDError" and type(error).__module__.startswith("decord"))
            if requested_backend != "auto" or isinstance(error, AlignmentError) or not runtime_failure:
                raise
            primary_error = error
            fallback_reason = dict(backend="decord", stage=stage, exception=type(error).__name__, message=str(error))
            native = None
        if native is not None:
            # Output and argument checks stay outside decoder-runtime fallback.
            fps = float(fps_value)
            if not math.isfinite(fps) or fps <= 0:
                raise AlignmentError("Decord average fps must be positive and finite")
            count = min(total, max_frames) if exact_count else legal_uniform_frame_count(total, max_frames, video_fps=fps)
            indices = torch.linspace(0, total - 1, count).round().long().tolist()
            stage = "get_batch"
            try:
                batch = reader.get_batch(indices)
                stage = "get_frame_timestamp"
                stamps_value = reader.get_frame_timestamp(indices)
                stage = "get_first_frame_timestamp"
                first_value = reader.get_frame_timestamp([0])
            except Exception as error:
                runtime_failure = isinstance(error, RuntimeError) or (type(error).__name__ == "DECORDError" and type(error).__module__.startswith("decord"))
                if requested_backend != "auto" or isinstance(error, AlignmentError) or not runtime_failure:
                    raise
                primary_error = error
                fallback_reason = dict(backend="decord", stage=stage, exception=type(error).__name__, message=str(error))
                native = None
            if native is not None:
                array = batch.asnumpy() if hasattr(batch, "asnumpy") else np.asarray(batch)
                array = np.asarray(array)
                if array.ndim != 4 or array.shape[0] != len(indices) or array.shape[-1] != 3 or min(array.shape[1:3]) < 1:
                    raise AlignmentError("Decord decoded pixel array has an unexpected shape")
                if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
                    raise AlignmentError("Decord decoded pixels must be finite")
                stamps = np.asarray(stamps_value, dtype=np.float64)
                first_stamp = np.asarray(first_value, dtype=np.float64)
                if stamps.shape != (len(indices), 2) or first_stamp.shape != (1, 2):
                    raise AlignmentError("Decord actual timestamp array has an unexpected shape")
                if not np.isfinite(stamps).all() or not np.isfinite(first_stamp).all() or np.any(stamps[:, 1] < stamps[:, 0]) or np.any(np.diff(stamps[:, 0]) < 0):
                    raise AlignmentError("Decord actual timestamps must be finite and ordered")
                pixels = torch.from_numpy(np.array(array, copy=True)).permute(0, 3, 1, 2)
                absolute = stamps[:, 0] + float(media["video_first_sec"]) - float(first_stamp[0, 0])
                source = "actual_decord_reader_timestamps"
    if native is None:
        try:
            # The public Qwen video reader uses this runtime fallback. Its late
            # torchvision import can register a Python PyAV callback, so restore
            # the verified native C logging policy before entering either reader.
            from torchvision.io import read_video, read_video_timestamps
            configure_media_runtime()
            pixels_all, _, info = read_video(str(path), pts_unit="sec", output_format="TCHW")
            stamps, _ = read_video_timestamps(str(path), pts_unit="sec")
            if not torch.is_tensor(pixels_all) or pixels_all.ndim != 4 or pixels_all.shape[1] != 3 or min(pixels_all.shape[2:]) < 1 or pixels_all.device.type != "cpu":
                raise AlignmentError("Torchvision decoded pixels must be CPU TCHW with three channels")
            total, fps = int(pixels_all.shape[0]), float(info["video_fps"])
            stamps = np.asarray(stamps, dtype=np.float64)
            if stamps.shape != (total,):
                raise AlignmentError("Torchvision decoded pixels and timestamps have different frame counts")
            if not math.isfinite(fps) or fps <= 0 or not np.isfinite(stamps).all() or np.any(np.diff(stamps) < 0):
                raise AlignmentError("Torchvision actual timestamps/fps must be finite and ordered")
            if torch.is_floating_point(pixels_all) and not bool(torch.isfinite(pixels_all).all()):
                raise AlignmentError("Torchvision decoded pixels must be finite")
            count = min(total, max_frames) if exact_count else legal_uniform_frame_count(total, max_frames, video_fps=fps)
            indices = torch.linspace(0, total - 1, count).round().long().tolist()
            pixels = pixels_all.index_select(0, torch.tensor(indices, dtype=torch.long))
            absolute = stamps[np.asarray(indices, dtype=np.int64)]
            source = "actual_torchvision_reader_timestamps"
        except Exception as error:
            if primary_error is not None:
                raise error from primary_error
            raise
    times = tuple(float(value) - float(media["common_origin_sec"]) for value in absolute)
    if pixels.device.type != "cpu" or len(times) != int(pixels.shape[0]):
        raise AlignmentError("CPU preparation requires matching pixels and actual timestamps")
    if any(not math.isfinite(value) for value in times) or any(current < previous for previous, current in zip(times, times[1:])):
        raise AlignmentError("Actual reader timestamps must be finite and ordered")
    return pixels, dict(frame_indices=indices, frame_times_sec=times, reader_backend=source,
                        requested_reader_backend=requested_backend, actual_reader_backend="decord" if native is not None else "torchvision",
                        fallback_reason=fallback_reason,
                         total_reader_frames=total, reader_average_fps=fps,
                         decoder_returned_frames_observed=total if native is None else None,
                         decoder_work_count_scope="torchvision_read_video_output_frames" if native is None else "unknown_internal_decord_decode_work",
                         decoder_internal_work_frames=None,
                         timestamp_scan_entries=total if native is None else None,
                         timestamp_scan_decoder_work_frames=None,
                         temporal_padding_expected=bool(len(indices) % 2))


def timeline_for_selected(selected, media, *, position_ids_per_second=25, seconds_per_chunk=2.0):
    """Construct immutable CPU metadata from actual identities and waveform."""
    origin = float(media["common_origin_sec"])
    if selected.frame_pts is not None:
        times = pts_to_seconds(selected.frame_pts, Fraction(*media["video_time_base"]), origin)
        source = "auto_decoder_returned_pts_stream_time_base"
    elif selected.frame_times_sec is not None:
        times = tuple(float(value) for value in selected.frame_times_sec)
        source = selected.metadata.get("reader_backend", "explicit_actual_frame_times")
    elif selected.frame_indices is not None:
        # Historical ffmpeg uniform/random selectors supply true source IDs.
        # Timestamp lookup uses a native reader's presentation index, never fps.
        try:
            from decord import VideoReader
            configure_media_runtime()
            reader = VideoReader(str(selected.video_path))
            stamps = np.asarray(reader.get_frame_timestamp(selected.frame_indices))[:, 0]
            first = float(np.asarray(reader.get_frame_timestamp([0]))[0, 0])
            times = tuple(float(value) + float(media["video_first_sec"]) - first - origin for value in stamps)
            source = "actual_decord_index_timestamp_lookup"
        except ImportError:
            from torchvision.io import read_video_timestamps
            configure_media_runtime()
            stamps, _ = read_video_timestamps(str(selected.video_path), pts_unit="sec")
            times = tuple(float(stamps[index]) - origin for index in selected.frame_indices)
            source = "actual_torchvision_index_timestamp_lookup"
    else:
        raise AlignmentError("Prepared frames require actual PTS or reader timestamps")
    if len(times) != selected.num_frames_input:
        raise AlignmentError("Actual timestamp count and selected pixels differ")
    waveform = selected.audio[0] if selected.audio else None
    has_audio = waveform is not None and len(waveform) > 0
    source_has_audio = media["audio_first_sec"] is not None
    if source_has_audio and not has_audio and not selected.metadata.get("audio_intentionally_skipped", False):
        raise AlignmentError("Source audio stream exists but audio extraction returned no waveform")
    audio_start = audio_end = None
    if has_audio:
        if not source_has_audio:
            raise AlignmentError("Waveform has no source audio presentation origin")
        offset = float(selected.metadata.get("audio_extraction_offset_sec", 0.0))
        audio_start = float(media["audio_first_sec"]) + offset - origin
        audio_end = audio_start + len(waveform) / float(selected.metadata.get("audio_sample_rate", 16000))
    timeline = MediaTimeline(times, float(media["video_duration_sec"]), origin, audio_start, audio_end,
                             position_ids_per_second=position_ids_per_second, seconds_per_chunk=seconds_per_chunk,
                             source=source)
    timeline.validate()
    return timeline, has_audio, source_has_audio


def canonical_media_identity(selected, preparation_policy):
    """SHA identity for CPU media shared by input, encoder and auxiliary caches."""
    path = Path(selected.video_path).resolve()
    stat = path.stat()
    if selected.timeline is None:
        raise AlignmentError("Canonical media identity requires an explicit timeline")
    values = dict(path=str(path), file_size=stat.st_size, file_mtime_ns=stat.st_mtime_ns,
                  frame_indices=selected.frame_indices, frame_pts=selected.frame_pts,
                  timeline=vars(selected.timeline), selection_strategy=selected.selection_strategy,
                  preparation_policy=preparation_policy, audio_samples=len(selected.audio[0]) if selected.has_audio else 0,
                  audio_sample_rate=int(selected.metadata.get("audio_sample_rate", 16000)))
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def native_time_request(model, input_ids, positions, delta):
    """Request-local native mRoPE owner hook, restored for every exit path.

    Frozen HF5.3 prepare_inputs_for_generation clears position_ids. The native
    get_rope_index prefill hook supplies real coordinates once; subsequent
    dense cache slots and original-coordinate generation deltas stay distinct.
    """
    owner = getattr(model, "thinker", model)
    original = owner.get_rope_index
    had_instance_value = "get_rope_index" in vars(owner)
    previous_instance_value = vars(owner).get("get_rope_index")
    had_delta = hasattr(owner, "rope_deltas")
    previous_delta = getattr(owner, "rope_deltas", None)
    expected = input_ids.detach().cpu().clone()

    @functools.wraps(original)
    def rope(*args, **kwargs):
        arguments = inspect.signature(original).bind_partial(*args, **kwargs).arguments
        actual = arguments.get("input_ids")
        if actual is None or not torch.equal(actual.detach().cpu(), expected):
            raise AlignmentError("Native prefill IDs differ from the aligned processor sequence")
        return positions.to(actual.device), delta.to(actual.device)

    owner.get_rope_index = rope
    try:
        yield
    finally:
        if had_instance_value:
            owner.get_rope_index = previous_instance_value
        else:
            del owner.get_rope_index
        if had_delta:
            owner.rope_deltas = previous_delta
        elif hasattr(owner, "rope_deltas"):
            del owner.rope_deltas
