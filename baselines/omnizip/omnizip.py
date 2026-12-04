"""OmniZip core adapted to an explicit mask-based, batch-one plugin contract.

Algorithm source: KD-TAO/OmniZip, c5eab030b394967c7d1209307d102975dcee35c1,
omnizip/omnizip_core.py and the Qwen2.5-Omni audio-importance implementation.
Upstream license: Apache-2.0. Adaptation details are in SOURCES_PRELLM.md.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional

from fasteromni.token_plugins.common import CompressionResult, RequestContext, UnsupportedInterfaceError


@torch.no_grad()
def compute_audio_importance(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    pool_pairs: bool = True,
    head_chunk: int = 4,
    query_chunk: int = 512,
    max_attention_bytes: int = 512 * 1024 * 1024,
) -> torch.Tensor:
    """Average last-audio-layer key attention, then reproduce pair pooling.

Inputs use [heads, time, head_dim]. As in upstream, this importance pass
uses an unmasked QK attention distribution; it is separate from the actual
audio encoder attention, which can carry window masks.
"""
    if query_states.ndim != 3 or query_states.shape != key_states.shape:
        raise ValueError("Audio importance requires matching [heads, time, head_dim] Q/K")
    if not torch.is_floating_point(query_states) or query_states.dtype != key_states.dtype:
        raise ValueError("Audio Q/K must share a floating-point dtype")
    if query_states.device != key_states.device:
        raise ValueError("Audio Q/K devices differ")
    if head_chunk <= 0 or query_chunk <= 0 or max_attention_bytes <= 0:
        raise ValueError("Audio attention chunk sizes and memory cap must be positive")
    head_count, time_count, head_dim = query_states.shape
    if head_count == 0 or head_dim == 0:
        raise ValueError("Audio Q/K heads and head_dim must be nonzero")
    if not bool(torch.isfinite(query_states).all() and torch.isfinite(key_states).all()):
        raise ValueError("Audio Q/K must be finite")
    importance = torch.zeros(time_count, device=query_states.device)
    if time_count == 0:
        return importance
    attention_estimate = min(head_chunk, head_count) * min(query_chunk, time_count) * time_count * query_states.element_size() * 2
    if attention_estimate > max_attention_bytes:
        raise MemoryError(f"Audio importance attention chunk estimate {attention_estimate} bytes exceeds configured cap {max_attention_bytes} bytes")
    for head_start in range(0, head_count, head_chunk):
        queries = query_states[head_start : head_start + head_chunk]
        keys = key_states[head_start : head_start + head_chunk]
        for time_start in range(0, time_count, query_chunk):
            attention = torch.matmul(queries[:, time_start : time_start + query_chunk], keys.transpose(-1, -2)) * head_dim**-0.5
            importance += functional.softmax(attention, dim=-1).sum(dim=(0, 1))
    importance = importance / (head_count * time_count)
    if pool_pairs:
        if importance.numel() % 2 == 1:
            importance = importance[:-1]
        if importance.numel() >= 2:
            importance = importance.reshape(-1, 2).mean(dim=-1)
    return importance


def detect_token_chunks(indices: torch.Tensor) -> list[tuple[int, int]]:
    if indices.numel() == 0:
        return []
    boundaries = ((indices[1:] - indices[:-1]) > 1).nonzero(as_tuple=True)[0] + 1
    starts = [0] + boundaries.cpu().tolist()
    ends = boundaries.cpu().tolist() + [indices.numel()]
    return list(zip(starts, ends))


class OmniZipSelector:
    def __init__(
        self,
        visual_keep_ratio: float = 0.7,
        audio_keep_ratio: float = 0.7,
        mode: str = "visual_only",
        contextual_ratio: float = 0.05,
        g: int = 3,
        spatial_merge_size: int = 2,
        max_pairwise_bytes: int = 512 * 1024 * 1024,
    ):
        for name, value in (("visual_keep_ratio", visual_keep_ratio), ("audio_keep_ratio", audio_keep_ratio), ("contextual_ratio", contextual_ratio)):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if mode not in {"visual_only", "joint"}:
            raise ValueError("OmniZip mode must be visual_only or joint")
        if g < 0 or spatial_merge_size <= 0 or max_pairwise_bytes <= 0:
            raise ValueError("g must be nonnegative; merge size and memory cap must be positive")
        self.visual_keep_ratio = float(visual_keep_ratio)
        self.audio_keep_ratio = float(audio_keep_ratio)
        self.mode = mode
        self.contextual_ratio = float(contextual_ratio)
        self.g = int(g)
        self.spatial_merge_size = int(spatial_merge_size)
        self.max_pairwise_bytes = int(max_pairwise_bytes)

    def _guard_pairwise(self, rows: int, columns: int, element_size: int, copies: int = 2, extra_element_bytes: int = 0) -> int:
        estimate = rows * columns * (element_size * copies + extra_element_bytes)
        if estimate > self.max_pairwise_bytes:
            raise MemoryError(f"OmniZip pairwise estimate {estimate} bytes exceeds configured cap {self.max_pairwise_bytes} bytes; shape=({rows}, {columns})")
        return estimate

    @torch.no_grad()
    def audio_selection(self, audio_features: torch.Tensor, video_features: torch.Tensor, importance: torch.Tensor) -> tuple[torch.Tensor, dict[int, list[int]]]:
        token_count = audio_features.shape[0]
        keep_mask = torch.zeros(token_count, dtype=torch.bool, device=audio_features.device)
        dominant_count = max(0, min(token_count, round(self.audio_keep_ratio * token_count)))
        if dominant_count > 0:
            keep_mask[torch.topk(importance, dominant_count).indices] = True
        remaining = (~keep_mask).nonzero(as_tuple=True)[0]
        contextual_count = min(max(0, round(self.contextual_ratio * token_count)), remaining.numel())
        merge_plan: dict[int, list[int]] = {}
        if remaining.numel() == 0 or contextual_count == 0 or self.g == 0:
            return keep_mask, merge_plan
        step = max(1, remaining.numel() // contextual_count)
        positions = torch.arange(0, remaining.numel(), step, device=audio_features.device)[:contextual_count]
        anchors = remaining[positions]
        keep_mask[anchors] = True
        pool_mask = torch.ones(remaining.numel(), dtype=torch.bool, device=audio_features.device)
        pool_mask[positions] = False
        pool = remaining[pool_mask]
        if pool.numel() == 0:
            return keep_mask, merge_plan
        self._guard_pairwise(pool.numel(), anchors.numel() + video_features.shape[0], audio_features.element_size())
        audio_normed = audio_features / (audio_features.norm(dim=-1, keepdim=True) + 1e-6)
        anchor_similarity = audio_normed[pool] @ audio_normed[anchors].T
        assignments = anchor_similarity.argmax(dim=1)
        if video_features.numel() > 0:
            video_normed = video_features / (video_features.norm(dim=-1, keepdim=True) + 1e-6)
            scores = (audio_normed[pool] @ video_normed.T).max(dim=1).values
        else:
            scores = anchor_similarity.max(dim=1).values
        for anchor_index in range(anchors.numel()):
            assigned_mask = assignments == anchor_index
            candidates = pool[assigned_mask]
            chosen = torch.topk(scores[assigned_mask], min(self.g, candidates.numel())).indices
            merge_plan[int(anchors[anchor_index])] = candidates[chosen].tolist()
        return keep_mask, merge_plan

    @torch.no_grad()
    def istc_mask(self, video_features: torch.Tensor, tokens_per_frame: int, discard_ratio: float) -> torch.Tensor:
        if tokens_per_frame <= 0 or video_features.shape[0] % tokens_per_frame:
            raise ValueError("ISTC requires complete frames with a positive tokens_per_frame")
        keep_mask = torch.zeros(video_features.shape[0], dtype=torch.bool, device=video_features.device)
        keep_count = int(tokens_per_frame * (1.0 - discard_ratio))
        for frame_index in range(video_features.shape[0] // tokens_per_frame):
            frame_start = frame_index * tokens_per_frame
            frame_features = video_features[frame_start : frame_start + tokens_per_frame]
            if keep_count >= tokens_per_frame:
                selected = torch.arange(tokens_per_frame, device=video_features.device)
            elif keep_count == 0:
                selected = torch.empty(0, dtype=torch.long, device=video_features.device)
            elif frame_index % 2 == 0:
                self._guard_pairwise(tokens_per_frame, tokens_per_frame, video_features.element_size(), copies=4, extra_element_bytes=2)
                normed = functional.normalize(frame_features, dim=1)
                distances = 1.0 - torch.mm(normed, normed.T)
                distances.fill_diagonal_(float("inf"))
                neighbor_count = min(5, tokens_per_frame - 1)
                knn_distances = torch.topk(distances, neighbor_count, dim=1, largest=False).values
                density = torch.exp(-knn_distances.mean(dim=1))
                higher_density = density.unsqueeze(0) > density.unsqueeze(1)
                delta_distances = distances.clone()
                delta_distances[~higher_density] = float("inf")
                delta = delta_distances.min(dim=1).values
                peaks = delta.isinf()
                if bool(peaks.any()):
                    finite_distances = distances.clone()
                    finite_distances.fill_diagonal_(0)
                    delta[peaks] = finite_distances[peaks].max(dim=1).values
                selected = torch.topk(delta * density, keep_count).indices
            else:
                previous = video_features[frame_start - tokens_per_frame : frame_start]
                previous_normed = functional.normalize(previous, p=2, dim=1)
                current_normed = functional.normalize(frame_features, p=2, dim=1)
                similarity = functional.cosine_similarity(current_normed, previous_normed, dim=1)
                selected = similarity.topk(keep_count, largest=False).indices
            keep_mask[frame_start + selected] = True
        return keep_mask

    def _guided_discard_ratios(
        self,
        video_chunks: list[tuple[int, int]],
        audio_chunks: list[tuple[int, int]],
        audio_keep_mask: torch.Tensor,
        num_video_tokens: int,
        audio_by_video: list[tuple[int, int] | None] | None = None,
    ) -> list[float]:
        # The pinned upstream pairs token-run ordinals. Explicit timelines pair
        # real two-second windows, including windows containing one modality.
        # Budget adjustment, clamps, integer frame quotas, and ISTC are unchanged.
        if audio_by_video is None:
            audio_by_video = [audio_chunks[index] if index < len(audio_chunks) else None for index in range(len(video_chunks))]
        if len(audio_by_video) != len(video_chunks):
            raise UnsupportedInterfaceError("Temporal audio/video associations differ from video group count")
        guided_indices = [index for index, chunk in enumerate(audio_by_video) if chunk is not None]
        guided_count = len(guided_indices)
        minimum, maximum = 0.35, 0.75
        base = []
        for group_index in guided_indices:
            audio_start, audio_end = audio_by_video[group_index]
            retention = audio_keep_mask[audio_start:audio_end].float().mean().item()
            base.append(max(minimum, min(maximum, maximum + (minimum - maximum) * retention)))
        adjusted = base.copy()
        guided_sizes = [video_chunks[index][1] - video_chunks[index][0] for index in guided_indices]
        unguided_size = sum(end - start for (start, end), chunk in zip(video_chunks, audio_by_video) if chunk is None)
        discard_ratio = 1.0 - self.visual_keep_ratio
        target = discard_ratio * num_video_tokens - discard_ratio * unguided_size
        base_discard = sum(ratio * size for ratio, size in zip(base, guided_sizes))
        if guided_count > 2 and sum(guided_sizes) > 0 and abs(base_discard - target) > 1e-3 and base_discard > 0:
            minimum_index = base.index(min(base))
            maximum_index = base.index(max(base))
            others = [index for index in range(guided_count) if index != minimum_index and index != maximum_index]
            other_discard = sum(base[index] * guided_sizes[index] for index in others)
            if others and other_discard > 0:
                fixed_discard = base[minimum_index] * guided_sizes[minimum_index] + base[maximum_index] * guided_sizes[maximum_index]
                scaling = (target - fixed_discard) / other_discard
                for index in others:
                    adjusted[index] = max(minimum, min(maximum, base[index] * scaling))
                difference = target - sum(ratio * size for ratio, size in zip(adjusted, guided_sizes))
                if abs(difference) > 1e-3:
                    other_size = sum(guided_sizes[index] for index in others)
                    if other_size > 0:
                        adjustment = difference / other_size
                        for index in others:
                            adjusted[index] = max(minimum, min(maximum, adjusted[index] + adjustment))
        ratios = [discard_ratio] * len(video_chunks)
        for index, ratio in zip(guided_indices, adjusted):
            ratios[index] = ratio
        return ratios

    @staticmethod
    def _temporal_chunks(
        groups: list[dict], num_visual_tokens: int, num_audio_tokens: int, per_frame: int,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int] | None], list[int]]:
        """Validate and resolve explicit time windows into modality-feature spans.

        Spans index flattened modality features. Empty spans preserve the common
        time window without generating synthetic audio or ordinal associations.
        """
        if not isinstance(groups, list):
            raise UnsupportedInterfaceError("temporal_groups must be a list of explicit time windows")
        visual_cursor = audio_cursor = 0
        previous_end = -float("inf")
        previous_window = -float("inf")
        video_chunks, audio_chunks, audio_by_video, video_windows = [], [], [], []
        for group in groups:
            if not isinstance(group, dict):
                raise UnsupportedInterfaceError("Temporal groups must contain mappings")
            integer_keys = ("window_index", "visual_start", "visual_end", "audio_start", "audio_end")
            if any(type(group.get(key)) is not int for key in integer_keys):
                raise UnsupportedInterfaceError("Temporal group indices must be Python integers")
            try:
                start = float(group["start_seconds"])
                end = float(group["end_seconds"])
            except (KeyError, TypeError, ValueError) as error:
                raise UnsupportedInterfaceError("Temporal group time bounds are missing or invalid") from error
            window = group["window_index"]
            visual_start, visual_end = group["visual_start"], group["visual_end"]
            audio_start, audio_end = group["audio_start"], group["audio_end"]
            if not math.isfinite(start) or not math.isfinite(end) or end <= start or start < previous_end - 1e-9 or window <= previous_window:
                raise UnsupportedInterfaceError("Temporal groups must have finite, ordered, nonoverlapping time bounds")
            if visual_start != visual_cursor or audio_start != audio_cursor:
                raise UnsupportedInterfaceError("Temporal groups must partition modality features in original order")
            if not visual_start <= visual_end <= num_visual_tokens or not audio_start <= audio_end <= num_audio_tokens:
                raise UnsupportedInterfaceError("Temporal group token bounds exceed modality features")
            audio_chunk = (audio_start, audio_end) if audio_end > audio_start else None
            if audio_chunk is not None:
                audio_chunks.append(audio_chunk)
            if visual_end > visual_start:
                if per_frame <= 0 or (visual_end - visual_start) % per_frame:
                    raise UnsupportedInterfaceError("Temporal video groups must contain complete temporal-patch frames")
                video_chunks.append((visual_start, visual_end))
                audio_by_video.append(audio_chunk)
                video_windows.append(window)
            visual_cursor, audio_cursor = visual_end, audio_end
            previous_end, previous_window = end, window
        if visual_cursor != num_visual_tokens or audio_cursor != num_audio_tokens:
            raise UnsupportedInterfaceError("Temporal groups must cover every visual and audio feature")
        return video_chunks, audio_chunks, audio_by_video, video_windows

    @torch.no_grad()
    def select(self, inputs_embeds: torch.Tensor, context: RequestContext) -> CompressionResult:
        if inputs_embeds.ndim != 3 or inputs_embeds.shape[0] != 1:
            raise UnsupportedInterfaceError("OmniZip requires embeddings [1, sequence, hidden]")
        sequence_length = inputs_embeds.shape[1]
        device = inputs_embeds.device
        visual_mask = context.visual_mask.to(device)
        audio_mask = context.audio_mask.to(device) if context.audio_mask is not None else torch.zeros(sequence_length, dtype=torch.bool, device=device)
        for name, mask in (("visual", visual_mask), ("audio", audio_mask)):
            if mask.dtype != torch.bool or mask.shape != (sequence_length,):
                raise UnsupportedInterfaceError(f"OmniZip {name} mask must be boolean [sequence]")
        if bool((visual_mask & audio_mask).any()):
            raise UnsupportedInterfaceError("OmniZip audio and visual masks overlap")
        if context.input_ids.shape != (1, sequence_length):
            raise UnsupportedInterfaceError("OmniZip input_ids and embeddings lengths differ")
        visual_indices = visual_mask.nonzero(as_tuple=True)[0]
        audio_indices = audio_mask.nonzero(as_tuple=True)[0]
        if self.mode == "joint" and audio_indices.numel() == 0:
            raise UnsupportedInterfaceError("OmniZip joint requires real audio tokens")
        metadata = {
            "method": "omnizip",
            "upstream_sha": "c5eab030b394967c7d1209307d102975dcee35c1",
            "mode": self.mode,
            "prunes_audio": self.mode == "joint",
            "visual_keep_ratio_requested": self.visual_keep_ratio,
            "audio_keep_ratio_requested": self.audio_keep_ratio,
            "visual_tokens_before": visual_indices.numel(),
            "audio_tokens_before": audio_indices.numel(),
            "audio_guidance": audio_indices.numel() > 0,
            "variant": "audio_preserving_visual_only" if self.mode == "visual_only" else "joint_core",
            "memory_estimate_is_measured": False,
            "pairwise_guard_cap_bytes": self.max_pairwise_bytes,
            "degenerate_feature_policy": "upstream_normalization",
        }
        if self.visual_keep_ratio == 1.0 and (self.mode == "visual_only" or self.audio_keep_ratio == 1.0):
            metadata.update(visual_tokens_after=visual_indices.numel(), audio_tokens_after=audio_indices.numel(), identity=True)
            return CompressionResult(torch.arange(sequence_length, device=device), metadata)
        if not bool(torch.isfinite(inputs_embeds).all()):
            raise ValueError("OmniZip embeddings must be finite")
        visual_features = inputs_embeds[0, visual_indices]
        audio_features = inputs_embeds[0, audio_indices]
        if audio_indices.numel() > 0:
            importance = context.audio_importance
            if importance is None or importance.ndim != 1 or importance.numel() != audio_indices.numel():
                raise UnsupportedInterfaceError("OmniZip requires last-audio-layer importance aligned to every audio token")
            if not bool(torch.isfinite(importance).all()):
                raise ValueError("Audio importance must be finite")
            importance = importance.to(device)
            audio_keep_mask, merge_plan = self.audio_selection(audio_features, visual_features, importance)
        else:
            audio_keep_mask = torch.empty(0, dtype=torch.bool, device=device)
            merge_plan = {}
            metadata["variant"] = "unguided_no_audio_adapter"
        updated = None
        if self.mode == "joint" and merge_plan:
            updated = inputs_embeds.clone()
            audio_normed = audio_features / (audio_features.norm(dim=-1, keepdim=True) + 1e-6)
            video_normed = visual_features / (visual_features.norm(dim=-1, keepdim=True) + 1e-6) if visual_features.numel() > 0 else None
            for anchor, relatives in merge_plan.items():
                if not relatives:
                    continue
                relative_indices = torch.tensor(relatives, dtype=torch.long, device=device)
                if video_normed is not None:
                    self._guard_pairwise(relative_indices.numel(), video_normed.shape[0], audio_features.element_size())
                    scores = (audio_normed[relative_indices] @ video_normed.T).max(dim=1).values
                else:
                    scores = (audio_normed[relative_indices] @ audio_normed[anchor].unsqueeze(-1)).squeeze(-1)
                weights = torch.softmax(scores, dim=0)
                merged = (audio_features[relative_indices] * weights.unsqueeze(-1)).sum(dim=0)
                updated[0, audio_indices[anchor]] = (audio_features[anchor] + merged) / (1.0 + weights.sum())
        video_chunks = detect_token_chunks(visual_indices)
        audio_chunks = detect_token_chunks(audio_indices)
        audio_by_video = None
        video_windows = None
        if visual_indices.numel() > 0:
            grid = context.video_grid_thw
            if grid is None or grid.shape != (1, 3):
                raise UnsupportedInterfaceError("OmniZip currently supports exactly one video_grid_thw row")
            temporal, height, width = (int(value) for value in grid[0])
            if min(temporal, height, width) <= 0 or height % self.spatial_merge_size or width % self.spatial_merge_size:
                raise UnsupportedInterfaceError("Video grid dimensions must be positive and spatial dimensions divisible by merge size")
            per_frame = (height // self.spatial_merge_size) * (width // self.spatial_merge_size)
            expected_visual = temporal * per_frame
            if expected_visual != visual_indices.numel():
                raise UnsupportedInterfaceError(f"Video grid implies {expected_visual} visual tokens, mask identifies {visual_indices.numel()}")
            temporal_groups = context.metadata.get("temporal_groups")
            if temporal_groups is not None:
                video_chunks, audio_chunks, audio_by_video, video_windows = self._temporal_chunks(
                    temporal_groups, expected_visual, audio_indices.numel(), per_frame,
                )
            discard_ratios = self._guided_discard_ratios(video_chunks, audio_chunks, audio_keep_mask, expected_visual, audio_by_video)
            group_masks = []
            for (start, end), discard in zip(video_chunks, discard_ratios):
                features = visual_features[start:end]
                if self.visual_keep_ratio == 1.0 or features.shape[0] < per_frame:
                    group_masks.append(torch.ones(features.shape[0], dtype=torch.bool, device=device))
                else:
                    group_masks.append(self.istc_mask(features, per_frame, discard))
            video_keep_mask = torch.cat(group_masks)
        else:
            per_frame = 0
            discard_ratios = []
            video_keep_mask = torch.empty(0, dtype=torch.bool, device=device)
        full_mask = torch.ones(sequence_length, dtype=torch.bool, device=device)
        full_mask[visual_indices] = video_keep_mask
        if self.mode == "joint":
            full_mask[audio_indices] = audio_keep_mask
        metadata.update(
            visual_tokens_after=int(video_keep_mask.sum()),
            audio_tokens_after=int(audio_keep_mask.sum()) if self.mode == "joint" else audio_indices.numel(),
            tokens_per_frame=per_frame,
            video_chunks=video_chunks,
            audio_chunks=audio_chunks,
            guidance_grouping="real_time_windows" if audio_by_video is not None else "legacy_contiguous_run_ordinals",
            video_window_indices=video_windows,
            audio_spans_by_video_window=audio_by_video,
            guided_video_groups=sum(chunk is not None for chunk in audio_by_video) if audio_by_video is not None else min(len(video_chunks), len(audio_chunks)),
            unguided_video_groups=sum(chunk is None for chunk in audio_by_video) if audio_by_video is not None else max(0, len(video_chunks) - len(audio_chunks)),
            empty_audio_window_policy="requested_visual_keep_ratio",
            group_discard_ratios=discard_ratios,
            audio_merge_plan=merge_plan if self.mode == "joint" else {},
            contextual_audio_tokens_added=round(self.contextual_ratio * audio_indices.numel()),
            identity=False,
        )
        return CompressionResult(full_mask.nonzero(as_tuple=True)[0], metadata, updated)
