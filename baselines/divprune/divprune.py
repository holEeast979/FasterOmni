"""DivPrune max-min selection adapted to explicit visual-token masks.

Algorithm source: vbdi/divprune, 799e2d950aa01ba7860907f5a6d86061f885dca6,
LLaVA/llava/model/llava_arch.py, pairwise_cosine_similarity and DivPrune.
Upstream license: CC BY-NC 4.0. Adaptation details are in SOURCES_PRELLM.md.
"""

from __future__ import annotations

import math

import torch

from fasteromni.token_plugins.common import CompressionResult, RequestContext, UnsupportedInterfaceError


class DivPruneSelector:
    def __init__(self, keep_ratio: float = 0.7, max_pairwise_bytes: int = 512 * 1024 * 1024):
        if not math.isfinite(keep_ratio) or not 0.0 <= keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be finite and in [0, 1]")
        if max_pairwise_bytes <= 0:
            raise ValueError("max_pairwise_bytes must be positive")
        self.keep_ratio = float(keep_ratio)
        self.max_pairwise_bytes = int(max_pairwise_bytes)

    def pairwise_byte_estimate(self, visual_features: torch.Tensor) -> int:
        token_count = visual_features.shape[0]
        return 2 * token_count * token_count * visual_features.element_size()

    @torch.no_grad()
    def select_visual(self, visual_features: torch.Tensor) -> torch.Tensor:
        if visual_features.ndim != 2 or not torch.is_floating_point(visual_features):
            raise ValueError("visual_features must be floating-point [tokens, hidden]")
        token_count = visual_features.shape[0]
        keep_count = round(self.keep_ratio * token_count)
        if keep_count >= token_count:
            return torch.arange(token_count, dtype=torch.long, device=visual_features.device)
        if keep_count == 0:
            return torch.empty(0, dtype=torch.long, device=visual_features.device)
        if not bool(torch.isfinite(visual_features).all()):
            raise ValueError("DivPrune requires finite visual features")
        norms = visual_features.norm(dim=1, keepdim=True)
        if bool((norms == 0).any()):
            raise ValueError("DivPrune cosine distance is undefined for zero-norm visual features")
        estimate = self.pairwise_byte_estimate(visual_features)
        if estimate > self.max_pairwise_bytes:
            raise MemoryError(
                f"DivPrune dense N^2 pairwise estimate {estimate} bytes exceeds "
                f"configured cap {self.max_pairwise_bytes} bytes; tokens={token_count}"
            )
        normed = visual_features / norms
        distances = 1.0 - torch.mm(normed, normed.T)
        selected = torch.empty(keep_count, dtype=torch.long, device=visual_features.device)
        scores = torch.topk(distances, 2, dim=0, largest=False).values[1]
        used = torch.zeros(token_count, dtype=torch.bool, device=visual_features.device)
        for selection_index in range(keep_count):
            if selection_index > 0:
                scores = torch.min(scores, distances[selected[selection_index - 1]]) if selection_index > 1 else distances[selected[0]].clone()
            scores = scores.masked_fill(used, float("-inf"))
            next_index = torch.argmax(scores)
            selected[selection_index] = next_index
            used[next_index] = True
        return selected.sort().values

    def select(self, inputs_embeds: torch.Tensor, context: RequestContext) -> CompressionResult:
        if inputs_embeds.ndim != 3 or inputs_embeds.shape[0] != 1:
            raise UnsupportedInterfaceError("DivPrune requires embeddings [1, sequence, hidden]")
        visual_mask = context.visual_mask.to(device=inputs_embeds.device)
        if visual_mask.dtype != torch.bool or visual_mask.shape != (inputs_embeds.shape[1],):
            raise UnsupportedInterfaceError("DivPrune requires an exact boolean full-sequence visual mask")
        visual_indices = visual_mask.nonzero(as_tuple=True)[0]
        visual_features = inputs_embeds[0, visual_indices]
        selected_visual = self.select_visual(visual_features)
        full_mask = ~visual_mask
        full_mask[visual_indices[selected_visual]] = True
        return CompressionResult(
            keep_indices=full_mask.nonzero(as_tuple=True)[0],
            metadata={
                "method": "divprune",
                "upstream_sha": "799e2d950aa01ba7860907f5a6d86061f885dca6",
                "keep_ratio": self.keep_ratio,
                "visual_tokens_before": visual_indices.numel(),
                "visual_tokens_after": selected_visual.numel(),
                "prunes_audio": False,
                "estimated_pairwise_bytes": self.pairwise_byte_estimate(visual_features) if 0 < selected_visual.numel() < visual_indices.numel() else 0,
                "memory_estimate_is_measured": False,
                "zero_norm_policy": "explicit_error_when_compressing",
                "duplicate_feature_policy": "exclude_previously_selected_indices",
                "selection_scope": "global_visual_tokens",
            },
        )
