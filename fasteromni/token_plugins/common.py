from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import torch


class UnsupportedInterfaceError(RuntimeError):
    pass


class PluginNotReadyError(UnsupportedInterfaceError):
    pass


@dataclass
class RequestContext:
    input_ids: torch.Tensor
    visual_mask: torch.Tensor
    audio_mask: Optional[torch.Tensor] = None
    video_grid_thw: Optional[torch.Tensor] = None
    media_identity: Optional[str] = None
    audio_importance: Optional[torch.Tensor] = None
    model: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CompressionResult:
    keep_indices: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)
    inputs_embeds: Optional[torch.Tensor] = None


class Selector(Protocol):
    def select(self, inputs_embeds: torch.Tensor, context: RequestContext) -> CompressionResult:
        ...


def exact_token_masks(input_ids: torch.Tensor, config: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise UnsupportedInterfaceError("Only batch size 1 is supported")
    thinker_config = getattr(config, "thinker_config", config)
    visual_ids = [getattr(thinker_config, name, None) for name in ("video_token_id", "image_token_id")]
    visual_ids = [int(value) for value in visual_ids if value is not None]
    if not visual_ids:
        raise UnsupportedInterfaceError("Model config has no exact image/video token IDs")
    visual_mask = torch.zeros(input_ids.shape[1], dtype=torch.bool, device=input_ids.device)
    for token_id in visual_ids:
        visual_mask |= input_ids[0] == token_id
    audio_id = getattr(thinker_config, "audio_token_id", None)
    audio_mask = torch.zeros_like(visual_mask)
    if audio_id is not None:
        audio_mask = input_ids[0] == int(audio_id)
    if torch.any(visual_mask & audio_mask):
        raise UnsupportedInterfaceError("Visual and audio token IDs overlap")
    return visual_mask, audio_mask


def validate_compression(result: CompressionResult, inputs_embeds: torch.Tensor, context: RequestContext) -> CompressionResult:
    if inputs_embeds.ndim != 3 or inputs_embeds.shape[0] != 1:
        raise UnsupportedInterfaceError("Embeddings must have shape [1, sequence, hidden]")
    sequence_length = inputs_embeds.shape[1]
    indices = result.keep_indices
    if indices.ndim != 1 or indices.dtype != torch.long or indices.numel() == 0:
        raise UnsupportedInterfaceError("keep_indices must be a nonempty 1-D LongTensor")
    if int(indices[0]) < 0 or int(indices[-1]) >= sequence_length:
        raise UnsupportedInterfaceError("keep_indices exceed the full input sequence")
    if indices.numel() > 1 and not bool(torch.all(indices[1:] > indices[:-1])):
        raise UnsupportedInterfaceError("keep_indices must be sorted and unique")
    visual_mask = context.visual_mask.to(inputs_embeds.device)
    if visual_mask.shape != (sequence_length,):
        raise UnsupportedInterfaceError("Visual mask and full input sequence lengths differ")
    prunable = visual_mask.clone()
    if result.metadata.get("prunes_audio", False):
        if context.audio_mask is None:
            raise UnsupportedInterfaceError("Audio pruning requires an exact audio mask")
        prunable |= context.audio_mask.to(inputs_embeds.device)
    kept = torch.zeros(sequence_length, dtype=torch.bool, device=inputs_embeds.device)
    kept[indices.to(inputs_embeds.device)] = True
    if not bool(torch.all(kept[~prunable])):
        raise UnsupportedInterfaceError("Selector removed text, audio, or boundary tokens outside its declared scope")
    if bool(visual_mask.any()) and not bool(torch.any(kept & visual_mask)):
        raise UnsupportedInterfaceError("A before-LLM selector must retain at least one visual token")
    if result.inputs_embeds is not None and result.inputs_embeds.shape != inputs_embeds.shape:
        raise UnsupportedInterfaceError("inputs_embeds must be updated FULL-sequence embeddings")
    if result.inputs_embeds is not None and not torch.equal(result.inputs_embeds[:, ~prunable], inputs_embeds[:, ~prunable]):
        raise UnsupportedInterfaceError("Selector modified protected text/audio/boundary embeddings")
    return result


def recursive_detach(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(recursive_detach(item) for item in value)
    if isinstance(value, list):
        return [recursive_detach(item) for item in value]
    if isinstance(value, dict):
        return {key: recursive_detach(item) for key, item in value.items()}
    return value


def tensor_metadata(value: torch.Tensor) -> dict[str, Any]:
    return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
