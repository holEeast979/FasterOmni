"""Fixed-layer visual token pruning for multimodal decoder prefill."""
from __future__ import annotations

import time
import types
import inspect
from typing import Any, Optional

import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import (
    apply_rotary_pos_emb as apply_llama_rotary_pos_emb,
    create_causal_mask as create_llama_causal_mask,
)
from transformers.models.qwen2.modeling_qwen2 import (
    create_causal_mask as create_qwen2_causal_mask,
    create_sliding_window_causal_mask as create_qwen2_sliding_window_causal_mask,
)
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    apply_multimodal_rotary_pos_emb,
    create_causal_mask as create_qwen_causal_mask,
    create_sliding_window_causal_mask as create_qwen_sliding_window_causal_mask,
    logger,
)


VISION_START_TOKEN_ID = 151652
VISION_END_TOKEN_ID = 151653


def _native_causal_mask(function, **kwargs):
    """HF4.57 uses input_embeds; deployed HF5.3 uses inputs_embeds."""
    if "inputs_embeds" not in inspect.signature(function).parameters:
        kwargs["input_embeds"] = kwargs.pop("inputs_embeds")
    return function(**kwargs)


def find_visual_token_positions(
    input_ids: torch.Tensor,
    vision_start_id: int = VISION_START_TOKEN_ID,
    vision_end_id: int = VISION_END_TOKEN_ID,
    video_token_id: Optional[int] = None,
    image_token_id: Optional[int] = None,
    config: Any = None,
) -> torch.Tensor:
    """Return a 1D bool mask for visual tokens."""
    if input_ids.ndim == 2:
        if input_ids.shape[0] != 1:
            raise ValueError("Token pruning currently expects batch size 1")
        input_ids = input_ids[0]
    if input_ids.ndim != 1:
        raise ValueError(f"Expected 1D input_ids, got shape {tuple(input_ids.shape)}")

    if config is not None:
        video_token_id = getattr(config, "video_token_id", video_token_id)
        image_token_id = getattr(config, "image_token_id", image_token_id)

    token_ids = [token_id for token_id in (video_token_id, image_token_id) if token_id is not None]
    if token_ids:
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for token_id in token_ids:
            mask |= input_ids == int(token_id)
        return mask

    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    in_vision = False
    for idx, token_id in enumerate(input_ids.tolist()):
        if token_id == vision_start_id:
            in_vision = True
            continue
        if token_id == vision_end_id:
            in_vision = False
            continue
        if in_vision:
            mask[idx] = True
    return mask


class TokenPruner:
    """Monkey-patch Qwen2.5-Omni text forward and prune visual tokens once."""

    def __init__(
        self,
        model: torch.nn.Module,
        prune_layer: int = 2,
        keep_ratio: float = 0.5,
        score_mode: str = "last_token",
        score_k: int = 8,
        attention_normalization: str = "visual_only",
    ):
        self.model = model
        self.prune_layer = int(prune_layer)
        self.keep_ratio = float(keep_ratio)
        self.score_mode = str(score_mode).lower()
        self.score_k = int(score_k)
        self.attention_normalization = str(attention_normalization)
        self.stats: dict[str, Any] = {}

        if self.score_mode not in {"last_token", "last_k", "all_text", "random"}:
            raise ValueError(f"Unknown score_mode: {self.score_mode}")
        if self.score_k < 1:
            raise ValueError(f"score_k must be >= 1, got {self.score_k}")
        if self.attention_normalization not in {"visual_only", "full_key"}:
            raise ValueError("attention_normalization must be visual_only or full_key")
        if self.attention_normalization == "full_key" and self.score_mode != "last_token":
            raise ValueError("Official FastV full_key scoring requires last_token")
        if not 0.0 <= self.keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be in [0, 1]")

        self.visual_token_mask: Optional[torch.Tensor] = None
        self._text_model: Optional[torch.nn.Module] = None
        self._thinker: Optional[torch.nn.Module] = None
        self._original_forward = None
        self._qk_hook_handle = None
        self._captured_qk: dict[str, torch.Tensor] = {}
        self._did_prune = False
        self._forward_family = "qwen"

    def install(self, visual_token_mask: torch.Tensor) -> None:
        """Install the pruning hook and patched text-model forward."""
        if self._original_forward is not None:
            return

        text_model, thinker = self._resolve_text_model(self.model)
        if self.prune_layer < 0 or self.prune_layer >= len(text_model.layers):
            raise ValueError(f"Invalid prune_layer={self.prune_layer}")

        self._text_model = text_model
        self._thinker = thinker
        self.visual_token_mask = visual_token_mask.detach().to(dtype=torch.bool)
        self.stats = {
            "original_vis_tokens": int(self.visual_token_mask.sum().item()),
            "kept_vis_tokens": 0,
            "prune_ms": 0.0,
            "score_mode": self.score_mode,
            "score_k": self.score_k,
            "attention_normalization": self.attention_normalization,
            "prune_layer_index": self.prune_layer,
            "completed_blocks_before_pruning": self.prune_layer + 1,
            "retained_budget_rounding": "python_round" if self.attention_normalization == "full_key" else "floor_min_one_legacy",
        }
        self._did_prune = False

        attn = text_model.layers[self.prune_layer].self_attn
        try:
            self._qk_hook_handle = attn.register_forward_pre_hook(self._capture_qk_inputs, with_kwargs=True)
        except TypeError:
            self._qk_hook_handle = attn.register_forward_pre_hook(self._capture_qk_inputs_legacy)

        self._forward_family = self._detect_forward_family(text_model)
        self._original_forward = text_model.forward
        if self._forward_family == "llama":
            text_model.forward = types.MethodType(self._make_llama_patched_forward(), text_model)
        elif self._forward_family == "qwen2":
            text_model.forward = types.MethodType(self._make_qwen2_patched_forward(), text_model)
        else:
            text_model.forward = types.MethodType(self._make_qwen_patched_forward(), text_model)

    def uninstall(self) -> None:
        """Restore the original forward and remove hooks."""
        if self._text_model is not None and self._original_forward is not None:
            self._text_model.forward = self._original_forward
        if self._qk_hook_handle is not None:
            self._qk_hook_handle.remove()
        self._text_model = None
        self._thinker = None
        self._original_forward = None
        self._qk_hook_handle = None
        self._captured_qk.clear()

    def _resolve_text_model(self, model: torch.nn.Module) -> tuple[torch.nn.Module, Optional[torch.nn.Module]]:
        candidates = [
            (("thinker", "model"), "thinker"),
            (("model", "language_model"), None),
            (("model", "language_model", "model"), None),
            (("language_model",), None),
            (("language_model", "model"), None),
            (("model",), None),
            ((), None),
        ]
        for path, owner_attr in candidates:
            current = model
            for attr in path:
                current = getattr(current, attr, None)
                if current is None:
                    break
            if current is not None and hasattr(current, "layers"):
                owner = getattr(model, owner_attr, None) if owner_attr else model
                return current, owner
        raise ValueError(f"Could not locate text decoder layers for {type(model).__name__}")

    def _detect_forward_family(self, text_model: torch.nn.Module) -> str:
        model_type = str(getattr(getattr(text_model, "config", None), "model_type", "")).lower()
        cls_name = type(text_model).__name__.lower()
        if "llama" in model_type or "llama" in cls_name:
            return "llama"
        if model_type == "qwen2" or "qwen2model" in cls_name:
            return "qwen2"
        return "qwen"

    def _capture_qk_inputs(self, module, args, kwargs) -> None:
        hidden_states = kwargs.get("hidden_states") if kwargs else None
        if hidden_states is None and args:
            hidden_states = args[0]
        if hidden_states is not None and hidden_states.shape[1] > 1:
            self._captured_qk["hidden_states"] = hidden_states.detach()
            self._captured_qk["attention_mask"] = kwargs.get("attention_mask")
            if kwargs.get("position_embeddings") is not None:
                self._captured_qk["position_embeddings"] = kwargs["position_embeddings"]

    def _capture_qk_inputs_legacy(self, module, args) -> None:
        hidden_states = args[0] if args else None
        if hidden_states is not None and hidden_states.shape[1] > 1:
            self._captured_qk["hidden_states"] = hidden_states.detach()

    def _make_qwen_patched_forward(self):
        pruner = self

        def patched_forward(
            text_self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            cache_position=None,
            **kwargs,
        ):
            output_attentions = output_attentions if output_attentions is not None else text_self.config.output_attentions
            output_hidden_states = (
                output_hidden_states if output_hidden_states is not None else text_self.config.output_hidden_states
            )
            use_cache = use_cache if use_cache is not None else text_self.config.use_cache

            return_dict = return_dict if return_dict is not None else text_self.config.use_return_dict

            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

            if text_self.gradient_checkpointing and text_self.training:
                if use_cache:
                    logger.warning_once(
                        "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                    )
                    use_cache = False

            if use_cache and past_key_values is None and not torch.jit.is_tracing():
                past_key_values = DynamicCache(config=text_self.config)

            if inputs_embeds is None:
                inputs_embeds = text_self.embed_tokens(input_ids)

            if cache_position is None:
                past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
                cache_position = torch.arange(
                    past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
                )

            if position_ids is None:
                position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
            elif position_ids.ndim == 2:
                position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

            if position_ids.ndim == 3 and position_ids.shape[0] == 4:
                text_position_ids = position_ids[0]
                position_ids = position_ids[1:]
            else:
                text_position_ids = None

            if not isinstance(causal_mask_mapping := attention_mask, dict):
                mask_kwargs = {
                    "config": text_self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache_position": cache_position,
                    "past_key_values": past_key_values,
                    "position_ids": text_position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": _native_causal_mask(create_qwen_causal_mask, **mask_kwargs),
                }
                if text_self.has_sliding_layers:
                    causal_mask_mapping["sliding_attention"] = _native_causal_mask(create_qwen_sliding_window_causal_mask, **mask_kwargs)

            hidden_states = inputs_embeds
            position_embeddings = text_self.rotary_emb(hidden_states, position_ids)

            all_hidden_states = () if output_hidden_states else None
            all_self_attns = () if output_attentions else None

            for layer_idx, decoder_layer in enumerate(text_self.layers):
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)

                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    position_embeddings=position_embeddings,
                    position_ids=text_position_ids,
                    past_key_values=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    **kwargs,
                )

                hidden_states = layer_outputs[0]

                if (
                    layer_idx == pruner.prune_layer
                    and hidden_states.shape[1] > 1
                    and not pruner._did_prune
                ):
                    (
                        hidden_states,
                        position_embeddings,
                        cache_position,
                        causal_mask_mapping,
                        text_position_ids,
                    ) = pruner._prune_after_layer(
                        decoder_layer=decoder_layer,
                        hidden_states=hidden_states,
                        position_embeddings=position_embeddings,
                        cache_position=cache_position,
                        causal_mask_mapping=causal_mask_mapping,
                        text_position_ids=text_position_ids,
                        past_key_values=past_key_values,
                        layer_idx=layer_idx,
                    )

                if output_attentions:
                    all_self_attns += (layer_outputs[1],)

            hidden_states = text_self.norm(hidden_states)

            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if not return_dict:
                return tuple(
                    v for v in [hidden_states, past_key_values, all_hidden_states, all_self_attns] if v is not None
                )
            return BaseModelOutputWithPast(
                last_hidden_state=hidden_states,
                past_key_values=past_key_values,
                hidden_states=all_hidden_states,
                attentions=all_self_attns,
            )

        return patched_forward

    def _make_qwen2_patched_forward(self):
        pruner = self

        def patched_forward(
            text_self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            cache_position=None,
            **kwargs,
        ):
            if output_attentions:
                raise ValueError("TokenPruner Qwen2 path does not support output_attentions=True")
            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

            use_cache = use_cache if use_cache is not None else text_self.config.use_cache
            return_dict = return_dict if return_dict is not None else text_self.config.use_return_dict

            if inputs_embeds is None:
                inputs_embeds = text_self.embed_tokens(input_ids)

            if use_cache and past_key_values is None:
                past_key_values = DynamicCache(config=text_self.config)

            if cache_position is None:
                past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
                cache_position = torch.arange(
                    past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
                )

            if position_ids is None:
                position_ids = cache_position.unsqueeze(0)

            if not isinstance(causal_mask_mapping := attention_mask, dict):
                mask_kwargs = {
                    "config": text_self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache_position": cache_position,
                    "past_key_values": past_key_values,
                    "position_ids": position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": _native_causal_mask(create_qwen2_causal_mask, **mask_kwargs),
                }
                if text_self.has_sliding_layers:
                    causal_mask_mapping["sliding_attention"] = _native_causal_mask(create_qwen2_sliding_window_causal_mask, **mask_kwargs)

            hidden_states = inputs_embeds
            position_embeddings = text_self.rotary_emb(hidden_states, position_ids)
            all_hidden_states = () if output_hidden_states else None

            for layer_idx, decoder_layer in enumerate(text_self.layers[: text_self.config.num_hidden_layers]):
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)

                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    **kwargs,
                )

                if (
                    layer_idx == pruner.prune_layer
                    and hidden_states.shape[1] > 1
                    and not pruner._did_prune
                ):
                    (
                        hidden_states,
                        position_embeddings,
                        cache_position,
                        causal_mask_mapping,
                        position_ids,
                    ) = pruner._prune_after_layer(
                        decoder_layer=decoder_layer,
                        hidden_states=hidden_states,
                        position_embeddings=position_embeddings,
                        cache_position=cache_position,
                        causal_mask_mapping=causal_mask_mapping,
                        text_position_ids=position_ids,
                        past_key_values=past_key_values,
                        layer_idx=layer_idx,
                    )

            hidden_states = text_self.norm(hidden_states)
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if not return_dict:
                return tuple(
                    v
                    for v in [
                        hidden_states,
                        past_key_values if use_cache else None,
                        all_hidden_states,
                    ]
                    if v is not None
                )
            return BaseModelOutputWithPast(
                last_hidden_state=hidden_states,
                past_key_values=past_key_values if use_cache else None,
                hidden_states=all_hidden_states,
            )

        return patched_forward

    def _make_llama_patched_forward(self):
        pruner = self

        def patched_forward(
            text_self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            cache_position=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            **kwargs,
        ):
            if output_attentions:
                raise ValueError("TokenPruner LLaVA path does not support output_attentions=True")
            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

            use_cache = use_cache if use_cache is not None else text_self.config.use_cache
            return_dict = return_dict if return_dict is not None else text_self.config.use_return_dict

            if inputs_embeds is None:
                inputs_embeds = text_self.embed_tokens(input_ids)

            if use_cache and past_key_values is None:
                past_key_values = DynamicCache(config=text_self.config)

            if cache_position is None:
                past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
                cache_position = torch.arange(
                    inputs_embeds.shape[1], device=inputs_embeds.device
                ) + past_seen_tokens

            if position_ids is None:
                position_ids = cache_position.unsqueeze(0)

            causal_mask = create_llama_causal_mask(
                config=text_self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )

            hidden_states = inputs_embeds
            position_embeddings = text_self.rotary_emb(hidden_states, position_ids=position_ids)
            all_hidden_states = () if output_hidden_states else None

            for layer_idx, decoder_layer in enumerate(text_self.layers[: text_self.config.num_hidden_layers]):
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)

                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    **kwargs,
                )

                if (
                    layer_idx == pruner.prune_layer
                    and hidden_states.shape[1] > 1
                    and not pruner._did_prune
                ):
                    (
                        hidden_states,
                        position_embeddings,
                        cache_position,
                        causal_mask_mapping,
                        position_ids,
                    ) = pruner._prune_after_layer(
                        decoder_layer=decoder_layer,
                        hidden_states=hidden_states,
                        position_embeddings=position_embeddings,
                        cache_position=cache_position,
                        causal_mask_mapping={"full_attention": causal_mask},
                        text_position_ids=position_ids,
                        past_key_values=past_key_values,
                        layer_idx=layer_idx,
                    )
                    causal_mask = causal_mask_mapping["full_attention"]

            hidden_states = text_self.norm(hidden_states)
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if not return_dict:
                return tuple(v for v in [hidden_states, past_key_values, all_hidden_states] if v is not None)
            return BaseModelOutputWithPast(
                last_hidden_state=hidden_states,
                past_key_values=past_key_values,
                hidden_states=all_hidden_states,
            )

        return patched_forward

    def _prune_after_layer(
        self,
        decoder_layer,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache_position: torch.Tensor,
        causal_mask_mapping: dict[str, Any],
        text_position_ids: Optional[torch.Tensor],
        past_key_values,
        layer_idx: int,
    ):
        t0 = time.perf_counter()
        old_seq_len = hidden_states.shape[1]
        visual_mask = self.visual_token_mask
        if visual_mask is None:
            return hidden_states, position_embeddings, cache_position, causal_mask_mapping, text_position_ids

        visual_mask = visual_mask.to(device=hidden_states.device)
        if visual_mask.shape[0] != old_seq_len:
            self.stats["mask_seq_len"] = int(visual_mask.shape[0])
            self.stats["model_seq_len"] = int(old_seq_len)
            if self.attention_normalization == "full_key":
                raise ValueError("FastV visual mask length differs from actual prefill sequence")
            return hidden_states, position_embeddings, cache_position, causal_mask_mapping, text_position_ids

        num_vis = int(visual_mask.sum().item())
        if num_vis == 0 or (num_vis <= 1 and self.attention_normalization == "visual_only"):
            self.stats.update({"original_vis_tokens": num_vis, "kept_vis_tokens": num_vis, "prune_ms": 0.0})
            self._did_prune = True
            return hidden_states, position_embeddings, cache_position, causal_mask_mapping, text_position_ids

        # Pinned FastV HF token-drop entry (d1659729, modeling_llama.py:1082)
        # uses round(N*(1-R)); the archived visual-only preset keeps its floor.
        num_keep = (round(num_vis * self.keep_ratio) if self.attention_normalization == "full_key"
                    else min(num_vis, max(1, int(num_vis * self.keep_ratio))))
        if num_keep >= num_vis:
            self.stats.update({"original_vis_tokens": num_vis, "kept_vis_tokens": num_vis, "prune_ms": 0.0})
            self._did_prune = True
            return hidden_states, position_embeddings, cache_position, causal_mask_mapping, text_position_ids

        keep_positions = self._select_keep_positions(decoder_layer.self_attn, position_embeddings, visual_mask, num_keep)
        hidden_states = hidden_states.index_select(1, keep_positions)
        position_embeddings = tuple(
            self._slice_seq_tensor(tensor, keep_positions, old_seq_len) for tensor in position_embeddings
        )
        cache_position = cache_position.index_select(0, keep_positions)
        text_position_ids = self._slice_text_position_ids(text_position_ids, keep_positions, old_seq_len)
        causal_mask_mapping = self._slice_causal_masks(causal_mask_mapping, keep_positions, old_seq_len)
        self._slice_past_key_values(past_key_values, keep_positions, layer_idx)

        pruned_count = num_vis - num_keep
        self._adjust_rope_deltas(pruned_count)
        self.stats.update(
            {
                "original_vis_tokens": num_vis,
                "kept_vis_tokens": num_keep,
                "pruned_vis_tokens": pruned_count,
                "original_seq_len": int(old_seq_len),
                "kept_seq_len": int(keep_positions.numel()),
                "prune_ms": (time.perf_counter() - t0) * 1000,
                "score_mode": self.score_mode,
                "score_k": self.score_k,
                "kept_positions": keep_positions.detach().cpu().tolist(),
                "prune_layer_index": layer_idx,
                "completed_blocks_before_pruning": layer_idx + 1,
            }
        )
        self._did_prune = True
        self._captured_qk.clear()
        return hidden_states, position_embeddings, cache_position, causal_mask_mapping, text_position_ids

    def _select_keep_positions(
        self,
        attn,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        visual_mask: torch.Tensor,
        num_keep: int,
    ) -> torch.Tensor:
        text_mask = ~visual_mask
        vis_positions = visual_mask.nonzero(as_tuple=True)[0]
        text_positions = text_mask.nonzero(as_tuple=True)[0]
        if self.score_mode == "random":
            num_vis = int(vis_positions.numel())
            generator = torch.Generator(device="cpu")
            generator.manual_seed(42)
            keep_in_vis = torch.randperm(num_vis, generator=generator)[:num_keep].sort().values
            keep_in_vis = keep_in_vis.to(device=vis_positions.device)
            keep_visual = vis_positions.index_select(0, keep_in_vis)
            return torch.cat([text_positions, keep_visual]).sort().values

        captured_hidden_states = self._captured_qk.get("hidden_states")
        if captured_hidden_states is None:
            raise RuntimeError("TokenPruner did not capture prune-layer attention input")

        hidden_states = captured_hidden_states.to(device=visual_mask.device)
        bsz, q_len, _ = hidden_states.shape
        query_states = attn.q_proj(hidden_states)
        key_states = attn.k_proj(hidden_states)
        head_dim = getattr(attn, "head_dim", None) or getattr(attn.config, "head_dim", None)
        if head_dim is None:
            num_heads = getattr(attn.config, "num_attention_heads")
            head_dim = query_states.shape[-1] // num_heads
        query_states = query_states.view(bsz, q_len, -1, head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, head_dim).transpose(1, 2)

        position_embeddings = self._captured_qk.get("position_embeddings", position_embeddings)
        cos, sin = position_embeddings
        rope_parameters = getattr(attn.config, "rope_parameters", None)
        rope_scaling = getattr(attn.config, "rope_scaling", None)
        mrope_section = (rope_parameters.get("mrope_section") if isinstance(rope_parameters, dict) else None)
        if mrope_section is None and isinstance(rope_scaling, dict):
            mrope_section = rope_scaling.get("mrope_section")
        if mrope_section is not None:
            query_states, key_states = apply_multimodal_rotary_pos_emb(
                query_states,
                key_states,
                cos,
                sin,
                mrope_section,
            )
        else:
            query_states, key_states = apply_llama_rotary_pos_emb(query_states, key_states, cos, sin)

        num_attention_heads = getattr(attn.config, "num_attention_heads", query_states.shape[1])
        num_key_value_heads = getattr(attn.config, "num_key_value_heads", key_states.shape[1])
        groups = num_attention_heads // num_key_value_heads
        if groups > 1:
            key_states = key_states.repeat_interleave(groups, dim=1)
        if int(text_mask.sum().item()) == 0:
            return visual_mask.nonzero(as_tuple=True)[0][:num_keep]

        k_vis = key_states[:, :, visual_mask, :]
        if self.attention_normalization == "full_key":
            # Official full attention softmax precedes head averaging and the
            # visual-column slice (FastV HF modeling_llama.py:1074-1082).
            q_last = query_states[:, :, -1:, :]
            scores = torch.matmul(q_last, key_states.transpose(-2, -1)) * attn.scaling
            mask = self._captured_qk.get("attention_mask")
            if isinstance(mask, torch.Tensor):
                if mask.ndim != 4 or mask.shape[-1] < q_len:
                    raise ValueError("FastV requires native additive four-dimensional causal attention mask")
                last_mask = mask[..., -1:, :q_len].to(scores.device)
                if last_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~last_mask, float("-inf"))
                else:
                    scores = scores + last_mask
            # Last prefill query causally attends every prefix key when the
            # native eager/SDPA implementation elides its all-valid last row.
            attn_probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
            importance = attn_probs.mean(dim=1)[0, 0, visual_mask]
        elif self.score_mode == "last_token":
            q_last = query_states[:, :, -1:, :]
            scores = torch.matmul(q_last, k_vis.transpose(-2, -1)) * attn.scaling
            attn_probs = torch.softmax(scores.float(), dim=-1)
            importance = attn_probs.mean(dim=(0, 1, 2))
        elif self.score_mode == "last_k":
            k = min(self.score_k, query_states.shape[2])
            q_last_k = query_states[:, :, -k:, :]
            scores = torch.matmul(q_last_k, k_vis.transpose(-2, -1)) * attn.scaling
            attn_probs = torch.softmax(scores.float(), dim=-1)
            importance = attn_probs.mean(dim=(0, 1, 2))
        else:
            q_text = query_states[:, :, text_mask, :]
            scores = torch.matmul(q_text, k_vis.transpose(-2, -1)) * attn.scaling
            importance = scores.float().mean(dim=(0, 1, 2))
        keep_in_vis = importance.topk(num_keep, largest=True).indices.sort().values
        self.stats["visual_attention_scores"] = importance.detach().float().cpu().tolist()

        keep_visual = vis_positions.index_select(0, keep_in_vis)
        return torch.cat([text_positions, keep_visual]).sort().values

    def _slice_seq_tensor(self, tensor: torch.Tensor, keep_positions: torch.Tensor, old_seq_len: int) -> torch.Tensor:
        dims = []
        if tensor.ndim >= 2:
            dims.append(tensor.ndim - 2)
        if tensor.ndim >= 1:
            dims.append(tensor.ndim - 1)
        dims.extend(dim for dim in range(tensor.ndim) if dim not in dims)
        for dim in dims:
            if tensor.shape[dim] == old_seq_len:
                return tensor.index_select(dim, keep_positions.to(tensor.device))
        return tensor

    def _slice_text_position_ids(
        self,
        text_position_ids: Optional[torch.Tensor],
        keep_positions: torch.Tensor,
        old_seq_len: int,
    ) -> Optional[torch.Tensor]:
        if text_position_ids is None:
            return None
        return self._slice_seq_tensor(text_position_ids, keep_positions, old_seq_len)

    def _slice_causal_masks(
        self,
        causal_mask_mapping: dict[str, Any],
        keep_positions: torch.Tensor,
        old_seq_len: int,
    ) -> dict[str, Any]:
        sliced = {}
        for key, mask in causal_mask_mapping.items():
            if isinstance(mask, torch.Tensor):
                new_mask = mask
                if new_mask.ndim >= 2 and new_mask.shape[-1] == old_seq_len:
                    new_mask = new_mask.index_select(-1, keep_positions.to(new_mask.device))
                if new_mask.ndim >= 2 and new_mask.shape[-2] == old_seq_len:
                    new_mask = new_mask.index_select(-2, keep_positions.to(new_mask.device))
                sliced[key] = new_mask
            else:
                sliced[key] = mask
        return sliced

    def _slice_past_key_values(self, past_key_values, keep_positions: torch.Tensor, layer_idx: int) -> None:
        if past_key_values is None:
            return
        if hasattr(past_key_values, "layers"):
            for cache_layer in past_key_values.layers[: layer_idx + 1]:
                if hasattr(cache_layer, "keys") and isinstance(cache_layer.keys, torch.Tensor):
                    if cache_layer.keys.numel() > 0 and cache_layer.keys.shape[-2] == keep_positions.shape[0]:
                        continue
                    if cache_layer.keys.numel() > 0:
                        pos = keep_positions.to(cache_layer.keys.device)
                        cache_layer.keys = cache_layer.keys.index_select(-2, pos)
                        cache_layer.values = cache_layer.values.index_select(-2, pos)
                        if hasattr(cache_layer, "cumulative_length"):
                            cache_layer.cumulative_length = int(cache_layer.keys.shape[-2])
            return

        if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
            for idx in range(min(layer_idx + 1, len(past_key_values.key_cache))):
                key_cache = past_key_values.key_cache[idx]
                value_cache = past_key_values.value_cache[idx]
                if key_cache is not None and key_cache.numel() > 0:
                    pos = keep_positions.to(key_cache.device)
                    past_key_values.key_cache[idx] = key_cache.index_select(-2, pos)
                    past_key_values.value_cache[idx] = value_cache.index_select(-2, pos)

    def _adjust_rope_deltas(self, pruned_count: int) -> None:
        if pruned_count <= 0 or self._thinker is None:
            return
        rope_deltas = getattr(self._thinker, "rope_deltas", None)
        if isinstance(rope_deltas, torch.Tensor):
            self._thinker.rope_deltas = rope_deltas + pruned_count
