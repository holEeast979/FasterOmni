"""Independent Qwen VTW adapter inspired by Lin et al., AAAI 2025.

Sources: https://arxiv.org/abs/2405.05803 and https://github.com/lzhxmu/VTW.
This implementation preserves original positional embeddings and the visual KV
states of completed early layers. It supports batch-one, unpadded inference with
DynamicCache and full eager/SDPA attention. It copies no upstream VTW code.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import time
from typing import Any, Optional

import torch


@dataclass
class _RequestState:
    input_ids: Optional[torch.Tensor] = None
    visual_mask: Optional[torch.Tensor] = None
    keep_positions: Optional[torch.Tensor] = None
    prompt_length: int = 0
    withdrawn: bool = False
    forward_count: int = 0
    prefill: bool = False


class VTWAdapter:
    """Withdraw visual tokens before decoder layer index K after K full layers.

    completed_full_layers=1 runs layer 0 on the full sequence and withdraws
    immediately before layer 1. K equal to the decoder depth is an identity
    configuration. At least one full layer supplies the original prompt-length
    cache used by Hugging Face generation. A request spans the complete generate
    call; request state is never shared between independent samples.
    """

    def __init__(self, completed_full_layers: int, enabled: bool = True):
        if isinstance(completed_full_layers, bool) or completed_full_layers < 1:
            raise ValueError("completed_full_layers must be an integer >= 1")
        if int(completed_full_layers) != completed_full_layers:
            raise ValueError("completed_full_layers must be an integer")
        self.completed_full_layers = int(completed_full_layers)
        self.enabled = bool(enabled)
        self.stats: dict[str, Any] = {}
        self._handles: list[Any] = []
        self._model = None
        self._owner = None
        self._text_model = None
        self._state: Optional[_RequestState] = None

    def install(self, model):
        if self._handles:
            if model is not self._model:
                raise RuntimeError("VTW is already installed on a different model")
            return self
        text_model, owner = self._resolve_model(model)
        if self.completed_full_layers > len(text_model.layers):
            raise ValueError("completed_full_layers exceeds the decoder depth")
        config = text_model.config
        implementation = getattr(config, "_attn_implementation", "eager")
        if implementation not in {"eager", "sdpa"}:
            raise ValueError("VTW supports eager or SDPA attention only")
        if getattr(text_model, "has_sliding_layers", False) or getattr(config, "use_sliding_window", False):
            raise ValueError("VTW does not support sliding-window attention")
        self._model, self._owner, self._text_model = model, owner, text_model
        self._handles.append(owner.register_forward_pre_hook(self._capture_prompt, with_kwargs=True))
        self._handles.append(text_model.register_forward_pre_hook(self._begin_forward, with_kwargs=True))
        for layer_index, layer in enumerate(text_model.layers):
            if layer_index >= self.completed_full_layers:
                self._handles.append(layer.register_forward_pre_hook(self._layer_hook(layer_index), with_kwargs=True))
        return self

    def uninstall(self):
        if self._state is not None:
            raise RuntimeError("Close the VTW request before uninstalling")
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._model = self._owner = self._text_model = None

    @contextmanager
    def request(self, input_ids=None, visual_mask=None, **metadata):
        if not self._handles:
            raise RuntimeError("Install VTW before opening a request")
        if self._state is not None:
            raise RuntimeError("Concurrent or nested VTW requests are unsupported")
        if metadata:
            raise ValueError(f"Unsupported VTW request metadata: {sorted(metadata)}")
        self._state = _RequestState(input_ids=input_ids, visual_mask=visual_mask)
        self.stats = {
            "method": "vtw",
            "completed_full_layers": self.completed_full_layers,
            "original_vis_tokens": 0,
            "kept_vis_tokens": 0,
            "removed_tokens": 0,
            "withdrawal_count": 0,
            "prune_ms": 0.0,
            "cached_lengths": {},
        }
        try:
            yield self
        finally:
            self._state = None

    def _resolve_model(self, model):
        candidates = [
            (getattr(model, "thinker", None), "model"),
            (getattr(model, "llm", None), "model"),
            (model, "model"),
            (model, None),
        ]
        for owner, child in candidates:
            if owner is None:
                continue
            candidate = getattr(owner, child, None) if child else owner
            if candidate is not None and hasattr(candidate, "layers"):
                family = str(getattr(candidate.config, "model_type", ""))
                minicpm_decoder = (
                    family == "minicpmo" and owner is getattr(model, "llm", None)
                    and type(candidate).__name__ == "Qwen3Model"
                )
                if family not in {"qwen2_5_omni_text", "qwen2", "qwen3", "llama", "vtw_test"} and not minicpm_decoder:
                    raise ValueError(f"Unsupported VTW decoder family: {family}")
                return candidate, owner
        raise ValueError("Cannot locate supported decoder layers")

    def _bound(self, module, args, kwargs):
        return inspect.signature(module.forward).bind_partial(*args, **kwargs)

    def _capture_prompt(self, module, args, kwargs):
        state = self._state
        if state is None or not self.enabled or state.forward_count:
            return
        values = self._bound(module, args, kwargs).arguments
        input_ids = values.get("input_ids")
        if input_ids is not None:
            if state.input_ids is not None and not torch.equal(state.input_ids.to(input_ids.device), input_ids):
                raise ValueError("VTW request input_ids differ from the actual prompt")
            state.input_ids = input_ids

    def _begin_forward(self, module, args, kwargs):
        state = self._state
        if state is None or not self.enabled:
            return
        if module.training:
            raise ValueError("VTW is inference-only; set the model to eval mode")
        values = self._bound(module, args, kwargs).arguments
        sequence = values.get("inputs_embeds")
        if sequence is None:
            sequence = values.get("input_ids")
        if sequence is None or sequence.shape[0] != 1:
            raise ValueError("VTW requires a batch-one input sequence")
        attention_mask = values.get("attention_mask")
        if attention_mask is not None:
            if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
                raise ValueError("VTW requires an unpadded 2D attention mask")
            if not bool(torch.all(attention_mask == 1)):
                raise ValueError("VTW does not support padding")
        cache = values.get("past_key_values", values.get("past_key_value"))
        if cache is not None:
            self._validate_cache(cache)
        state.prefill = state.forward_count == 0
        if state.prefill:
            if cache is not None and cache.get_seq_length() != 0:
                raise ValueError("VTW requires a fresh per-request KV cache")
            self._initialize_mask(sequence.shape[1], sequence.device)
        elif sequence.shape[1] != 1:
            raise ValueError("VTW supports a single prefill followed by one-token decoding")
        elif cache is None:
            raise ValueError("VTW autoregressive decoding requires DynamicCache")
        state.forward_count += 1

    def _initialize_mask(self, prompt_length, device):
        state = self._state
        input_ids = state.input_ids
        if input_ids is None and state.visual_mask is None:
            raise ValueError("VTW requires exact prefill input_ids or explicit request input_ids")
        if input_ids is not None and (input_ids.ndim != 2 or tuple(input_ids.shape) != (1, prompt_length)):
            raise ValueError("VTW input_ids must cover the exact prompt sequence")
        config = getattr(self._owner, "config", self._text_model.config)
        token_ids = [getattr(config, name, None) for name in ("image_token_id", "video_token_id")]
        token_ids = [int(token_id) for token_id in token_ids if token_id is not None]
        detected = None
        if token_ids and input_ids is not None:
            detected = torch.zeros(prompt_length, dtype=torch.bool, device=device)
            for token_id in token_ids:
                detected |= input_ids[0].to(device) == token_id
        mask = state.visual_mask
        if mask is None:
            if detected is None:
                raise ValueError("Visual placeholder IDs or an explicit visual_mask are required")
            mask = detected
        else:
            mask = mask.to(device=device, dtype=torch.bool)
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            if mask.ndim != 1 or mask.numel() != prompt_length:
                raise ValueError("visual_mask must cover the exact prompt sequence")
            if detected is not None and not torch.equal(mask, detected):
                raise ValueError("visual_mask must identify only exact visual placeholders")
        if bool(mask[-1]):
            raise ValueError("The final prompt token must be nonvisual for next-token calibration")
        state.visual_mask = mask
        state.prompt_length = prompt_length
        state.keep_positions = torch.nonzero(~mask, as_tuple=False).flatten()
        count = int(mask.sum().item())
        self.stats["original_vis_tokens"] = count
        self.stats["kept_vis_tokens"] = count

    def _validate_cache(self, cache):
        from transformers.cache_utils import DynamicCache

        if not isinstance(cache, DynamicCache):
            raise ValueError("VTW requires transformers DynamicCache")
        if any("sliding" in type(layer).__name__.lower() for layer in getattr(cache, "layers", [])):
            raise ValueError("VTW does not support sliding-window cache layers")

    def _layer_hook(self, layer_index):
        def hook(module, args, kwargs):
            state = self._state
            if state is None or not self.enabled or not self.stats["original_vis_tokens"]:
                return
            started = time.perf_counter()
            bound = self._bound(module, args, kwargs)
            values = bound.arguments
            hidden_states = values.get("hidden_states")
            if hidden_states is None:
                raise ValueError("Decoder layer has no hidden_states argument")
            cache_name = "past_key_values" if "past_key_values" in values else "past_key_value"
            cache = values.get(cache_name)
            if cache is not None:
                self._validate_cache(cache)
            if state.prefill:
                keep = state.keep_positions.to(hidden_states.device)
                if layer_index == self.completed_full_layers:
                    if state.withdrawn:
                        raise RuntimeError("Visual tokens were withdrawn twice")
                    if hidden_states.shape[1] != state.prompt_length:
                        raise ValueError("Prefill sequence changed before VTW withdrawal")
                    values["hidden_states"] = hidden_states.index_select(1, keep)
                    hidden_states = values["hidden_states"]
                    state.withdrawn = True
                    self.stats["withdrawal_count"] = 1
                    self.stats["kept_vis_tokens"] = 0
                    self.stats["removed_tokens"] = self.stats["original_vis_tokens"]
                elif hidden_states.shape[1] != keep.numel():
                    raise ValueError("Late decoder sequence has an unexpected length")
                position_ids = values.get("position_ids")
                if position_ids is not None:
                    values["position_ids"] = self._slice_positions(position_ids, keep, state.prompt_length)
                position_embeddings = values.get("position_embeddings")
                if position_embeddings is not None:
                    values["position_embeddings"] = tuple(
                        embedding.index_select(-2, keep.to(embedding.device)) for embedding in position_embeddings
                    )
            elif not state.withdrawn:
                raise RuntimeError("Decode reached a late layer without VTW prefill")
            query_length = hidden_states.shape[1]
            past_length = cache.get_seq_length(layer_index) if cache is not None else 0
            values["attention_mask"] = self._causal_mask(hidden_states, past_length)
            if "cache_position" in values:
                values["cache_position"] = torch.arange(
                    past_length, past_length + query_length, device=hidden_states.device
                )
            self.stats["cached_lengths"][layer_index] = int(past_length + query_length)
            self.stats["prune_ms"] += (time.perf_counter() - started) * 1000.0
            return bound.args, bound.kwargs

        return hook

    def _slice_positions(self, positions, keep, original_length):
        if positions.shape[-1] != original_length:
            raise ValueError("Position IDs do not cover the original prefill sequence")
        return positions.index_select(-1, keep.to(positions.device))

    def _causal_mask(self, hidden_states, past_length):
        query_length = hidden_states.shape[1]
        key_length = int(past_length) + query_length
        queries = torch.arange(query_length, device=hidden_states.device) + int(past_length)
        keys = torch.arange(key_length, device=hidden_states.device)
        blocked = keys.unsqueeze(0) > queries.unsqueeze(1)
        mask = torch.zeros((query_length, key_length), dtype=hidden_states.dtype, device=hidden_states.device)
        mask.masked_fill_(blocked, torch.finfo(hidden_states.dtype).min)
        return mask.unsqueeze(0).unsqueeze(0)
