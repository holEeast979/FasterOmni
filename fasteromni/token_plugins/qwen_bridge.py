from __future__ import annotations

from contextlib import contextmanager, ExitStack
import functools
import hashlib
import inspect
import time
from typing import Any

import torch

from .common import PluginNotReadyError, RequestContext, UnsupportedInterfaceError, exact_token_masks, validate_compression


class QwenTokenBridge:
    def __init__(self, selector: Any, *, allow_text_test_model: bool = False, max_audio_cache_entries: int = 64):
        self.selector = selector
        self.allow_text_test_model = allow_text_test_model
        self.max_audio_cache_entries = max_audio_cache_entries
        self.model = None
        self.thinker = None
        self.text_model = None
        self._handles = []
        self._original_generates = []
        self._active = False
        self._context = None
        self._prefilled = False
        self._decode_position = None
        self._decode_steps = 0
        self._audio_cache = {}
        self.stats = {}

    def install(self, model: Any) -> None:
        if self.model is not None:
            raise UnsupportedInterfaceError("Bridge is already installed")
        thinker = getattr(model, "thinker", model)
        native = type(thinker).__name__ == "Qwen2_5OmniThinkerForConditionalGeneration"
        if not native and not (self.allow_text_test_model and type(thinker).__name__ == "Qwen2ForCausalLM"):
            raise UnsupportedInterfaceError("Supported production adapter: Qwen2.5-Omni Thinker; other models need an explicit adapter")
        text_model = getattr(thinker, "model", None)
        if text_model is None or not hasattr(text_model, "layers"):
            raise UnsupportedInterfaceError("Thinker has no recognized decoder model")
        parameters = inspect.signature(text_model.forward).parameters
        required = {"inputs_embeds", "attention_mask", "position_ids", "past_key_values", "cache_position"}
        if not required.issubset(parameters):
            raise UnsupportedInterfaceError("Unknown decoder forward interface")
        text_config = getattr(thinker.config, "text_config", thinker.config)
        if getattr(text_config, "use_sliding_window", False):
            raise UnsupportedInterfaceError("Sliding-window attention is unsupported")
        if getattr(text_config, "_attn_implementation", "eager") not in {"eager", "sdpa", "flash_attention_2"}:
            raise UnsupportedInterfaceError("Unknown attention backend")
        self.model = model
        self.thinker = thinker
        self.text_model = text_model
        self._native = native
        self._handles.append(thinker.register_forward_pre_hook(self._capture_request, with_kwargs=True))
        self._handles.append(text_model.register_forward_pre_hook(self._before_text_model, with_kwargs=True))
        self._handles.append(text_model.register_forward_hook(self._after_text_model, with_kwargs=True))
        for target in {model, thinker}:
            original_generate = target.generate

            def make_generate(original, owner):
                @functools.wraps(original)
                def checked_generate(*args, **kwargs):
                    if self._active:
                        config = kwargs.get("thinker_generation_config", kwargs.get("generation_config"))
                        if config is None:
                            config = getattr(owner, "generation_config", None)
                        do_sample = kwargs.get("thinker_do_sample", kwargs.get("do_sample", getattr(config, "do_sample", False)))
                        beams = kwargs.get("thinker_num_beams", kwargs.get("num_beams", getattr(config, "num_beams", 1)))
                        if beams is None:
                            beams = 1
                        if do_sample or beams != 1:
                            raise UnsupportedInterfaceError("Only greedy generation with num_beams=1 is supported")
                        if hasattr(owner, "thinker") and kwargs.get("return_audio") is not False:
                            raise UnsupportedInterfaceError("Omni outer generate requires return_audio=False")
                    return original(*args, **kwargs)
                return checked_generate

            target.generate = make_generate(original_generate, target)
            self._original_generates.append((target, original_generate))
        try:
            if getattr(self.selector, "mode", None) in {"joint", "visual_only"}:
                self._install_audio_capture()
        except Exception:
            self.uninstall()
            raise

    def uninstall(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for target, original in self._original_generates:
            target.generate = original
        self._original_generates.clear()
        self.model = None
        self.thinker = None
        self.text_model = None
        self._active = False
        self._context = None

    def clear_audio_cache(self) -> None:
        self._audio_cache.clear()

    def get_audio_input_signature(self):
        """Current native audio signature, available inside an active request."""
        return self._context.metadata.get("audio_signature") if self._context is not None else None

    def get_audio_importance(self):
        """Detached copy of current real Q/K importance, preserving cache purity."""
        scores = self._context.audio_importance if self._context is not None else None
        return scores.detach().clone() if scores is not None else None

    @contextmanager
    def request(self, input_ids=None, visual_mask=None, *, media_identity=None, video_grid_thw=None, audio_importance=None, timeline=None, audio_salience_provider=None):
        if self.model is None or self._active:
            raise UnsupportedInterfaceError("Install bridge first and use one request at a time")
        self._active = True
        self._prefilled = False
        self._decode_steps = 0
        self._decode_position = None
        self._context = None
        self._request_values = dict(input_ids=input_ids, visual_mask=visual_mask, media_identity=media_identity,
                                    video_grid_thw=video_grid_thw, audio_importance=audio_importance, timeline=timeline,
                                    audio_salience_provider=audio_salience_provider)
        self._request_stack = ExitStack()
        self.stats = {"plugin": type(self.selector).__name__, "compression_count": 0, "decode_steps": 0,
                      "audio_importance_cache_hit": False, "audio_importance_ms": 0.0}
        previous_rope = getattr(self.thinker, "rope_deltas", None)
        try:
            yield self
            if not self._prefilled:
                raise UnsupportedInterfaceError("Request completed without a recognized prefill")
        finally:
            try:
                self._request_stack.close()
            finally:
                if hasattr(self.thinker, "rope_deltas"):
                    self.thinker.rope_deltas = previous_rope
                self._active = False
                self._context = None
                self._request_values = {}

    def _bind(self, module, args, kwargs):
        bound = inspect.signature(module.forward).bind_partial(*args, **kwargs)
        return bound.arguments

    def _capture_request(self, module, args, kwargs):
        if not self._active or self._prefilled:
            return
        values = self._bind(module, args, kwargs)
        input_ids = self._request_values["input_ids"]
        if input_ids is None:
            input_ids = values.get("input_ids")
        if input_ids is None:
            raise UnsupportedInterfaceError("Full input_ids are required to identify visual placeholders")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise UnsupportedInterfaceError("Only batch size 1 is supported")
        actual_ids = values.get("input_ids")
        if actual_ids is not None and not torch.equal(input_ids.to(actual_ids.device), actual_ids):
            raise UnsupportedInterfaceError("Requested input_ids differ from the actual native prefill input_ids")
        mask = values.get("attention_mask")
        if mask is not None and (mask.ndim != 2 or not bool(torch.all(mask == 1))):
            raise UnsupportedInterfaceError("Only an unpadded 2-D attention mask is supported")
        if values.get("labels") is not None or module.training:
            raise UnsupportedInterfaceError("Only inference without labels is supported")
        visual_mask, audio_mask = exact_token_masks(input_ids, module.config)
        supplied_mask = self._request_values["visual_mask"]
        if supplied_mask is not None:
            supplied_mask = supplied_mask.to(device=input_ids.device, dtype=torch.bool)
            if supplied_mask.shape != visual_mask.shape or not torch.equal(supplied_mask, visual_mask):
                raise UnsupportedInterfaceError("Supplied visual mask disagrees with exact config token IDs")
        grid = self._request_values["video_grid_thw"]
        if grid is None:
            grid = values.get("video_grid_thw")
        self._context = RequestContext(input_ids=input_ids, visual_mask=visual_mask, audio_mask=audio_mask,
                                       video_grid_thw=grid, media_identity=self._request_values["media_identity"],
                                       audio_importance=self._request_values["audio_importance"], model=self.model)
        from ..time_alignment import build_time_metadata
        timeline = self._request_values.get("timeline")
        metadata = build_time_metadata(timeline, grid, int(audio_mask.sum()), getattr(module.config.vision_config, "spatial_merge_size", 2)) if timeline is not None else None
        if metadata is not None:
            self._context.metadata.update(metadata)
        if getattr(self.selector, "mode", None) == "joint" and not bool(audio_mask.any()):
            raise PluginNotReadyError("OmniZip joint requires real audio inputs and exact audio placeholders")
        if getattr(self.selector, "mode", None) in {"joint", "visual_only"} and bool(audio_mask.any()):
            if not bool(audio_mask.any()) or values.get("input_features") is None:
                raise PluginNotReadyError("OmniZip joint requires real audio inputs and exact audio placeholders")
            if not self._context.media_identity:
                raise PluginNotReadyError("OmniZip joint requires an explicit media_identity for importance/cache alignment")
            features = values["input_features"]
            if features.ndim != 3 or features.shape[0] != 1:
                raise PluginNotReadyError("Joint adapter supports exactly one audio feature sequence")
            signature = (tuple(features.shape), str(features.dtype), self._digest(values.get("feature_attention_mask")),
                         self._digest(values.get("audio_feature_lengths")))
            self._context.metadata["audio_signature"] = signature
            provider = self._request_values.get("audio_salience_provider")
            if provider is not None:
                if self._request_values.get("audio_importance") is not None:
                    raise UnsupportedInterfaceError("An audio auxiliary provider owns real Q/K importance; supplied scores require a standalone request")
                cached_scores = provider.get_audio_aux(self._context.media_identity, signature)
                if cached_scores is not None:
                    self._context.audio_importance = cached_scores
                    self.stats["audio_importance_cache_hit"] = True
                else:
                    self._request_stack.enter_context(provider.require_audio_aux(self._context.media_identity, signature))
                cached = None
            else:
                cached = self._audio_cache.get(self._context.media_identity)
            if cached is not None:
                if cached[0] != signature:
                    raise UnsupportedInterfaceError("media_identity reused with different audio metadata")
                self._context.audio_importance = cached[1]
                self.stats["audio_importance_cache_hit"] = True

    @staticmethod
    def _digest(tensor):
        if tensor is None:
            return None
        if not torch.is_tensor(tensor):
            raise UnsupportedInterfaceError("Expected tensor audio metadata")
        return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    def _install_audio_capture(self):
        if not self._native:
            raise PluginNotReadyError("Joint audio capture is implemented only for the native Qwen2.5-Omni audio tower")
        tower = getattr(self.thinker, "audio_tower", None)
        if tower is None or not getattr(tower, "layers", None):
            raise PluginNotReadyError("Unrecognized audio tower")
        attention = tower.layers[-1].self_attn
        required = {"q_proj", "k_proj", "num_heads"}
        if not all(hasattr(attention, key) for key in required):
            raise PluginNotReadyError("Unrecognized last-layer audio attention interface")
        self._handles.append(attention.register_forward_pre_hook(self._capture_audio, with_kwargs=True))

    def _capture_audio(self, module, args, kwargs):
        if not self._active or self._context is None or self._context.audio_importance is not None:
            return
        values = self._bind(module, args, kwargs)
        hidden = values.get("hidden_states")
        if hidden is None or hidden.ndim != 2:
            raise PluginNotReadyError("Expected flattened [audio_sequence, hidden] last-layer audio states")
        from baselines.omnizip.omnizip import compute_audio_importance

        if hidden.is_cuda:
            torch.cuda.synchronize(hidden.device)
        started = time.perf_counter()
        with torch.no_grad():
            query = module.q_proj(hidden).reshape(hidden.shape[0], module.num_heads, -1).permute(1, 0, 2)
            key = module.k_proj(hidden).reshape(hidden.shape[0], module.num_heads, -1).permute(1, 0, 2)
            importance = compute_audio_importance(query, key, pool_pairs=True).detach()
        if hidden.is_cuda:
            torch.cuda.synchronize(hidden.device)
        self.stats["audio_importance_ms"] += (time.perf_counter() - started) * 1000
        self._context.audio_importance = importance
        identity = self._context.media_identity
        provider = self._request_values.get("audio_salience_provider")
        if provider is not None:
            provider.put_audio_aux(identity, self._context.metadata["audio_signature"], importance)
        else:
            if len(self._audio_cache) >= self.max_audio_cache_entries and identity not in self._audio_cache:
                self._audio_cache.pop(next(iter(self._audio_cache)))
            self._audio_cache[identity] = (self._context.metadata["audio_signature"], importance.detach().clone())

    def _before_text_model(self, module, args, kwargs):
        if not self._active:
            return
        values = self._bind(module, args, kwargs)
        from transformers.cache_utils import DynamicCache

        cache = values.get("past_key_values")
        if cache is not None and type(cache) is not DynamicCache:
            raise UnsupportedInterfaceError("Only DynamicCache is supported")
        if values.get("use_cache", True) is False:
            raise UnsupportedInterfaceError("Generation requires use_cache=True")
        if args:
            raise UnsupportedInterfaceError("Decoder must use keyword arguments")
        values = dict(kwargs)
        embeds = values.get("inputs_embeds")
        if embeds is None:
            token_ids = values.get("input_ids")
            if token_ids is None:
                raise UnsupportedInterfaceError("Decoder has neither input IDs nor embeddings")
            embeds = module.get_input_embeddings()(token_ids)
            values["inputs_embeds"] = embeds
            values["input_ids"] = None
        if embeds.ndim != 3 or embeds.shape[0] != 1:
            raise UnsupportedInterfaceError("Only batch size 1 is supported")
        positions = values.get("position_ids")
        if not self._prefilled:
            if cache is not None and cache.get_seq_length() != 0:
                raise UnsupportedInterfaceError("A request must start with an empty cache")
            if self._context is None or self._context.input_ids.shape[1] != embeds.shape[1]:
                raise UnsupportedInterfaceError("Placeholder sequence and prefill embeddings differ")
            if positions is None:
                if self._native:
                    raise UnsupportedInterfaceError("Native Omni prefill must provide original mRoPE coordinates")
                positions = torch.arange(embeds.shape[1], device=embeds.device).unsqueeze(0)
            expected_dims = 3 if self._native else 2
            if positions.ndim != expected_dims or positions.shape[-1] != embeds.shape[1]:
                raise UnsupportedInterfaceError("Unrecognized prefill position IDs")
            final_coordinates = positions[..., -1].reshape(-1)
            if not bool(torch.all(final_coordinates == final_coordinates[0])):
                raise UnsupportedInterfaceError("Final prompt token must have a common text coordinate on all mRoPE axes")
            self._decode_position = int(positions.max()) + 1
            if getattr(self.selector, "mode", None) in {"joint", "visual_only"} and bool(self._context.audio_mask.any()) and self._context.audio_importance is None:
                raise PluginNotReadyError("Audio features require matching Q/K importance; auxiliary refresh returned without it")
            if embeds.is_cuda:
                torch.cuda.synchronize(embeds.device)
            started = time.perf_counter()
            result = validate_compression(self.selector.select(embeds, self._context), embeds, self._context)
            indices = result.keep_indices.to(embeds.device)
            updated = embeds if result.inputs_embeds is None else result.inputs_embeds.to(embeds.device)
            values["inputs_embeds"] = updated.index_select(1, indices)
            values["input_ids"] = None
            values["position_ids"] = positions.to(embeds.device).index_select(-1, indices)
            values["attention_mask"] = torch.ones((1, indices.numel()), dtype=torch.long, device=embeds.device)
            values["cache_position"] = torch.arange(indices.numel(), device=embeds.device)
            if embeds.is_cuda:
                torch.cuda.synchronize(embeds.device)
            kept_visual = int(self._context.visual_mask.to(indices.device)[indices].sum())
            self.stats.update(result.metadata)
            self.stats.update(original_sequence_length=int(embeds.shape[1]), kept_sequence_length=int(indices.numel()),
                              original_vis_tokens=int(self._context.visual_mask.sum()), kept_vis_tokens=kept_visual,
                              compression_ms=(time.perf_counter() - started) * 1000,
                              compression_count=1, kept_indices=indices.detach().cpu().tolist())
            self._prefilled = True
        else:
            if cache is None or embeds.shape[1] != 1:
                raise UnsupportedInterfaceError("Only cached one-token greedy decode steps are supported")
            length = cache.get_seq_length()
            values["cache_position"] = torch.arange(length, length + 1, device=embeds.device)
            values["attention_mask"] = torch.ones((1, length + 1), dtype=torch.long, device=embeds.device)
            coordinate = self._decode_position + self._decode_steps
            position_shape = (3, 1, 1) if self._native else (1, 1)
            values["position_ids"] = torch.full(position_shape, coordinate, dtype=torch.long, device=embeds.device)
            self._decode_steps += 1
            self.stats["decode_steps"] = self._decode_steps
        return (), values

    def _after_text_model(self, module, args, kwargs, output):
        if not self._active:
            return
        cache = getattr(output, "past_key_values", None)
        if cache is not None:
            self.stats.setdefault("cache_lengths", []).append(int(cache.get_seq_length()))
