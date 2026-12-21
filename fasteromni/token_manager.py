from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch

from .token_plugins.common import UnsupportedInterfaceError, exact_token_masks
from .token_plugins.factory import create_plugin


class TokenModuleNotApplicable(ValueError):
    pass


@dataclass(frozen=True)
class TokenModuleConfig:
    mode: str = "vtw"
    completed_full_layers: int = 19
    visual_keep_ratio: float = 0.7
    audio_keep_ratio: float = 0.7
    legacy_layer: int = -1
    legacy_score_mode: str = "last_token"
    legacy_score_k: int = 8

    def __post_init__(self):
        if self.mode not in {"none", "vtw", "omnizip_visual", "omnizip_joint", "legacy", "fastv", "divprune"}:
            raise ValueError(f"Unknown token module: {self.mode}")
        if isinstance(self.completed_full_layers, bool) or self.completed_full_layers < 1:
            raise ValueError("VTW completed_full_layers must be a positive integer")
        if int(self.completed_full_layers) != self.completed_full_layers:
            raise ValueError("VTW completed_full_layers must be an integer")
        for value in (self.visual_keep_ratio, self.audio_keep_ratio):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Token retention ratios must be finite and in [0,1]")
        if self.mode == "legacy" and self.legacy_layer < 0:
            raise ValueError("Explicit legacy mode requires a nonnegative prune_layer")


class TokenModuleManager:
    def __init__(self, default_config=None, adapter_factory=None):
        self.default_config = default_config or TokenModuleConfig()
        self.adapter_factory = adapter_factory
        self._active = False

    def resolve(self, *, enable_pruning=False, token_module=None, vtw_layers=None, visual_keep_ratio=None,
                audio_keep_ratio=None, prune_layer=-1, score_mode="last_token", score_k=8):
        mode = token_module if token_module is not None else (self.default_config.mode if enable_pruning else "none")
        if prune_layer >= 0 and mode != "legacy":
            raise ValueError("prune_layer is reserved for explicit token_module='legacy'; one token module per request")
        return TokenModuleConfig(mode=mode,
            completed_full_layers=self.default_config.completed_full_layers if vtw_layers is None else vtw_layers,
            visual_keep_ratio=self.default_config.visual_keep_ratio if visual_keep_ratio is None else visual_keep_ratio,
            audio_keep_ratio=self.default_config.audio_keep_ratio if audio_keep_ratio is None else audio_keep_ratio,
            legacy_layer=prune_layer, legacy_score_mode=score_mode, legacy_score_k=score_k)

    def _adapter(self, config):
        if self.adapter_factory is not None:
            return self.adapter_factory(config)
        if config.mode == "vtw":
            from .token_plugins.vtw import VTWAdapter
            return VTWAdapter(config.completed_full_layers)
        if config.mode == "divprune":
            return create_plugin(config.mode, keep_ratio=config.visual_keep_ratio)
        if config.mode in {"omnizip_visual", "omnizip_joint"}:
            from baselines.omnizip.omnizip import OmniZipSelector
            from .token_plugins.qwen_bridge import QwenTokenBridge
            return QwenTokenBridge(OmniZipSelector(visual_keep_ratio=config.visual_keep_ratio,
                audio_keep_ratio=config.audio_keep_ratio, mode="joint" if config.mode == "omnizip_joint" else "visual_only"))
        return None

    @contextmanager
    def request(self, model, config, inputs, *, timeline=None, media_identity=None, has_audio=False,
                audio_salience_provider=None, visual_mask=None, audio_mask=None):
        if self._active:
            raise RuntimeError("Token module requests are serial; nested or concurrent requests are unsupported")
        if visual_mask is not None and config.mode not in {"none", "vtw"}:
            raise UnsupportedInterfaceError(f"MiniCPM-o does not support the {config.mode} token module")
        if config.mode == "omnizip_joint" and not has_audio:
            raise TokenModuleNotApplicable("OmniZip joint requires an actual selected audio waveform")
        if visual_mask is None:
            visual, audio = exact_token_masks(inputs["input_ids"], model.config)
        else:
            visual, audio = visual_mask, audio_mask
        before_visual = int(visual.sum())
        before_audio = int(audio.sum()) if audio is not None else 0
        stats = dict(token_module=config.mode, applied=config.mode != "none", original_vis_tokens=before_visual,
                     kept_vis_tokens=before_visual, original_audio_tokens=before_audio, audio_tokens_after=before_audio,
                     effective_vtw_completed_layers=config.completed_full_layers if config.mode == "vtw" else None,
                     effective_visual_keep_ratio=config.visual_keep_ratio if config.mode in {"omnizip_visual", "omnizip_joint", "legacy", "fastv", "divprune"} else None,
                     effective_audio_keep_ratio=config.audio_keep_ratio if config.mode == "omnizip_joint" else None)
        self._active = True
        adapter = None
        try:
            if config.mode == "none":
                yield stats
            elif config.mode in {"legacy", "fastv"}:
                from baselines.fastv.token_pruner import TokenPruner
                if config.mode == "fastv":
                    # Pinned official K=2: complete two blocks then retain 50%.
                    # Full-key softmax precedes head averaging and visual slicing.
                    adapter = TokenPruner(model, prune_layer=1, keep_ratio=config.visual_keep_ratio,
                                          score_mode="last_token", attention_normalization="full_key")
                    stats.update(fastv_completed_blocks=2, prune_layer_index=1,
                                 attention_normalization="full_key")
                else:
                    adapter = TokenPruner(model, prune_layer=config.legacy_layer, keep_ratio=config.visual_keep_ratio,
                                          score_mode=config.legacy_score_mode, score_k=config.legacy_score_k)
                adapter.install(visual)
                if config.mode == "fastv":
                    stats["mask_policy"] = "exact_config_visual_ids_protect_audio_text_boundaries"
                    stats["reference_scope"] = "pinned_official_HF_FastV_K2_fullkey_softmax_round_budget"
                else:
                    stats["legacy_mask_policy"] = "exact_config_visual_ids"
                    stats["legacy_reference_scope"] = "historical_pruner_algorithm_with_protected_audio_and_boundaries"
                yield stats
            else:
                adapter = self._adapter(config)
                adapter.install(model)
                if config.mode == "vtw":
                    with adapter.request(input_ids=inputs["input_ids"] if visual_mask is None else None, visual_mask=visual):
                        yield stats
                else:
                    with adapter.request(input_ids=inputs["input_ids"], visual_mask=visual, timeline=timeline,
                                         media_identity=media_identity, audio_salience_provider=audio_salience_provider):
                        yield stats
                    if (config.mode in {"omnizip_visual", "omnizip_joint"}
                            and adapter.stats.get("identity") is not True
                            and adapter.stats.get("guidance_grouping") != "real_time_windows"):
                        raise RuntimeError("OmniZip compression requires explicit real-time window metadata")
        finally:
            try:
                if adapter is not None:
                    stats.update(adapter.stats)
                    adapter.uninstall()
            finally:
                self._active = False
