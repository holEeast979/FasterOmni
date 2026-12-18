from __future__ import annotations

from .common import UnsupportedInterfaceError


def create_plugin(name: str, *, keep_ratio: float = 0.7, audio_keep_ratio: float = 0.7,
                  vtw_layers: int = 19, omnizip_mode: str = "joint", max_pairwise_bytes: int = 512 * 1024 * 1024):
    if name in {"baseline", "current"}:
        return None
    if name == "vtw":
        from .vtw import VTWAdapter

        return VTWAdapter(completed_full_layers=vtw_layers)
    from .qwen_bridge import QwenTokenBridge

    if name == "divprune":
        from baselines.divprune.divprune import DivPruneSelector

        return QwenTokenBridge(DivPruneSelector(keep_ratio=keep_ratio, max_pairwise_bytes=max_pairwise_bytes))
    if name == "omnizip":
        from baselines.omnizip.omnizip import OmniZipSelector

        return QwenTokenBridge(OmniZipSelector(visual_keep_ratio=keep_ratio, audio_keep_ratio=audio_keep_ratio,
                                             mode=omnizip_mode, max_pairwise_bytes=max_pairwise_bytes))
    raise UnsupportedInterfaceError(f"Unknown plugin: {name}")
