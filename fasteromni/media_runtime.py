"""One CPU media-runtime logging policy for direct and isolated preparation.

PyAV16.1 upstream source is archived at
local_dependency_sources/av_logging_v16_1_0.pyx, lines27-32. It recommends
restore_default_callback() for multithreaded workflows. FFmpeg's native C
stderr callback avoids acquiring Python's GIL from codec worker threads.
torchvision.io imports av and calls set_level(ERROR), which reinstalls the
Python callback. Apply this policy after any relevant late dependency import.
"""
from __future__ import annotations

import importlib


def configure_media_runtime(*, preload_video_dependencies: bool = False) -> dict:
    """Use public PyAV APIs, keeping FFmpeg diagnostics on native C stderr.

    CPU pipeline/worker entry points preload their video dependencies before
    applying this policy. Direct PyAV operations also reapply it immediately
    before opening a container. This operation is idempotent and process-local.
    It never loads model weights or initializes CUDA.
    """
    preloaded = []
    if preload_video_dependencies:
        for name in ("qwen_omni_utils.v2_5.vision_process", "torchvision.io"):
            importlib.import_module(name)
            preloaded.append(name)
    import av
    logging = av.logging
    if not all(hasattr(logging, name) for name in ("restore_default_callback", "set_libav_level", "ERROR")):
        raise RuntimeError("CPU media preparation requires public PyAV native-callback/log-level APIs")
    logging.restore_default_callback()
    logging.set_libav_level(logging.ERROR)
    return {"policy": "ffmpeg_native_c_callback", "av_version": av.__version__,
            "libav_level": int(logging.ERROR), "preloaded_modules": preloaded}
