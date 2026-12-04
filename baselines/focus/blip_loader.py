"""Minimal immutable SeViLA/AKS imports in a dedicated scorer interpreter.

SeViLA's package __init__ eagerly imports unrelated BLIP2/OPT/T5 models. Here
namespace packages point at the exact vendored sources, and only BLIP ITM's
real dependencies are imported. There are no stubbed third-party APIs.
"""
from __future__ import annotations
import importlib.util
import os
from pathlib import Path
import sys
import types

ROOT = Path(os.environ.get("FASTEROMNI_FOCUS_SOURCE_ROOT", Path(__file__).resolve().parent))


def import_blip_class():
    if "lavis" in sys.modules:
        raise RuntimeError("Dedicated scorer interpreter must start with an empty lavis namespace")
    lavis = ROOT / "vendor/SeViLA/lavis"
    for name, path in (("lavis", lavis), ("lavis.common", lavis / "common"),
                       ("lavis.models", lavis / "models"),
                       ("lavis.models.blip_models", lavis / "models/blip_models")):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        module.__file__ = str(path / "__init__.py")
        sys.modules[name] = module
    from lavis.common.registry import registry
    registry.register_path("library_root", str(lavis))
    registry.register_path("cache_root", str(Path.home() / ".cache/fasteromni/focus"))
    from lavis.models.base_model import BaseModel
    # Real registry decorator imports this public package export for its
    # subclass check, matching SeViLA lavis/models/__init__.py:13.
    sys.modules["lavis.models"].BaseModel = BaseModel
    source = ROOT / "vendor/AKS/blip_image_text_matching.py"
    spec = importlib.util.spec_from_file_location("lavis.models.blip_models.blip_image_text_matching", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.BlipITM


def dependency_probe():
    """Import classes and inspect API only, with zero model construction/weights."""
    import hashlib
    import inspect
    import platform
    import torch
    import transformers
    import timm
    from omegaconf import OmegaConf
    cls = import_blip_class()
    cfg_path = ROOT / "vendor/SeViLA/lavis/configs/models/blip_itm_large.yaml"
    cfg = OmegaConf.load(cfg_path)
    return dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                timm=timm.__version__, class_name=f"{cls.__module__}.{cls.__name__}",
                constructor=str(inspect.signature(cls.__init__)), forward=str(inspect.signature(cls.forward)),
                from_config=str(inspect.signature(cls.from_config)), source_path=str(inspect.getsourcefile(cls)),
                source_sha256=hashlib.sha256(Path(inspect.getsourcefile(cls)).read_bytes()).hexdigest(),
                checkpoint_url=cfg.model.finetuned, default_vit_type=cfg.model.vit_type,
                imported_real_med_class=cls.__module__ in sys.modules,
                model_weights_loaded=False, model_constructed=False, forward_executed=False,
                imported_real_dependencies=True, dedicated_process_required=True)


if __name__ == "__main__":
    import json
    print(json.dumps(dependency_probe(), indent=2))
