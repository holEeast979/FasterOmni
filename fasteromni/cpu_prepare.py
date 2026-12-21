"""Explicit model-free selector dispatch and request-local media views.

Used inside spawned CPU decoding processes. Actual timestamps/gate routes are
produced by pipeline._prepare_gated; this module transports and validates them.
"""
from __future__ import annotations

import copy
from dataclasses import fields, is_dataclass
import importlib
import numbers
import os
from pathlib import Path
import sys
from collections.abc import Mapping
from types import SimpleNamespace


PIPELINE_PREPARERS = {"_prepare_gated", "_prepare_baseline", "_select_baseline", "_select_naive",
                      "_select_sparse", "_select_uniform_matched_k"}


class CPUPreparationViolation(RuntimeError):
    pass


def assert_cpu_payload(value):
    """Validate without initializing/probing CUDA or copying a CUDA tensor."""
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, (torch.nn.Module, torch.nn.Parameter)):
        raise CPUPreparationViolation("CPU media payload contains a live model/module/parameter")
    if hasattr(value, "device") and hasattr(value, "detach") and hasattr(value, "shape"):
        if getattr(value.device, "type", str(value.device)) != "cpu":
            raise CPUPreparationViolation("CPU media preparation returned a non-CPU tensor")
        if getattr(value, "requires_grad", False) or getattr(value, "grad_fn", None) is not None:
            raise CPUPreparationViolation("CPU media payload contains a model computation graph")
        return
    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            assert_cpu_payload(getattr(value, field.name))
    elif isinstance(value, Mapping):
        for item in value.values():
            assert_cpu_payload(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            assert_cpu_payload(item)
    elif isinstance(value, SimpleNamespace):
        assert_cpu_payload(vars(value))
    elif value is None or isinstance(value, (str, bytes, bool, numbers.Number)):
        return
    elif type(value).__module__.startswith("numpy"):
        if getattr(getattr(value, "dtype", None), "hasobject", False):
            raise CPUPreparationViolation("CPU media payload contains an object-dtype array")
        return
    elif type(value).__module__ == "PIL.Image":
        return
    elif torch is not None and isinstance(value, (torch.dtype, torch.device)):
        return
    else:
        raise CPUPreparationViolation(f"CPU media payload contains an unsupported live object: {type(value).__module__}.{type(value).__name__}")


def execute_selector(selector_name, selector_module, selector_qualname, select_kwargs):
    if selector_name in PIPELINE_PREPARERS:
        from fasteromni import pipeline as pipeline_module

        expected = Path(__file__).resolve().with_name("pipeline.py")
        if Path(pipeline_module.__file__).resolve() != expected:
            raise CPUPreparationViolation(f"Unexpected FasterOmni pipeline source: {pipeline_module.__file__}")
        SparseInferencePipeline = pipeline_module.SparseInferencePipeline
        from .media_runtime import configure_media_runtime
        # torchvision's first import reinstalls PyAV's Python callback. Finish
        # all real video dependency imports, then restore native C diagnostics
        # for each actual preparation task. Generic protocol fixtures stay light.
        configure_media_runtime(preload_video_dependencies=True)
        pipeline = SparseInferencePipeline(prefetch_capacity=0)
        def gpu_forbidden(*args, **kwargs):
            raise CPUPreparationViolation("CPU preparation attempted model loading or GPU consumption")
        pipeline.load_model = gpu_forbidden
        pipeline._run_inference = gpu_forbidden
        if hasattr(pipeline, "consume_prepared"):
            pipeline.consume_prepared = gpu_forbidden
        selector = getattr(pipeline, selector_name)
        result = selector(**select_kwargs)
        if pipeline._model is not None:
            raise CPUPreparationViolation("CPU preparation populated a model instance")
    else:
        if "<locals>" in selector_qualname:
            raise CPUPreparationViolation("CPU selector callable must have a top-level import identity")
        module = importlib.import_module(selector_module)
        selector = module
        for part in selector_qualname.split("."):
            selector = getattr(selector, part)
        result = selector(**select_kwargs)
    assert_cpu_payload(result)
    actual_path = getattr(result, "video_path", None)
    expected_path = select_kwargs.get("video_path")
    if actual_path is not None and expected_path is not None and os.path.abspath(str(actual_path)) != os.path.abspath(str(expected_path)):
        raise CPUPreparationViolation("CPU prepared media identity differs from the requested video")
    return result


def clone_prepared_for_question(result, video_path, question):
    """Keep shared CPU pixels read-only; copy each question's mutable state."""
    actual_path = getattr(result, "video_path", None)
    if actual_path is not None and os.path.abspath(str(actual_path)) != os.path.abspath(str(video_path)):
        raise CPUPreparationViolation("Prefetch result belongs to a different video")
    result_copy = copy.copy(result)
    if hasattr(result_copy, "metadata"):
        result_copy.metadata = copy.deepcopy(result.metadata)
    if hasattr(result_copy, "conversation"):
        conversation = copy.deepcopy(result.conversation)
        found_text = False
        for message in conversation:
            for part in message.get("content", []):
                if isinstance(part, dict) and part.get("type") == "text":
                    part["text"] = str(question)
                    found_text = True
        if not found_text:
            conversation.append({"role": "user", "content": [{"type": "text", "text": str(question)}]})
        result_copy.conversation = conversation
    return result_copy
