"""Model-specific loading, input preparation, and generation contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import hashlib
import json
from os import PathLike
from pathlib import Path
from typing import Any

import torch

from .minicpm_backend import generate_minicpmo, is_minicpmo_model, load_minicpmo_model, prepare_minicpmo_inputs
from .time_alignment import align_encoded_inputs
from .token_plugins.common import exact_token_masks


@dataclass
class PreparedModelInputs:
    inputs: Any
    visual_mask: torch.Tensor | None
    audio_mask: torch.Tensor | None
    visual_tokens: int
    audio_tokens: int
    total_tokens: int
    positions: torch.Tensor | None = None
    delta: torch.Tensor | None = None
    time_metadata: dict[str, Any] = field(default_factory=dict)
    use_native_time_hook: bool = False
    request_masks: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationOutput:
    output_text: str
    generated_tokens: int
    generated_token_ids: list[int] | None = None


class ModelBackend(ABC):
    """Adapt a model checkpoint and loaded model to the pipeline's media contract."""

    name: str
    default_vtw_layers: int = 19

    @abstractmethod
    def matches(self, model_or_dir) -> bool:
        """Recognize both a checkpoint identifier/path and a loaded model."""

    @abstractmethod
    def load_model(self, model_dir, dtype) -> tuple[Any, Any, Any]:
        """Return model, processor, and an optional audio extractor."""

    @abstractmethod
    def prepare_inputs(self, model, processor, selected, question: str) -> PreparedModelInputs:
        """Convert selected media and a question into one decoder request."""

    @abstractmethod
    def generate(self, model, processor, inputs, *, max_new_tokens: int) -> GenerationOutput:
        """Generate and decode the answer."""

    def encoder_cache_config(self, model) -> dict[str, Any] | None:
        """Return compatible encoder hook paths and signature mode, if supported."""
        return None

    def capture_generation(self, model, evidence, digest):
        """Optionally capture evaluator evidence at the generation call boundary."""
        return nullcontext()

    def generation_evidence(self, time_metadata):
        if "input_ids_sha256" not in time_metadata or "generated_token_ids" not in time_metadata:
            return {}
        return dict(input_ids_hash=time_metadata["input_ids_sha256"],
                    generated_ids=time_metadata["generated_token_ids"])


class QwenOmniBackend(ModelBackend):
    name = "qwen-omni"

    def matches(self, model_or_dir):
        if isinstance(model_or_dir, (str, PathLike)):
            config_path = Path(model_or_dir) / "config.json"
            if not config_path.is_file():
                return str(model_or_dir).startswith("Qwen/Qwen2.5-Omni")
            return json.loads(config_path.read_text()).get("model_type") == "qwen2_5_omni"
        return (getattr(getattr(model_or_dir, "config", None), "model_type", None) == "qwen2_5_omni"
                or type(model_or_dir).__name__.startswith("Qwen2_5Omni"))

    def load_model(self, model_dir, dtype):
        from transformers import AutoProcessor, Qwen2_5OmniForConditionalGeneration

        processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=dtype, device_map="auto", attn_implementation="sdpa",
            enable_audio_output=False, local_files_only=True).eval()
        if getattr(model, "has_talker", False):
            model.disable_talker()
        extractor = getattr(processor, "feature_extractor", None)
        if extractor is None:
            raise RuntimeError("Checkpoint processor lacks its configured audio feature_extractor")
        return model, processor, extractor

    def prepare_inputs(self, model, processor, selected, question):
        text = processor.apply_chat_template(selected.conversation, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, videos=selected.videos, audio=selected.audio,
                           use_audio_in_video=selected.has_audio, return_tensors="pt", padding=True)
        inputs, positions, delta, metadata = align_encoded_inputs(inputs.to(model.device), model.config, selected.timeline)
        visual, audio = exact_token_masks(inputs["input_ids"], model.config)
        return PreparedModelInputs(
            inputs, visual, audio, int(visual.sum()), int(audio.sum()), int(inputs["input_ids"].shape[1]),
            positions, delta, metadata, use_native_time_hook=True,
            request_masks=dict(visual_mask=None, audio_mask=None),
        )

    def generate(self, model, processor, inputs, *, max_new_tokens):
        output_ids = model.generate(**inputs, thinker_max_new_tokens=max_new_tokens,
                                    do_sample=False, return_audio=False)
        prompt_length = int(inputs["input_ids"].shape[1])
        generated_tokens = max(0, int(output_ids.shape[1]) - prompt_length)
        text = processor.batch_decode(output_ids[:, prompt_length:], skip_special_tokens=True)[0]
        return GenerationOutput(text, generated_tokens)

    def encoder_cache_config(self, model):
        return dict(video="thinker.get_video_features", audio="thinker.get_audio_features", mode="qwen")

    @contextmanager
    def capture_generation(self, model, evidence, digest):
        from unittest.mock import patch

        original = model.generate

        def capture(*args, **kwargs):
            evidence["input_ids_hash"] = digest(kwargs["input_ids"])
            output = original(*args, **kwargs)
            evidence["generated_ids"] = output[0, kwargs["input_ids"].shape[1]:].detach().cpu().tolist()
            return output

        with patch.object(model, "generate", capture):
            yield


class MiniCPMOBackend(ModelBackend):
    name = "minicpmo"
    default_vtw_layers = 22

    def matches(self, model_or_dir):
        return is_minicpmo_model(model_or_dir)

    def load_model(self, model_dir, dtype):
        model, processor = load_minicpmo_model(model_dir, dtype)
        return model, processor, getattr(processor, "audio_processor", None)

    def prepare_inputs(self, model, processor, selected, question):
        inputs, visual, audio, visual_tokens, audio_tokens, total_tokens = prepare_minicpmo_inputs(
            model, processor, selected, question)
        attention_mask = inputs["attention_mask"]
        positions = attention_mask.long().cumsum(-1).sub(1).masked_fill(attention_mask == 0, 1)
        metadata = {
            "policy": "minicpmo_interleaved",
            "position_hash": hashlib.sha256(positions.cpu().numpy().tobytes()).hexdigest(),
            "input_ids_sha256": hashlib.sha256(inputs["input_ids"].cpu().numpy().tobytes()).hexdigest(),
        }
        return PreparedModelInputs(inputs, visual, audio, visual_tokens, audio_tokens, total_tokens,
                                   positions=positions, time_metadata=metadata)

    def generate(self, model, processor, inputs, *, max_new_tokens):
        text, output_ids = generate_minicpmo(model, processor, inputs, max_new_tokens=max_new_tokens)
        return GenerationOutput(text, output_ids.numel(), output_ids.cpu().tolist())

    def encoder_cache_config(self, model):
        return dict(video="get_vision_embedding", audio="get_audio_embedding", mode="minicpm")


_QWEN_BACKEND = QwenOmniBackend()
_BACKENDS = [MiniCPMOBackend(), _QWEN_BACKEND]


def register_backend(backend: ModelBackend, *, prepend: bool = True) -> None:
    """Register a backend in matching order; names must be unique."""
    if backend.name in list_backends():
        raise ValueError(f"A backend named {backend.name!r} is already registered")
    if prepend:
        _BACKENDS.insert(0, backend)
    else:
        _BACKENDS.append(backend)


def resolve_backend(model_or_dir) -> ModelBackend:
    """Return the first matching backend, using Qwen Omni as the historical fallback."""
    for backend in _BACKENDS:
        if backend.matches(model_or_dir):
            return backend
    return _QWEN_BACKEND


def list_backends() -> tuple[str, ...]:
    return tuple(backend.name for backend in _BACKENDS)
