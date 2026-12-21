"""Frozen-calibration next-token KL screening inspired by VTW, AAAI 2025.

The official VTW implementation evaluates KL(candidate || reference). We retain
that orientation. This criterion measures output-distribution fidelity and has
no accuracy interpretation. Callbacks run the complete model on the same inputs.
"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import importlib
import json
import math
from pathlib import Path
from typing import Callable, Iterable, Optional

import torch
import torch.nn.functional as functional


@dataclass(frozen=True)
class CalibrationResult:
    candidate_layers: tuple[int, ...]
    mean_kl: tuple[float, ...]
    selected_layer: Optional[int]
    threshold: float
    sample_ids: tuple[str, ...]
    per_sample: tuple[dict, ...]
    criterion: str = "KL(candidate_next_token || reference_next_token)"
    target: str = "full_visual_withdrawal"


def next_token_kl(reference_logits: torch.Tensor, candidate_logits: torch.Tensor) -> float:
    """Return KL(candidate || reference) for one final-prompt vocabulary row."""
    if reference_logits.ndim != 1 or candidate_logits.ndim != 1:
        raise ValueError("Expected final-prompt next-token logits with shape [vocab]")
    if reference_logits.shape != candidate_logits.shape:
        raise ValueError("Reference and candidate vocabulary dimensions differ")
    if reference_logits.numel() == 0:
        raise ValueError("The next-token vocabulary is empty")
    if not torch.isfinite(reference_logits).all() or not torch.isfinite(candidate_logits).all():
        raise ValueError("Non-finite output logits cannot be calibrated")
    reference_log_probs = functional.log_softmax(reference_logits.to(device="cpu", dtype=torch.float64), dim=-1)
    candidate_log_probs = functional.log_softmax(candidate_logits.to(device="cpu", dtype=torch.float64), dim=-1)
    divergence = torch.sum(candidate_log_probs.exp() * (candidate_log_probs - reference_log_probs))
    return max(0.0, float(divergence.item()))


@contextmanager
def capture_first_next_token_logits(model):
    """Capture the actual first-prefill LM-head vocabulary outputs during generate.

    A max_new_tokens=1 generation suffices; this hook adds no second tokenizer or
    model pass. Run each reference/trial in a fresh model request and KV cache.
    """
    owners = (getattr(model, "thinker", None), getattr(model, "llm", None), model)
    head = next((owner.lm_head for owner in owners if getattr(owner, "lm_head", None) is not None), None)
    if head is None and hasattr(model, "get_output_embeddings"):
        head = model.get_output_embeddings()
    if head is None:
        raise ValueError("The model has no accessible causal LM head")
    captured = {}

    def capture(module, args, output):
        if "logits" in captured:
            return
        if not isinstance(output, torch.Tensor) or output.ndim != 3 or output.shape[0] != 1:
            raise ValueError("Expected a batch-one [batch, sequence, vocab] LM-head output")
        captured["logits"] = output[0, -1].detach().cpu()

    handle = head.register_forward_hook(capture)
    try:
        yield captured
    finally:
        handle.remove()


def calibrate_layers(
    samples: Iterable[dict],
    candidate_layers: Iterable[int],
    run_baseline: Callable[[dict], torch.Tensor],
    run_candidate: Callable[[dict, int], torch.Tensor],
    threshold: float = 0.003,
    target: str = "full_visual_withdrawal",
) -> CalibrationResult:
    """Choose the earliest enumerated layer with mean frozen-calibration KL < threshold."""
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("KL threshold must be finite and nonnegative")
    if target not in {"full_visual_withdrawal", "partial_visual_pruning"}:
        raise ValueError("Specify full VTW or the partial-pruning adaptation explicitly")
    supplied_layers = list(candidate_layers)
    if any(isinstance(layer, bool) or int(layer) != layer for layer in supplied_layers):
        raise ValueError("Candidate layers must be integer completed_full_layers values")
    layers = tuple(sorted(set(int(layer) for layer in supplied_layers)))
    if not layers or min(layers) < 1:
        raise ValueError("Provide candidate completed_full_layers values >= 1")
    samples = list(samples)
    if not samples:
        raise ValueError("The frozen calibration set is empty")
    sample_ids = tuple(str(sample["sample_id"]) for sample in samples)
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Calibration sample_id values must be unique")
    if any(sample.get("partition") != "calib" for sample in samples):
        raise ValueError("All samples must belong to the frozen calib partition")
    if any(not sample.get("video_id") for sample in samples):
        raise ValueError("Each calibration sample must identify its video")
    totals = {layer: [] for layer in layers}
    rows = []
    with torch.inference_mode():
        for sample in samples:
            reference = run_baseline(sample)
            for layer in layers:
                divergence = next_token_kl(reference, run_candidate(sample, layer))
                totals[layer].append(divergence)
                rows.append({"sample_id": str(sample["sample_id"]), "video_id": str(sample["video_id"]),
                             "completed_full_layers": layer, "kl": divergence})
    means = tuple(sum(totals[layer]) / len(samples) for layer in layers)
    selected = next((layer for layer, divergence in zip(layers, means) if divergence < threshold), None)
    return CalibrationResult(layers, means, selected, threshold, sample_ids, tuple(rows), target=target)


def main():
    parser = argparse.ArgumentParser(description="Frozen-calibration VTW next-token KL screening")
    parser.add_argument("--manifest", required=True, help="JSONL samples with sample_id, video_id, partition=calib")
    parser.add_argument("--runner", required=True, help="module:factory returning baseline and candidate callbacks")
    parser.add_argument("--runner-config", required=True, help="JSON file with model/pipeline and input-policy settings")
    parser.add_argument("--test-manifest", help="Optional held-out JSONL manifest for video-disjointness validation")
    parser.add_argument("--layers", required=True, help="Comma-separated completed_full_layers values")
    parser.add_argument("--threshold", type=float, default=0.003)
    parser.add_argument("--target", choices=("full_visual_withdrawal", "partial_visual_pruning"), default="full_visual_withdrawal")
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    samples = [json.loads(line) for line in Path(arguments.manifest).read_text().splitlines() if line.strip()]
    if arguments.test_manifest:
        test_samples = [json.loads(line) for line in Path(arguments.test_manifest).read_text().splitlines() if line.strip()]
        if any(not sample.get("video_id") for sample in test_samples):
            raise ValueError("Each held-out sample must identify its video")
        overlap = {str(sample.get("video_id")) for sample in samples} & {str(sample["video_id"]) for sample in test_samples}
        if overlap:
            raise ValueError(f"Calibration/test videos overlap: {sorted(overlap)}")
    module_name, factory_name = arguments.runner.split(":", 1)
    callbacks = getattr(importlib.import_module(module_name), factory_name)(arguments)
    result = calibrate_layers(samples, [int(value) for value in arguments.layers.split(",")],
                              callbacks["baseline"], callbacks["candidate"], arguments.threshold, arguments.target)
    Path(arguments.output).parent.mkdir(parents=True, exist_ok=True)
    Path(arguments.output).write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"selected_layer": result.selected_layer, "sample_count": len(samples), "mean_kl": result.mean_kl}))


if __name__ == "__main__":
    main()
