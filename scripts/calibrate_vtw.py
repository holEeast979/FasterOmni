#!/usr/bin/env python3
"""Screen decoder layers on a frozen JSONL calibration split."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_manifest(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify_video_disjointness(samples, test_samples, data_root):
    def video_keys(rows):
        paths = {(data_root / row[key]).resolve()
                 for row in rows for key in ("video_path", "canonical_video_path") if row.get(key)}
        ids = {str(row["video_id"]) for row in rows if row.get("video_id")}
        return paths, ids

    calibration_paths, calibration_ids = video_keys(samples)
    test_paths, test_ids = video_keys(test_samples)
    overlap = sorted(map(str, calibration_paths & test_paths)) + sorted(calibration_ids & test_ids)
    if overlap:
        raise ValueError("Calibration and test videos overlap: " + ", ".join(overlap))


def default_candidate_layers(depth):
    return sorted({max(1, round(depth * 0.25)), max(1, round(depth * 0.4)),
                   *range(max(1, depth // 2), depth + 1)})


def summarize_calibration(result, sample_rows):
    datasets = {row["dataset"] for row in sample_rows if row["dataset"]}
    if datasets and any(not row["dataset"] for row in sample_rows):
        raise ValueError("Provide the dataset for every calibration sample or omit it for all samples")
    by_video = defaultdict(lambda: defaultdict(list))
    by_dataset = defaultdict(lambda: defaultdict(list))
    for row in sample_rows:
        layer = row["completed_full_layers"]
        by_video[layer][row["video_id"]].append(row["kl"])
        if row["dataset"]:
            by_dataset[layer][row["dataset"]].append(row["kl"])
    layers = result.candidate_layers
    per_dataset = {dataset: [mean(by_dataset[layer][dataset]) for layer in layers]
                   for dataset in sorted(datasets)}
    macro = [mean(values) for values in zip(*per_dataset.values())] if per_dataset else None
    primary_means = macro if macro is not None else result.mean_kl
    summary = asdict(result)
    summary.pop("per_sample")
    summary.update(
        selected_layer=next((layer for layer, value in zip(layers, primary_means)
                             if value <= result.threshold), None),
        selected_layer_sample_mean=result.selected_layer,
        sample_mean_kl=result.mean_kl,
        dataset_macro_mean_kl=macro,
        per_dataset_mean_kl=per_dataset,
        macro_video_mean_kl=[mean(mean(values) for values in by_video[layer].values()) for layer in layers],
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/calib_25.jsonl",
                        help="JSONL with sample_id, video_id, partition=calib, video_path and question")
    parser.add_argument("--test-manifest", type=Path, default=ROOT / "data/expanded_holdout.jsonl",
                        help="Held-out JSONL for calibration/test video disjointness checks")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--candidate-layers", nargs="+", help="Full layer counts, separated by commas or spaces")
    parser.add_argument("--threshold", type=float, default=0.003)
    parser.add_argument("--n-min", type=int, default=4)
    parser.add_argument("--n-floor", type=int, default=24)
    args = parser.parse_args()
    if args.n_min < 1 or args.n_floor < 0:
        parser.error("Provide a positive --n-min and nonnegative --n-floor")
    samples = read_manifest(args.manifest)
    try:
        verify_video_disjointness(samples, read_manifest(args.test_manifest), args.data_root)
    except ValueError as error:
        parser.error(str(error))
    from fasteromni.pipeline import SparseInferencePipeline
    from fasteromni.token_plugins.calibration import calibrate_layers, capture_first_next_token_logits
    from fasteromni.token_plugins.vtw import VTWAdapter

    for sample in samples:
        if "sample_id" not in sample and "id" in sample:
            sample["sample_id"] = sample["id"]
        sample["video_path"] = str((args.data_root / sample["video_path"]).resolve())
    with SparseInferencePipeline(model_dir=args.model, dtype="bf16", prefetch_capacity=0) as pipe:
        pipe.load_model()
        decoder, _ = VTWAdapter(1)._resolve_model(pipe._model)
        depth = len(decoder.layers)
        layers = (list(map(int, ",".join(args.candidate_layers).split(","))) if args.candidate_layers
                  else default_candidate_layers(depth))
        if any(layer < 1 or layer > depth for layer in layers):
            parser.error(f"--candidate-layers values must be between 1 and {depth}")

        prepared = None

        def run(sample, layer):
            with capture_first_next_token_logits(pipe._model) as captured:
                result = pipe.consume_prepared(prepared, sample["question"], max_new_tokens=1,
                                               token_module="none" if layer is None else "vtw", vtw_layers=layer)
            if result.error or "logits" not in captured:
                raise RuntimeError(f"Calibration sample {sample['sample_id']}, layer {layer}: "
                                   f"{result.error or 'LM head produced no logits'}")
            return captured["logits"]

        def reference(sample):
            nonlocal prepared
            video = sample["video_path"]
            prepared = pipe._prefetch_buffer.get(
                video, pipe._prepare_gated, dict(video_path=video, n_min=args.n_min, n_floor=args.n_floor),
            )
            return run(sample, None)

        result = calibrate_layers(samples, layers, reference, run, threshold=args.threshold)
    datasets = {str(sample["sample_id"]): sample.get("dataset") for sample in samples}
    sample_rows = [dict(row, dataset=datasets[row["sample_id"]]) for row in result.per_sample]
    summary = summarize_calibration(result, sample_rows)
    summary.update(model=args.model, n_min=args.n_min, n_floor=args.n_floor, decoder_depth=depth,
                   sample_count=len(samples))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output_dir / "calibration_per_sample.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "video_id", "dataset", "completed_full_layers", "kl"])
        writer.writeheader()
        writer.writerows(sample_rows)
    print(json.dumps(dict(selected_layer=summary["selected_layer"], sample_count=len(samples))))


if __name__ == "__main__":
    main()
