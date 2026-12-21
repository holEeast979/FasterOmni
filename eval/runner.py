"""Run the main comparison or n_floor sweep on a frozen question manifest."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import os

from .arm_config import GENERALIZATION_ARMS, MAIN_ARMS, Arm, cohort_rows
from .experiment import EXP_ROOT, DATASET_COUNTS, read_rows, write_json


BASELINE_ARMS = (
    Arm("fastv_k2_r50", token_module="fastv", visual_keep_ratio=.5,
        method_label="FastV_K2_R50_fullkey_attention_pending_GPU_parity"),
    Arm("focus32", selector="focus", method_label="pinned_FOCUS_BLIP_ITM_32cap"),
    Arm("omnizip_joint_audio", token_module="omnizip_joint", cohort="audio368",
        visual_keep_ratio=.4, audio_keep_ratio=.7,
        method_label="OmniZip_joint_official_eval_keepV04_A07_adapter_GPU_wrapper_parity_pending"),
    Arm("fasteromni_off", selector="gated", token_module="vtw",
        method_label="FasterOmni_VTW19_request_reuse_off"),
    Arm("fasteromni_full", selector="gated", token_module="vtw", input_reuse=True,
        async_prefetch=True, encoder_reuse=True, method_label="FasterOmni_VTW19_full_video_queue"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("FASTEROMNI_MEDIA_ROOT", EXP_ROOT / "datasets")))
    parser.add_argument("--manifest", type=Path, default=EXP_ROOT / "data/expanded_holdout.jsonl")
    parser.add_argument("--model", default=os.environ.get("FASTEROMNI_MODEL", "Qwen/Qwen2.5-Omni-7B"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--focus-config", type=Path)
    parser.add_argument("--suite", choices=["main", "pareto"], default="main")
    parser.add_argument("--arms", nargs="+", help="Select a subset of named evaluation arms")
    parser.add_argument("--vtw-layers", type=int, help="Override the number of full decoder layers for VTW arms")
    parser.add_argument("--dataset", choices=DATASET_COUNTS)
    parser.add_argument("--limit", type=int, help="Limit questions for a small GPU smoke run")
    parser.add_argument("--warmup-manifest", type=Path, default=EXP_ROOT / "data/smoke_18.jsonl")
    args = parser.parse_args()
    if args.vtw_layers is not None and args.vtw_layers < 1:
        parser.error("--vtw-layers must be positive")
    all_arms = {arm.name: arm for arm in (*MAIN_ARMS, *BASELINE_ARMS, *GENERALIZATION_ARMS)}
    arm_names = args.arms or (
        ["qwen_uniform32", "fastv_k2_r50", "focus32", "omnizip_joint_audio",
         "fasteromni_off", "fasteromni_full", "fasteromni_off_nf24", "fasteromni_full_nf24"] if args.suite == "main"
        else ["qwen_uniform32", "fastv_k2_r50", "focus32", "omnizip_joint_audio",
              "fasteromni_off_nf24", "fasteromni_full_nf0",
              "fasteromni_full_nf16", "fasteromni_full_nf18",
              "fasteromni_full_nf20", "fasteromni_full_nf24"])
    if set(arm_names) - all_arms.keys():
        parser.error("Unknown arms: " + ", ".join(sorted(set(arm_names) - all_arms.keys())))
    if "focus32" in arm_names and args.focus_config is None:
        if args.arms is not None:
            parser.error("--focus-config is required for the FOCUS arm")
        arm_names.remove("focus32")
        print("Skipping focus32 because --focus-config was not provided")

    def resolve_media(row):
        row = dict(row)
        path = Path(row["video_path"])
        row["video_path"] = str((args.data_root / path).resolve())
        return row

    dataset = args.dataset or ("Video-MME" if args.suite == "pareto" else None)
    source_rows = read_rows(args.manifest)
    rows = [resolve_media(row) for row in source_rows if dataset is None or row["dataset"] == dataset]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        rows = rows[:args.limit]
    if not rows:
        parser.error("The selected question cohort is empty")
    warmup = next((resolve_media(row) for row in read_rows(args.warmup_manifest) if row["audio_present"]), None)
    media = {row["video_path"] for row in rows}
    if warmup:
        media.add(warmup["video_path"])
    missing = sorted(path for path in media if not Path(path).is_file())
    if missing:
        parser.error(f"Missing {len(missing)} video files, including {missing[0]}. Set --data-root.")
    from .evaluator import Evaluator, RealRuntime
    summaries = {}
    identity_arms = {"fasteromni_off_nf24", "fasteromni_full_nf24"}
    audit = (Evaluator(args.output_dir, None, scope="GPU benchmark")
             if identity_arms.issubset(arm_names) else None)
    for name in arm_names:
        arm = all_arms[name]
        if args.vtw_layers is not None and arm.token_module == "vtw":
            arm = replace(arm, vtw_layers=args.vtw_layers,
                          method_label=arm.method_label.replace("VTW19", f"VTW{args.vtw_layers}"))
        summaries[name] = {}
        for group in ([dataset] if dataset else DATASET_COUNTS):
            selected = cohort_rows([row for row in rows if row["dataset"] == group], arm.cohort)
            if not selected:
                continue
            destination = args.output_dir / "formal" / group / name
            destination.mkdir(parents=True, exist_ok=False)
            runtime = RealRuntime(args.model, focus_config=args.focus_config)
            try:
                evaluator = Evaluator(destination, runtime, scope="GPU benchmark", warmup_sample=warmup)
                summary = evaluator.run_arm(arm, selected)
                if audit is not None and name in identity_arms:
                    audit.rows.extend(evaluator.rows)
                if summary["errors"]:
                    raise RuntimeError(f"{name} on {group} returned {summary['errors']} errors")
                summaries[name][group] = summary
                print(f"{name} / {group}: {summary['correct']}/{summary['planned']} correct, "
                      f"{summary['arm_wall_ms']/1000:.3f}s", flush=True)
            finally:
                runtime.close()
    if audit is not None:
        try:
            audit.verify_identity_pairs(report=False)
        finally:
            write_json(args.output_dir / "identity_pairs.json", audit.identity_pairs)
    write_json(args.output_dir / "SUMMARY.json", summaries)


if __name__ == "__main__":
    main()
