#!/usr/bin/env python3
"""Run the frozen MiniCPM-o GPU generalization experiment and export its evidence."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import math
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.arm_config import GENERALIZATION_ARMS, MAIN_ARMS
from eval.experiment import AUTH, DATASET_COUNTS, now, read_json, read_rows, rows_by_id, sha, write_json
from tests.support.gpu_shutdown_guard import (
    EXPORT_ACK_TIMEOUT_SECONDS, power_off, verified_export, verified_local_package,
)

BASELINE, CORE, FULL = "qwen_uniform32", "fasteromni_off_nf24", "fasteromni_full_nf24"
PRIMARY = (BASELINE, CORE, FULL)
ARMS = (*PRIMARY, *(arm.name for arm in GENERALIZATION_ARMS))
ARM_CONFIGS = {arm.name: arm for arm in (*MAIN_ARMS, *GENERALIZATION_ARMS)}
HOLDOUT = ROOT / "data/expanded_holdout.jsonl"
CALIBRATION = ROOT / "data/calib_25.jsonl"
WARMUP = ROOT / "data/smoke_18.jsonl"
SMOKE_DATASET = "MVBench"
CALIBRATION_SUMMARY = "calibration_25/calibration_summary.json"


def media_rows(path, data_root):
    return [dict(row, video_path=str((data_root / row["video_path"]).resolve())) for row in read_rows(path)]


def require_media(rows):
    missing = sorted({row["video_path"] for row in rows if not Path(row["video_path"]).is_file()})
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} videos, including {missing[0]}")


def expected_count(dataset, limit):
    return DATASET_COUNTS[dataset] if limit is None else limit


def arm_output(result, dataset, arm, limit):
    return result / ("smoke_2q" if limit is not None else "formal") / dataset / arm


def cohort_samples(dataset, limit, data_root, manifest=None):
    frozen_manifest = WARMUP if limit is not None else HOLDOUT
    if manifest is not None and manifest.resolve() != frozen_manifest:
        raise ValueError(f"This stage requires the frozen {frozen_manifest.name} manifest")
    manifest = frozen_manifest
    return [row for row in media_rows(manifest, data_root) if row["dataset"] == dataset][:limit]


def validate_result_path(result, data_root, model):
    if not result.is_absolute():
        raise ValueError("--result must be an absolute path")
    result = result.resolve()
    protected = [ROOT, data_root.resolve()]
    model_path = Path(model)
    if model_path.exists():
        protected.append(model_path.resolve())
    for path in protected:
        if result.is_relative_to(path) or path.is_relative_to(result):
            raise ValueError(f"--result overlaps protected path {path}")
    return result


def child(args):
    import torch
    from eval.evaluator import Evaluator, RealRuntime

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable")
    rows = cohort_samples(args.dataset, args.limit, args.data_root, args.manifest)
    if len(rows_by_id(rows)) != expected_count(args.dataset, args.limit):
        raise RuntimeError("Frozen cohort size mismatch")
    warmup = next(row for row in media_rows(WARMUP, args.data_root) if row["audio_present"])
    require_media([*rows, warmup])
    destination = arm_output(args.result, args.dataset, args.arm, args.limit)
    destination.mkdir(parents=True, exist_ok=False)
    arm = ARM_CONFIGS[args.arm]
    if arm.token_module == "vtw":
        arm = replace(arm, vtw_layers=args.vtw_layers,
                      method_label=arm.method_label.replace("VTW19", f"VTW{args.vtw_layers}"))
    runtime = RealRuntime(args.model)
    try:
        stage = "smoke_2q" if args.limit is not None else "formal"
        evaluator = Evaluator(destination, runtime, scope="MiniCPM-o 4.5 CUDA", warmup_sample=warmup, stage=stage)
        summary = evaluator.run_arm(arm, rows)
    finally:
        runtime.close()
    summary.update(arm_config=arm.asdict(), gpu=torch.cuda.get_device_name(),
                   rows_sha256=sha(destination / "per_sample.jsonl"))
    write_json(destination / "ARM_SUMMARY.json", summary)
    if summary["errors"]:
        raise RuntimeError(f"{args.dataset}/{args.arm} returned {summary['errors']} errors")


def completed(destination, count, layers):
    path = destination / "ARM_SUMMARY.json"
    if not path.is_file():
        return None
    summary = read_json(path)
    rows = destination / "per_sample.jsonl"
    if summary.get("errors") != 0 or summary.get("ok") != count or not rows.is_file():
        return None
    if summary["arm_config"]["token_module"] == "vtw" and summary["arm_config"]["vtw_layers"] != layers:
        raise RuntimeError(f"VTW layer changed for completed arm {destination}")
    if sha(rows) != summary["rows_sha256"]:
        raise RuntimeError(f"Completed arm rows changed in {destination}")
    return summary


def launch_arm(args, dataset, arm, layers, limit=None):
    destination = arm_output(args.result, dataset, arm, limit)
    count = expected_count(dataset, limit)
    summary = completed(destination, count, layers)
    if summary is not None:
        return summary
    if destination.exists():
        failed = destination.parent / "incomplete" / f"{arm}_{time.time_ns()}"
        failed.parent.mkdir(exist_ok=True)
        destination.rename(failed)
    command = [sys.executable, "-B", "-u", __file__, "--mode", "child",
               "--result", str(args.result), "--model", args.model, "--data-root", str(args.data_root),
               "--dataset", dataset, "--arm", arm, "--vtw-layers", str(layers)]
    if limit is not None:
        command.extend(["--limit", str(limit), "--manifest", str(WARMUP)])
    print(f"Starting {dataset}/{arm} ({count} questions)", flush=True)
    subprocess.run(command, check=True, cwd=ROOT)
    summary = completed(destination, count, layers)
    if summary is None:
        raise RuntimeError(f"Missing successful arm receipt for {dataset}/{arm}")
    return summary


def audit_identity(destination):
    from eval.evaluator import Evaluator

    audit = Evaluator(destination, None, scope="MiniCPM-o 4.5 CUDA")
    for arm in (CORE, FULL):
        audit.rows.extend(read_rows(destination / arm / "per_sample.jsonl"))
    try:
        audit.verify_identity_pairs(report=False)
    finally:
        write_json(destination / "identity_pairs.json", audit.identity_pairs)


def stop_loss_gate(baseline, core, full):
    accuracy_drop = baseline["accuracy_pct"] - full["accuracy_pct"]
    speedup = baseline["arm_wall_ms"] / full["arm_wall_ms"]
    identity_gap = abs(core["accuracy_pct"] - full["accuracy_pct"])
    return dict(accuracy_drop_pp=accuracy_drop, speedup_full=speedup, core_full_gap_pp=identity_gap,
                accuracy_drop_exceeded=accuracy_drop > 5.0,
                speedup_below_minimum=speedup < 1.5,
                core_full_gap_exceeded=identity_gap > 0.5,
                stopped_early=accuracy_drop > 5.0 or speedup < 1.5 or identity_gap > 0.5)


def mcnemar_exact(baseline, method):
    before, after = rows_by_id(baseline), rows_by_id(method)
    if before.keys() != after.keys():
        raise RuntimeError("McNemar comparison requires matching question IDs")
    lost = sum(before[key]["correct"] and not after[key]["correct"] for key in before)
    gained = sum(not before[key]["correct"] and after[key]["correct"] for key in before)
    discordant = lost + gained
    return min(1.0, 2 * sum(math.comb(discordant, index) for index in range(min(lost, gained) + 1))
               / 2**discordant)


def dual_query_latency(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["video_path"]].append(row)
    pairs = [rows for rows in groups.values() if len(rows) == 2]
    if not pairs:
        return dict(videos=0, first_query_mean_ms=None, follow_up_query_mean_ms=None, follow_up_reduction_pct=None)
    first = mean(pair[0]["query_wall_ms_with_first_prepare"] for pair in pairs)
    follow_up = mean(pair[1]["query_wall_ms_with_first_prepare"] for pair in pairs)
    return dict(videos=len(pairs), first_query_mean_ms=first, follow_up_query_mean_ms=follow_up,
                follow_up_reduction_pct=100 * (1 - follow_up / first))


def metrics(rows, wall_ms, baseline_rows, baseline_ms):
    correct = sum(row["correct"] for row in rows)
    return dict(questions=len(rows), correct=correct, accuracy_pct=100 * correct / len(rows),
                wall_seconds=wall_ms / 1000, speedup=baseline_ms / wall_ms,
                peak_allocated_gib=max(row["peak_allocated_bytes"] for row in rows) / 1024**3,
                peak_reserved_gib=max(row["peak_reserved_bytes"] for row in rows) / 1024**3,
                mcnemar_exact_two_sided_p=mcnemar_exact(baseline_rows, rows),
                dual_query_latency=dual_query_latency(rows))


def report(result, layers):
    rows_by_arm = {arm: [] for arm in ARMS}
    times_by_arm = dict.fromkeys(ARMS, 0)
    groups = {}
    for dataset in DATASET_COUNTS:
        destination = result / "formal" / dataset
        rows = {arm: read_rows(destination / arm / "per_sample.jsonl") for arm in ARMS}
        times = {arm: read_json(destination / arm / "ARM_SUMMARY.json")["arm_wall_ms"] for arm in ARMS}
        groups[dataset] = {arm: metrics(rows[arm], times[arm], rows[BASELINE], times[BASELINE]) for arm in ARMS}
        for arm in ARMS:
            rows_by_arm[arm].extend(rows[arm])
            times_by_arm[arm] += times[arm]
    groups["Overall"] = {arm: metrics(rows_by_arm[arm], times_by_arm[arm], rows_by_arm[BASELINE],
                                     times_by_arm[BASELINE]) for arm in ARMS}
    write_json(result / "GENERALIZATION_SUMMARY.json", dict(selected_vtw_layer=layers, cohorts=groups))
    lines = ["# MiniCPM-o 4.5 generalization", "", f"Selected VTW layer: {layers}.", "",
             "The uniform 32-frame MiniCPM-o baseline uses the historical arm ID qwen_uniform32.",
             "Arm wall time excludes model loading and warmup. Query times measure exposed wall latency.", ""]
    for name, group in groups.items():
        lines.extend([f"## {name}", "",
                      "|Arm|Correct/Total|Accuracy %|Wall s|Speedup|Peak allocated/reserved GiB|McNemar p|Dual-query videos|First/follow-up ms|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for arm, row in group.items():
            paired = row["dual_query_latency"]
            first, follow_up = paired["first_query_mean_ms"], paired["follow_up_query_mean_ms"]
            query = f"{first:.1f}/{follow_up:.1f}" if first is not None else "N/A"
            lines.append(f"|{arm}|{row['correct']}/{row['questions']}|{row['accuracy_pct']:.2f}|"
                         f"{row['wall_seconds']:.2f}|{row['speedup']:.2f}×|"
                         f"{row['peak_allocated_gib']:.2f}/{row['peak_reserved_gib']:.2f}|"
                         f"{row['mcnemar_exact_two_sided_p']:.4g}|{paired['videos']}|{query}|")
        lines.append("")
    (result / "GENERALIZATION_REPORT.md").write_text("\n".join(lines))


def package(result):
    names = {"EXPORT_MANIFEST.json", "EXPORT_READY.json", "EXPORT_ACK.json", "export.tgz",
             "POWER_REQUEST.json", "SHUTDOWN_ALLOWED.json", "controller.pid", "shutdown_guard.pid"}
    files = {}
    for path in sorted(result.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"Symbolic link in run output: {path}")
        if path.is_file() and path.name not in names and path.suffix not in {".lock", ".log", ".tmp", ".upload"}:
            files[path.relative_to(result).as_posix()] = sha(path)
    manifest = result / "EXPORT_MANIFEST.json"
    write_json(manifest, files)
    temporary = result / "export.tgz.tmp"
    with tarfile.open(temporary, "w:gz", compresslevel=4) as archive:
        for name in [*files, manifest.name]:
            archive.add(result / name, arcname=name, recursive=False)
    temporary.replace(result / "export.tgz")
    ready = dict(archive_sha256=sha(result / "export.tgz"), manifest_sha256=sha(manifest),
                 files=len(files), timestamp=now())
    write_json(result / "EXPORT_READY.json", ready)
    return ready


def finalize(result, layers, stop_loss):
    if stop_loss is not None:
        write_json(result / "STOP_LOSS_TRIGGERED.json", dict(timestamp=now(), **stop_loss))
    write_json(result / "FULL_SUCCESS.json", dict(passed=True, stopped_early=stop_loss is not None,
               selected_vtw_layer=layers, timestamp=now()))
    package(result)
    deadline = time.monotonic() + EXPORT_ACK_TIMEOUT_SECONDS
    while (ready := verified_export(result)) is None and time.monotonic() < deadline:
        time.sleep(5)
    if ready is not None:
        receipt = dict(reason="verified_export_ack", ready=ready, timestamp=now())
    else:
        ready = verified_local_package(result)
        if ready is None:
            raise RuntimeError("Local package verification failed after export acknowledgement timeout")
        receipt = dict(reason="export_ack_timeout", ready=ready, timestamp=now(),
                       timeout_seconds=EXPORT_ACK_TIMEOUT_SECONDS)
    write_json(result / "SHUTDOWN_ALLOWED.json", receipt)
    if not power_off(result):
        print("Shutdown guard will retry the authorized power request", flush=True)


def calibrate(args):
    result = args.result / CALIBRATION_SUMMARY
    if not result.is_file() or not result.with_name("calibration_per_sample.csv").is_file():
        rows = media_rows(CALIBRATION, args.data_root)
        if len(rows) != 25:
            raise RuntimeError("Frozen calibration cohort does not contain 25 questions")
        require_media(rows)
        subprocess.run([sys.executable, "-B", "-u", str(ROOT / "scripts/calibrate_vtw.py"),
                        "--model", args.model, "--data-root", str(args.data_root), "--manifest", str(CALIBRATION),
                        "--test-manifest", str(HOLDOUT), "--threshold", "0.003", "--n-min", "4", "--n-floor", "24",
                        "--output-dir", str(result.parent)], check=True, cwd=ROOT)
    summary = read_json(result)
    expected = dict(sample_count=25, threshold=0.003, n_min=4, n_floor=24, model=args.model)
    if any(summary[key] != value for key, value in expected.items()):
        raise RuntimeError("Calibration receipt differs from the declared experiment")
    return summary["selected_layer"], summary["decoder_depth"]


def run_dataset(args, dataset, layers, limit=None):
    summaries = {arm: launch_arm(args, dataset, arm, layers, limit) for arm in PRIMARY}
    destination = arm_output(args.result, dataset, CORE, limit).parent
    audit_identity(destination)
    if limit is None:
        for arm in GENERALIZATION_ARMS:
            summaries[arm.name] = launch_arm(args, dataset, arm.name, layers)
    return summaries


def controller(args):
    result = args.result
    phase = "preflight"
    config_path = result / "RUN_CONFIG.json"
    config = dict(model=args.model, data_root=str(args.data_root), datasets=DATASET_COUNTS,
                  manifests={path.name: sha(path) for path in (CALIBRATION, HOLDOUT, WARMUP)})
    if config_path.exists() and read_json(config_path) != config:
        raise RuntimeError("Experiment inputs differ from the recorded configuration")
    if (result / "POWER_REQUEST.json").exists():
        raise RuntimeError("This run already requested shutdown")
    try:
        write_json(config_path, config)
        for name in ("FAILURE.json", "FULL_SUCCESS.json", "EXPORT_READY.json", "SHUTDOWN_ALLOWED.json"):
            (result / name).unlink(missing_ok=True)

        phase = "smoke_2q"
        print(f"Starting {phase}", flush=True)
        smoke = run_dataset(args, SMOKE_DATASET, layers=19, limit=2)
        smoke_root = arm_output(result, SMOKE_DATASET, CORE, limit=2).parent
        samples = {arm: read_rows(smoke_root / arm / "per_sample.jsonl") for arm in PRIMARY}
        evidence = {arm: metrics(samples[arm], smoke[arm]["arm_wall_ms"], samples[BASELINE],
                                 smoke[BASELINE]["arm_wall_ms"]) for arm in PRIMARY}
        write_json(result / "SMOKE_2Q_PASS.json", dict(passed=True, gpu=smoke[BASELINE]["gpu"],
                   questions=2, vtw_layers=19, arms=evidence, timestamp=now()))

        phase = "calibrate_vtw_25"
        print(f"Starting {phase}", flush=True)
        layers, depth = calibrate(args)
        if layers is None or layers >= depth - 1:
            return finalize(result, layers, dict(phase=phase, selected_layer=layers, decoder_depth=depth,
                                                 reason="no_usable_vtw_layer"))

        phase = "videomme_518_stoploss"
        print(f"Starting {phase} with VTW layer {layers}", flush=True)
        evaluated = run_dataset(args, "Video-MME", layers)
        gate = stop_loss_gate(*(evaluated[arm] for arm in PRIMARY))
        write_json(result / "STAGE2_VIDEOMME_GATE.json", gate)
        if gate["stopped_early"]:
            return finalize(result, layers, dict(phase=phase, reason="videomme_threshold", **gate))

        phase = "remaining_datasets_804"
        print(f"Starting {phase}", flush=True)
        for dataset in ("NExT-QA", "MVBench"):
            run_dataset(args, dataset, layers)

        phase = "report_export_shutdown"
        print(f"Starting {phase}", flush=True)
        report(result, layers)
        return finalize(result, layers, None)
    except BaseException as error:
        write_json(result / "FAILURE.json", dict(timestamp=now(), phase=phase, type=type(error).__name__,
                   msg=str(error) or repr(error), traceback=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("controller", "child"), default="controller")
    parser.add_argument("--authorization")
    parser.add_argument("--auto-shutdown", action="store_true")
    parser.add_argument("--dataset", choices=DATASET_COUNTS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--vtw-layers", type=int)
    parser.add_argument("--limit", type=int, choices=(2,))
    parser.add_argument("--manifest", type=Path, help="Frozen cohort manifest for child mode")
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    try:
        args.result = validate_result_path(args.result, args.data_root, args.model)
    except ValueError as error:
        parser.error(str(error))
    if Path(args.model).exists():
        args.model = str(Path(args.model).resolve())
    if args.mode == "child":
        if args.dataset is None or args.arm is None or not args.vtw_layers or args.vtw_layers < 1:
            parser.error("Child mode requires --dataset, --arm and a positive --vtw-layers")
        if args.limit is not None and args.dataset != SMOKE_DATASET:
            parser.error(f"The smoke manifest requires --dataset {SMOKE_DATASET}")
        child(args)
    else:
        if args.authorization != AUTH or not args.auto_shutdown:
            parser.error("Explicit experiment authorization and --auto-shutdown are required")
        args.result.mkdir(parents=True, exist_ok=True)
        controller(args)


if __name__ == "__main__":
    main()
