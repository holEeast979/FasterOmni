#!/usr/bin/env python3
"""Streaming CPU motion-vector coverage audit. No model, RGB conversion, or GPU.

PyAV interface follows upstream tests/test_decode.py: flags2=+export_mvs,
frame.side_data.get('MOTION_VECTORS').to_ndarray(). FFmpeg AVMotionVector fields
are source,w,h,dst_x,dst_y,motion_x,motion_y,motion_scale. Missing metadata is
recorded separately from valid zero motion. All failed/missing videos remain in
the requested denominator. Outputs describe estimates, never measured accuracy.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np

from motion_policy import GOPPolicy, build_patch_mask, merge_closure, selected_retention, smart_resize

SCHEMA_VERSION = 1
FROZEN_FORMAL_SHA = "73b6b0636696a92a136a682865837f7f39e5ba1059792b2db69606e209373dfe"
CSV_FIELDS = [
    "video_id", "status", "question_count", "canonical_path", "resolved_path", "file_size",
    "codec", "width", "height", "average_rate", "declared_frames", "decoded_frames",
    "i_frames", "p_frames", "b_frames", "other_frames", "key_frames", "gop_count",
    "leading_partial_frames", "min_gop_frames", "mean_gop_frames", "max_gop_frames",
    "frames_with_usable_mv", "mv_frame_coverage", "p_frames_with_usable_mv", "p_mv_frame_coverage",
    "b_frames_with_usable_mv", "b_mv_frame_coverage", "pb_frames_with_usable_mv", "pb_mv_frame_coverage",
    "valid_vectors", "invalid_vectors", "zero_vectors", "active_vectors", "zero_only_mv_frames",
    "intra_or_unknown_area_fraction", "unknown_patch_fraction", "threshold_only_retention",
    "conservative_raw_retention", "gop_retention", "merged_gop_retention",
    "selected_count", "selected_temporal_merge_retention", "selected_anchor_safe_retention",
    "anchor_eligible_frames", "pts_missing", "pts_nonmonotonic", "resolution_changes",
    "decode_wall_seconds", "error",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def decoder_library_versions() -> dict[str, Any]:
    try:
        import av
        return {key: list(value) for key, value in av.library_versions.items()}
    except ImportError:
        return {"availability": "PyAV unavailable"}


def media_identity(path: Path, hash_media: bool = False) -> dict[str, Any]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return {"exists": False, "path": str(path)}
    result = {"exists": True, "path": str(path), "size": stat.st_size,
              "mtime_ns": stat.st_mtime_ns, "is_file": path.is_file()}
    if hash_media and path.is_file():
        result["sha256"] = sha256(path)
    return result


def load_inventory(manifest: Path, dataset: str, video_root: Path | None,
                   original_prefix: str) -> tuple[list[dict[str, Any]], int]:
    grouped: dict[str, dict[str, Any]] = {}
    question_ids: set[str] = set()
    count = 0
    with manifest.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("dataset", "")).casefold() != dataset.casefold():
                continue
            canonical = row.get("canonical_video_path") or row.get("video_path")
            if not isinstance(canonical, str) or not canonical:
                raise ValueError(f"Manifest row {number} has no video path")
            qid = str(row.get("id", number))
            if qid in question_ids:
                raise ValueError(f"Duplicate question ID: {qid}")
            question_ids.add(qid)
            if row.get("input_scope", "whole_original_file") != "whole_original_file":
                raise ValueError(f"Unsupported clipped input scope in row {number}")
            resolved = Path(canonical)
            if video_root:
                try:
                    relative = Path(canonical).relative_to(original_prefix)
                except ValueError as exc:
                    raise ValueError(f"Path lies outside --original-prefix: {canonical}") from exc
                if ".." in relative.parts:
                    raise ValueError("Unsafe relative video path")
                resolved = video_root / relative
            if canonical not in grouped:
                grouped[canonical] = {
                    "video_id": hashlib.sha256(canonical.encode()).hexdigest()[:20],
                    "canonical_path": canonical, "resolved_path": str(resolved.absolute()),
                    "question_ids": [], "task_types": [], "declared_file_sizes": [],
                }
            item = grouped[canonical]
            item["question_ids"].append(qid)
            if row.get("task_type") not in item["task_types"]:
                item["task_types"].append(row.get("task_type"))
            if row.get("file_size") is not None and row["file_size"] not in item["declared_file_sizes"]:
                item["declared_file_sizes"].append(row["file_size"])
            count += 1
    return list(grouped.values()), count


def _pict_type(frame: Any) -> str:
    value = frame.pict_type
    name = getattr(value, "name", None)
    if name in {"I", "P", "B"}:
        return name
    # PyAV 16 exposes an integer here; FFmpeg AVPictureType has I=1,P=2,B=3.
    try:
        return {1: "I", 2: "P", 3: "B"}.get(int(value), "OTHER")
    except (TypeError, ValueError):
        return "OTHER"


def audit_video(item: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    import av

    started = time.monotonic()
    out = {**item, "status": "ERROR", "schema_version": SCHEMA_VERSION,
           "question_count": len(item["question_ids"]), "error": None,
           "file_size": item["input_identity"].get("size"),
           "run_config_sha256": config["run_config_sha256"],
           "geometry_scope": "estimated frozen Qwen resize; axis-aligned coded pixels",
           "motion_units": "source pixels; displacement=(motion_x,motion_y)/motion_scale",
           "gop_semantics": "display-order I/keyframe boundaries; open/B reference GOP identity unavailable",
           "intra_semantics": "uncovered area is intra-or-unknown; exact intra flags unavailable",
           "policy": "P-only; I/B/OTHER dense; cumulative P masks; I/key reset excludes dense I mask"}
    counts = {k: 0 for k in ["decoded_frames", "i_frames", "p_frames", "b_frames", "other_frames", "key_frames",
               "frames_with_usable_mv", "pb_frames_with_usable_mv", "p_frames_with_usable_mv", "b_frames_with_usable_mv", "valid_vectors", "invalid_vectors",
               "zero_vectors", "active_vectors", "zero_only_mv_frames", "pts_missing", "pts_nonmonotonic", "resolution_changes"]}
    ratios = {k: 0.0 for k in ["intra_or_unknown_area_fraction", "unknown_patch_fraction", "threshold_only_retention",
                              "conservative_raw_retention", "gop_retention", "merged_gop_retention"]}
    patch_total = 0
    packed_records: list[dict[str, Any]] = []
    gops: list[dict[str, Any]] = []
    gop_id = -1
    current = None
    policy = GOPPolicy()
    previous_time = None
    previous_resolution = None
    with av.open(item["resolved_path"]) as container:
        if not container.streams.video:
            raise ValueError("Container has no video stream")
        stream = container.streams.video[0]
        stream.codec_context.options = {**stream.codec_context.options, "flags2": "+export_mvs"}
        stream.codec_context.thread_count = 1
        context = stream.codec_context
        out.update(codec=context.name, width=context.width, height=context.height,
                   average_rate=str(stream.average_rate) if stream.average_rate else None,
                   declared_frames=int(stream.frames), time_base=str(stream.time_base),
                   stream_metadata=dict(stream.metadata),
                   ffmpeg_libraries={k: list(v) for k, v in av.library_versions.items()})
        for frame in container.decode(stream):
            index = counts["decoded_frames"]
            if index >= config["max_decoded_frames"]:
                raise ValueError("Safety bound: --max-decoded-frames exceeded")
            counts["decoded_frames"] += 1
            typ, key = _pict_type(frame), bool(frame.key_frame)
            counts[{"I": "i_frames", "P": "p_frames", "B": "b_frames"}.get(typ, "other_frames")] += 1
            counts["key_frames"] += key
            stamp = float(frame.pts * frame.time_base) if frame.pts is not None and frame.time_base else None
            if stamp is None:
                counts["pts_missing"] += 1
            elif previous_time is not None and stamp <= previous_time:
                counts["pts_nonmonotonic"] += 1
            if stamp is not None:
                previous_time = stamp
            resolution = (frame.width, frame.height)
            changed = previous_resolution is not None and resolution != previous_resolution
            counts["resolution_changes"] += changed
            previous_resolution = resolution
            # A leading partial GOP is retained as its own diagnostic group.
            if current is None or typ == "I" or key or changed:
                gop_id += 1
                current = {"gop_id": gop_id, "start_frame": index, "start_pts_seconds": stamp,
                           "starts_with_i": typ == "I", "starts_with_keyframe": key,
                           "leading_partial": index == 0 and typ != "I" and not key,
                           "resolution_reset": changed, "frames": 0, "i_frames": 0,
                           "p_frames": 0, "b_frames": 0, "other_frames": 0}
                gops.append(current)
            current["frames"] += 1
            current[{"I": "i_frames", "P": "p_frames", "B": "b_frames"}.get(typ, "other_frames")] += 1
            rh, rw = smart_resize(frame.height, frame.width, config["frame_cap"],
                                  config["min_pixels"], config["max_pixels"], config["total_pixels"])
            side = frame.side_data.get("MOTION_VECTORS")
            # The array is consumed in this iteration; raw vectors/RGB never persist.
            vectors = side.to_ndarray() if side is not None else None
            estimate = build_patch_mask(vectors, frame.width, frame.height, rw, rh, config["threshold"])
            usable = estimate["has_usable_vectors"]
            counts["frames_with_usable_mv"] += usable
            counts["pb_frames_with_usable_mv"] += usable and typ in {"P", "B"}
            counts["p_frames_with_usable_mv"] += usable and typ == "P"
            counts["b_frames_with_usable_mv"] += usable and typ == "B"
            for name in ["valid_vectors", "invalid_vectors", "zero_vectors", "active_vectors"]:
                counts[name] += estimate[name]
            counts["zero_only_mv_frames"] += usable and estimate["zero_vectors"] == estimate["valid_vectors"]
            raw = estimate["mask"]
            accumulated = policy.update(raw, typ, key, resolution)
            # Rotation and resolution changes require future processor validation.
            # A changed source resolution is conservatively dense for this frame.
            if changed:
                accumulated[:] = True
            pixels = raw.size
            patch_total += pixels
            for name in ["intra_or_unknown_area_fraction", "unknown_patch_fraction", "threshold_only_retention", "conservative_raw_retention"]:
                ratios[name] += estimate[name] * pixels
            ratios["gop_retention"] += float(accumulated.sum())
            ratios["merged_gop_retention"] += float(merge_closure(accumulated).sum())
            packed_records.append({"packed": np.packbits(accumulated).tobytes(), "shape": accumulated.shape,
                                   "gop_id": gop_id, "is_anchor": typ == "I" or key,
                                   "pts_seconds": stamp, "pict_type": typ, "source_size": list(resolution)})
    out.update(counts)
    decoded = counts["decoded_frames"]
    if decoded == 0:
        raise ValueError("Video decoded zero frames")
    for name, value in ratios.items():
        out[name] = value / patch_total
    out["patch_count_total"] = patch_total
    out["mv_frame_coverage"] = counts["frames_with_usable_mv"] / decoded
    pb = counts["p_frames"] + counts["b_frames"]
    out["pb_mv_frame_coverage"] = counts["pb_frames_with_usable_mv"] / pb if pb else None
    out["p_mv_frame_coverage"] = counts["p_frames_with_usable_mv"] / counts["p_frames"] if counts["p_frames"] else None
    out["b_mv_frame_coverage"] = counts["b_frames_with_usable_mv"] / counts["b_frames"] if counts["b_frames"] else None
    out["gops"] = gops
    lengths = [g["frames"] for g in gops]
    out.update(gop_count=len(gops), min_gop_frames=min(lengths), mean_gop_frames=float(np.mean(lengths)),
               max_gop_frames=max(lengths), leading_partial_frames=gops[0]["frames"] if gops[0]["leading_partial"] else 0)
    # Unpack only selected masks. selected_retention accepts all records and selects
    # by index; lazy mapping keeps the stored in-memory representation bit-packed.
    class Records:
        def __len__(self):
            return len(packed_records)

        def __getitem__(self, index):
            record = packed_records[index]
            h, w = record["shape"]
            return {**record, "mask": np.unpackbits(np.frombuffer(record["packed"], dtype=np.uint8),
                                                     count=h * w).reshape(h, w).astype(bool)}
    try:
        selected = selected_retention(Records(), config["frame_cap"])
        out.update(selected_count=selected["selected_count"],
                   selected_temporal_merge_retention=selected["unconstrained_retention"],
                   selected_anchor_safe_retention=selected["anchor_safe_retention"],
                   anchor_eligible_frames=selected["anchor_eligible_frames"], selected=selected)
    except ValueError as exc:
        out.update(selected_count=0, selected_temporal_merge_retention=None,
                   selected_anchor_safe_retention=None, anchor_eligible_frames=0,
                   selected_estimate_error=str(exc))
    out.update(status="OK", decode_wall_seconds=time.monotonic() - started)
    if out["declared_frames"] > 0 and decoded != out["declared_frames"]:
        # Container counts can be inaccurate. Keep the actual decoded facts and
        # require investigation before claiming a complete full-file audit.
        out.update(status="FRAME_COUNT_MISMATCH", error=f"Decoded {decoded} frames; container declares {out['declared_frames']}")
    out["selected_frames"] = [{k: v for k, v in packed_records[i].items() if k not in {"packed", "shape"}}
                              | {"frame_index": i, "patch_grid": list(packed_records[i]["shape"])}
                              for i in out.get("selected", {}).get("selected_indices", [])]
    return out


def worker(job_path: Path) -> int:
    job = json.loads(job_path.read_text())
    try:
        source = Path(__file__).resolve().parent
        for name, digest in job["config"]["source_sha256"].items():
            if sha256(source / name) != digest:
                raise ValueError(f"Audit source changed after job creation: {name}")
        result = audit_video(job["item"], job["config"])
    except Exception as exc:
        result = {**job["item"], "status": "ERROR", "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc(), "run_config_sha256": job["config"]["run_config_sha256"],
                  "question_count": len(job["item"]["question_ids"])}
    atomic_json(Path(job["result_path"]), result)
    return 0


def run_one(item: dict[str, Any], config: dict[str, Any], output: Path,
            timeout: float, resume: bool, inventory_only: bool) -> dict[str, Any]:
    result_path = output / "videos" / f"{item['video_id']}.json"
    identity = media_identity(Path(item["resolved_path"]), config["hash_media"])
    item = {**item, "input_identity": identity}
    if resume and result_path.exists():
        old = json.loads(result_path.read_text())
        if old.get("run_config_sha256") != config["run_config_sha256"]:
            raise ValueError("Resume result config differs")
        if old.get("input_identity") == identity and old.get("status") == "OK":
            return old
    base = {**item, "run_config_sha256": config["run_config_sha256"],
            "question_count": len(item["question_ids"]), "file_size": identity.get("size")}
    if not identity.get("exists") or not identity.get("is_file"):
        result = {**base, "status": "MISSING", "error": "Video file unavailable"}
    elif inventory_only:
        result = {**base, "status": "PRESENT_NOT_DECODED", "error": None}
    else:
        declared = item["declared_file_sizes"]
        if declared and identity["size"] not in declared:
            result = {**base, "status": "MEDIA_MISMATCH", "error": "Actual byte size differs from frozen manifest"}
            atomic_json(result_path, result)
            return result
        job_path = output / "jobs" / f"{item['video_id']}.json"
        worker_result = output / "jobs" / f"{item['video_id']}.result.json"
        worker_result.unlink(missing_ok=True)
        atomic_json(job_path, {"item": item, "config": config, "result_path": str(worker_result)})
        log_path = output / "logs" / f"{item['video_id']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with log_path.open("w") as log:
                completed = subprocess.run([sys.executable, str(Path(__file__).absolute()), "--_worker-job", str(job_path)],
                                           stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                                           env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
            if completed.returncode != 0 or not worker_result.exists():
                result = {**base, "status": "ERROR", "error": f"Worker exit {completed.returncode}; see {log_path}"}
            else:
                result = json.loads(worker_result.read_text())
        except subprocess.TimeoutExpired:
            result = {**base, "status": "TIMEOUT", "error": f"Video exceeded {timeout} seconds; worker terminated"}
        finally:
            worker_result.unlink(missing_ok=True)
        after = media_identity(Path(item["resolved_path"]), config["hash_media"])
        if after != identity:
            result = {**base, "status": "MEDIA_CHANGED", "error": "Media identity changed during audit"}
    atomic_json(result_path, result)
    return result


def write_reports(output: Path, results: list[dict[str, Any]], config: dict[str, Any],
                  inventory_total: int, question_total: int, wall: float) -> dict[str, Any]:
    tmp = output / "videos.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    os.replace(tmp, output / "videos.csv")
    ok = [r for r in results if r["status"] == "OK"]
    statuses: dict[str, int] = {}
    codecs: dict[str, int] = {}
    for result in results:
        statuses[result["status"]] = statuses.get(result["status"], 0) + 1
        if result.get("codec"):
            codecs[result["codec"]] = codecs.get(result["codec"], 0) + 1
    frames = sum(r.get("decoded_frames", 0) for r in ok)
    pb = sum(r.get("p_frames", 0) + r.get("b_frames", 0) for r in ok)
    total = lambda key: sum(r.get(key, 0) for r in ok)
    selected_dense = sum(r.get("selected", {}).get("dense_visual_tokens", 0) for r in ok)
    all_patches = sum(r.get("patch_count_total", 0) for r in ok)
    summary = {
        "schema_version": SCHEMA_VERSION, "requested_questions": question_total,
        "requested_videos": inventory_total, "attempted_videos": len(results), "decoded_videos": len(ok),
        "audit_complete": len(ok) == inventory_total and len(results) == inventory_total,
        "status": "COMPLETE" if len(ok) == inventory_total else "INCOMPLETE_NO_FULL_COVERAGE_RESULT",
        "status_counts": statuses, "codec_counts": codecs, "decoded_frames": frames,
        "i_frames": total("i_frames"), "p_frames": total("p_frames"), "b_frames": total("b_frames"),
        "other_frames": total("other_frames"), "key_frames": total("key_frames"),
        "frames_with_usable_mv": total("frames_with_usable_mv"),
        "mv_frame_coverage": total("frames_with_usable_mv") / frames if frames else None,
        "pb_mv_frame_coverage": total("pb_frames_with_usable_mv") / pb if pb else None,
        "p_mv_frame_coverage": total("p_frames_with_usable_mv") / total("p_frames") if total("p_frames") else None,
        "b_mv_frame_coverage": total("b_frames_with_usable_mv") / total("b_frames") if total("b_frames") else None,
        "selected_temporal_merge_retention": sum(r.get("selected", {}).get("kept_visual_tokens", 0) for r in ok) / selected_dense if selected_dense else None,
        "selected_anchor_safe_retention": sum(r.get("selected", {}).get("anchor_safe_kept_visual_tokens", 0) for r in ok) / selected_dense if selected_dense else None,
        "wall_seconds": wall, "run_config_sha256": config["run_config_sha256"],
        "manifest_sha256": config["manifest_sha256"],
        "frozen_formal500_sha_matches": config["manifest_sha256"] == FROZEN_FORMAL_SHA,
        "geometry_is_estimate": True,
        "caveats": ["No GPU inference or accuracy measurements", "B frames retained densely in primary policy",
                    "Uncovered MV area represents intra-or-unknown and is retained", "GOPs use presentation-order I/key boundaries; B/open reference graphs unavailable",
                    "Axis-aligned processor geometry estimate; target runtime validation remains necessary",
                    "Resume uses actual path/size/mtime; --hash-media adds content SHA256"],
    }
    for metric in ["intra_or_unknown_area_fraction", "unknown_patch_fraction", "threshold_only_retention",
                   "conservative_raw_retention", "gop_retention", "merged_gop_retention"]:
        summary[metric] = sum(r.get(metric, 0) * r.get("patch_count_total", 0) for r in ok) / all_patches if all_patches else None
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "missing_or_failed.json", [r for r in results if r["status"] != "OK"])
    lines = ["# MVBench motion-vector CPU coverage audit", "",
             f"Status: **{summary['status']}**. Decoded {len(ok)}/{inventory_total} videos; requested {question_total} questions.", "",
             f"Manifest SHA256: `{config['manifest_sha256']}`", "",
             "## Availability", "", "| Status | Videos |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(statuses.items())]
    lines += ["", "## Measured decoding coverage", "",
              f"Decoded frames: {frames}; I/P/B/other: {total('i_frames')}/{total('p_frames')}/{total('b_frames')}/{total('other_frames')}.",
              f"Usable-vector frame coverage: {summary['mv_frame_coverage']}; P/B coverage: {summary['pb_mv_frame_coverage']}.",
              f"Codecs: `{json.dumps(codecs, sort_keys=True)}`", "",
              "## Estimated model input retention", "",
              f"Uniform-capped temporal-pair + whole-merge-group retention: {summary['selected_temporal_merge_retention']}.",
              f"Anchor-safe retention: {summary['selected_anchor_safe_retention']}.", "",
              "Unknown/intra regions, I-frames, B-frames and other picture types retain dense patches. Threshold is 0.5 source pixels by default.",
              "GOP OR applies to preceding P masks; each I/key boundary resets state without adding the dense I mask.", "",
              "These are geometry/policy estimates. Accuracy and real sparse-ViT speed require later GPU validation.", "",
              "## Interpretation boundaries", ""]
    lines += [f"- {c}." for c in summary["caveats"]]
    if not ok:
        lines += ["", "**No video was decoded. Codec coverage and patch-retention conclusions remain unavailable.**"]
    lines += ["", "Details: `videos.csv`, `videos/*.json`, `missing_or_failed.json`, `run_config.json`.", ""]
    report = output / "REPORT.md"
    tmp_report = report.with_suffix(".md.tmp")
    tmp_report.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp_report, report)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--dataset", default="MVBench")
    parser.add_argument("--expected-questions", type=int, default=238)
    parser.add_argument("--expected-videos", type=int, default=224)
    parser.add_argument("--video-root", type=Path, help="Replacement for the frozen MVBench/video directory")
    parser.add_argument("--original-prefix", default="MVBench/video")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout-per-video", type=float, default=300)
    parser.add_argument("--frame-cap", type=int, default=32)
    parser.add_argument("--min-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=768 * 28 * 28)
    parser.add_argument("--total-pixels", type=int, default=24883200)
    parser.add_argument("--max-decoded-frames", type=int, default=1000000)
    parser.add_argument("--limit", type=int, help="Diagnostic subset; retains full requested denominator")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--hash-media", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--_worker-job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._worker_job:
        return worker(args._worker_job)
    if not args.manifest or not args.output:
        parser.error("--manifest and --output are required")
    if args.workers < 1 or not math.isfinite(args.timeout_per_video) or args.timeout_per_video <= 0 or args.frame_cap < 1 or not math.isfinite(args.threshold) or args.threshold < 0:
        parser.error("Positive workers/timeout/cap and a finite nonnegative threshold are required")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive when supplied")
    if min(args.min_pixels, args.max_pixels, args.total_pixels, args.max_decoded_frames) <= 0 or args.max_pixels < args.min_pixels:
        parser.error("Positive pixel/frame bounds and max-pixels>=min-pixels are required")
    started = time.monotonic()
    args.manifest, args.output = args.manifest.absolute(), args.output.absolute()
    inventory, questions = load_inventory(args.manifest, args.dataset, args.video_root, args.original_prefix)
    if questions != args.expected_questions or len(inventory) != args.expected_videos:
        parser.error(f"Manifest contract: got {questions} questions/{len(inventory)} videos; expected {args.expected_questions}/{args.expected_videos}")
    source = Path(__file__).resolve().parent
    config = {"schema_version": SCHEMA_VERSION, "manifest_path": str(args.manifest), "manifest_sha256": sha256(args.manifest),
              "dataset": args.dataset, "expected_questions": args.expected_questions, "expected_videos": args.expected_videos,
              "video_root": str(args.video_root.absolute()) if args.video_root else None,
              "original_prefix": args.original_prefix, "threshold": args.threshold, "frame_cap": args.frame_cap,
              "min_pixels": args.min_pixels, "max_pixels": args.max_pixels, "total_pixels": args.total_pixels,
              "max_decoded_frames": args.max_decoded_frames, "hash_media": args.hash_media,
              "inventory_only": args.inventory_only, "python": sys.version,
              "versions": {name: version(name) for name in ["av", "numpy"]},
              "ffmpeg_libraries": decoder_library_versions(),
              "source_sha256": {name: sha256(source / name) for name in ["audit_motion_vectors.py", "motion_policy.py"]}}
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config["run_config_sha256"] = digest
    config_path = args.output / "run_config.json"
    if config_path.exists():
        if not args.resume:
            parser.error("Output already has run_config.json; use --resume or choose a fresh directory")
        if json.loads(config_path.read_text()) != config:
            parser.error("Immutable configuration/source/runtime mismatch; choose a fresh output directory")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            parser.error("Fresh output directory must be empty")
        atomic_json(config_path, config)
    selected = inventory[:args.limit] if args.limit else inventory
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, item, config, args.output, args.timeout_per_video,
                               args.resume, args.inventory_only): item for item in selected}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"[{len(results)}/{len(selected)}] {result['video_id']} {result['status']}", flush=True)
    order = {item["video_id"]: n for n, item in enumerate(inventory)}
    results.sort(key=lambda r: order[r["video_id"]])
    summary = write_reports(args.output, results, config, len(inventory), questions, time.monotonic() - started)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if summary["audit_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
