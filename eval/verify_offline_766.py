"""Reconcile all 766 videos with the verified 11.12 outcomes and sample real GOPs."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time

from .experiment import (BASE, DATASET_COUNTS, EXPANDED, EXP_ROOT, FLOORS, MANIFEST_HASHES,
                        REFERENCE, configure_imports, now, read_json, read_rows, reference_paths,
                        require_hash, rows_by_id, sha, sources, verify_lock, verify_pipeline_origin,
                        write_json)


def historical_layout(expanded):
    run = expanded / 'gpu_run_20261112'
    return run / 'verified_results' if (run / 'verified_results').is_dir() else run


def freeze_sources(expanded, reference):
    manifest = read_json(reference / 'EXPORT_MANIFEST.json')
    for name, expected in MANIFEST_HASHES.items():
        require_hash(expanded / 'data' / name, expected)
    inventory = {name: require_hash(reference / name, manifest[name]) for name in reference_paths()}
    write_json(EXP_ROOT / 'SOURCE_LOCK.json', dict(sources=sources(), manifests=MANIFEST_HASHES,
                                                   reference=inventory))


def verify(expanded, reference, actual_media):
    if not __debug__:
        raise RuntimeError('Offline verification requires assertions to be enabled')
    started = time.monotonic()
    sources_lock = verify_lock(expanded, reference, remote=actual_media)
    configure_imports()
    pipeline_source = verify_pipeline_origin()
    from fasteromni.pipeline import compute_retained_frames, parse_gops

    manifest = read_rows(expanded / 'data/expanded_holdout.jsonl')
    smoke = read_rows(expanded / 'data/smoke_mvbench30.jsonl')
    assert Counter(row['dataset'] for row in manifest) == DATASET_COUNTS
    assert len(rows_by_id(smoke)) == 30 and {row['dataset'] for row in smoke} == {'MVBench'}
    assert set(rows_by_id(smoke)) <= set(rows_by_id(manifest))
    old = rows_by_id([row for dataset in DATASET_COUNTS for row in read_rows(
        reference / 'formal' / dataset / 'fasteromni_full/per_sample.jsonl')])
    assert set(old) == set(rows_by_id(manifest))
    videos = {}
    datasets = {}
    for dataset, expected in DATASET_COUNTS.items():
        group = [r for r in manifest if r['dataset'] == dataset]
        stats = dict(questions=expected, videos=0, routes=Counter(),
                     correct_legacy=0, changed_retention_q=Counter({floor: 0 for floor in FLOORS}),
                     changed_retention_videos=Counter({floor: 0 for floor in FLOORS}))
        for sample in group:
            row = old[dataset, str(sample['id'])]
            metadata = row['input_metadata']['prepared_metadata']
            valid = metadata['gate_valid_gops']
            effective = metadata['gate_effective_min_gop']
            path = sample['video_path']
            assert row['status'] == 'ok' and row['video_path'] == path and effective == 10
            assert row['gate_n_min'] == 4 and metadata['gate_iframes'] >= valid >= 0
            base, _, _ = compute_retained_frames([effective] * valid)
            route = 'frame_token' if base >= 4 else 'token_only'
            assert (row['gate_route'], row['gate_expected_retained']) == (route, base), sample['id']
            if route == 'frame_token':
                assert row['num_frames_input'] == base, sample['id']
            identity = (dataset, valid, metadata['gate_iframes'], sample['file_size'], sample['file_mtime_ns'])
            first = path not in videos
            if first:
                videos[path] = identity
                stats['videos'] += 1
            assert videos[path] == identity, path
            stats['correct_legacy'] += bool(row['correct'])
            stats['routes'][route] += 1
            for floor in FLOORS:
                retained, _, _ = compute_retained_frames([effective] * valid, n_floor=floor)
                if route == 'frame_token' and retained != base:
                    stats['changed_retention_q'][floor] += 1
                    stats['changed_retention_videos'][floor] += first
        datasets[dataset] = stats
    assert len(videos) == 766 and datasets['Video-MME']['correct_legacy'] == 380

    media_checks = []
    if actual_media:
        for path, (_, _, _, size, mtime) in videos.items():
            st = Path(path).stat()
            assert (st.st_size, st.st_mtime_ns) == (size, mtime), path
        for dataset in DATASET_COUNTS:
            ordered = sorted((valid, path, total) for path, (name, valid, total, _, _) in videos.items()
                             if name == dataset)
            for index in (0, len(ordered) // 2, len(ordered) - 1):
                valid, path, total = ordered[index]
                counts = [gop.num_frames for gop in parse_gops(path).gops]
                _, parsed_valid, _ = compute_retained_frames(counts)
                assert (parsed_valid, len(counts)) == (valid, total), path
                media_checks.append(dict(dataset=dataset, path=path, valid_gops=valid, total_gops=total))

    return dict(passed=True, timestamp=now(), source_lock_sha256=sha(EXP_ROOT / 'SOURCE_LOCK.json'),
                source_files=len(sources_lock['sources']), pipeline_source=pipeline_source,
                video_file_stats_verified=len(videos) if actual_media else 0,
                real_media_gop_checks=media_checks, questions=len(manifest), videos=len(videos),
                datasets=datasets, elapsed_seconds=round(time.monotonic() - started, 3))


def verify_bundled(data, results, media_root=None):
    """Check the published compact gate observations without model weights."""
    from fasteromni.pipeline import compute_retained_frames, parse_gops

    started = time.monotonic()
    for name, entry in read_json(data / "manifest_provenance.json").items():
        require_hash(data / name, entry["relative_paths_sha256"])
    for name, entry in read_json(results / "COMPACT_ROWS_PROVENANCE.json").items():
        require_hash(results / name, entry["compact_sha256"])
    samples = read_rows(data / "expanded_holdout.jsonl")
    if Counter(sample["dataset"] for sample in samples) != DATASET_COUNTS:
        raise RuntimeError("The frozen question counts differ from the verified cohort")
    datasets, videos, media_checks = {}, set(), []
    for dataset, count in DATASET_COUNTS.items():
        group = {str(sample["id"]): sample for sample in samples if sample["dataset"] == dataset}
        rows = read_rows(results / "formal" / dataset / "fasteromni_full_nf24/per_sample.jsonl")
        baseline = read_rows(results / "reference/formal" / dataset / "qwen_uniform32/per_sample.jsonl")
        for observations in (rows, baseline):
            if set(group) != {str(row["id"]) for row in observations} or len(observations) != count:
                raise RuntimeError(f"Manifest/result question IDs differ for {dataset}")
        observations = {}
        routes = Counter()
        for row in rows:
            sample = group[str(row["id"])]
            path = row["video_path"]
            if path != sample["video_path"]:
                raise RuntimeError(f"Video identity differs for {sample['id']}")
            valid = row["gate_valid_gops"]
            minimum = row["gate_effective_min_gop"]
            base, _, _ = compute_retained_frames([minimum] * valid, min_gop_frames=minimum)
            retained, _, _ = compute_retained_frames([minimum] * valid, min_gop_frames=minimum, n_floor=24)
            route = "frame_token" if base >= 4 else "token_only"
            expected = retained if route == "frame_token" else base
            if (row["gate_route"], row["gate_base_retained"], row["gate_expected_retained"]) != (route, base, expected):
                raise RuntimeError(f"Gate result differs for {dataset}/{sample['id']}")
            counts = (valid, row["gate_iframes"])
            if observations.setdefault(path, counts) != counts:
                raise RuntimeError(f"Inconsistent GOP counts for {path}")
            routes[route] += 1
        if videos.intersection(observations):
            raise RuntimeError("Video shared across dataset cohorts")
        videos.update(observations)
        if media_root is not None:
            ordered = sorted((valid, path, total) for path, (valid, total) in observations.items())
            for index in (0, len(ordered) // 2, len(ordered) - 1):
                valid, path, total = ordered[index]
                gops = parse_gops(str(media_root / path)).gops
                _, actual, _ = compute_retained_frames([gop.num_frames for gop in gops])
                if (actual, len(gops)) != (valid, total):
                    raise RuntimeError(f"Actual GOP counts differ for {path}")
                media_checks.append(dict(dataset=dataset, path=path, valid_gops=valid, total_gops=total))
        datasets[dataset] = dict(questions=count, videos=len(observations), routes=routes,
                                 correct=sum(row["correct"] for row in rows))
    if len(videos) != 766:
        raise RuntimeError("The frozen video count differs from 766")
    return dict(passed=True, timestamp=now(), questions=len(samples), videos=len(videos),
                datasets=datasets, real_media_gop_checks=media_checks,
                elapsed_seconds=round(time.monotonic() - started, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expanded', type=Path, help="Original expanded-run directory for full historical verification")
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--freeze-sources', action='store_true')
    parser.add_argument('--actual-media', action='store_true')
    parser.add_argument('--data-root', type=Path, help="Dataset media directory for optional GOP spot checks")
    parser.add_argument('--results-dir', type=Path, default=EXP_ROOT / 'results')
    parser.add_argument('--receipt', type=Path, default=EXP_ROOT / 'outputs/CPU_PREFLIGHT_PASS.json')
    args = parser.parse_args()
    if args.expanded or args.reference or args.freeze_sources:
        expanded = args.expanded or EXPANDED
        reference = args.reference or historical_layout(expanded)
        if args.freeze_sources:
            freeze_sources(expanded, reference)
        receipt = verify(expanded, reference, args.actual_media)
    else:
        if args.actual_media and args.data_root is None:
            parser.error("--actual-media requires --data-root")
        receipt = verify_bundled(EXP_ROOT / "data", args.results_dir, args.data_root if args.actual_media else None)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.receipt, receipt)
    print(f"Verified {receipt['questions']} questions, {receipt['videos']} videos, "
          f"{len(receipt['real_media_gop_checks'])} real-media GOP samples in {receipt['elapsed_seconds']}s.")


if __name__ == '__main__':
    main()
