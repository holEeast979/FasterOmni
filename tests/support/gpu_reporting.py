"""Summarize comparable historical and isolated n_floor outcomes."""
from __future__ import annotations

from statistics import mean, median

from eval.experiment import DATASET_COUNTS, FLOORS, HISTORICAL_ARMS, read_json, read_rows, rows_by_id, write_json

GIB = 1024**3
QWEN_VIDEOMME_SECONDS = 3811.077
QWEN_POOLED_SECONDS = 6990.329
SMOKE_FIELDS = ('prediction', 'correct', 'output_text', 'generated_ids')
REUSE_FIELDS = ('generated_ids', 'prediction', 'correct', 'frame_identity_hash', 'position_hash', 'input_ids_hash')


def verify_parity(current, historical, fields, *, only_same_frames=False):
    left, right = rows_by_id(current), rows_by_id(historical)
    if left.keys() != right.keys():
        raise RuntimeError('Parity cohorts differ')
    checked = 0
    mismatches = []
    for key, row in left.items():
        old = right[key]
        if only_same_frames and row['num_frames_input'] != old['num_frames_input']:
            continue
        checked += 1
        fields_differ = [field for field in fields if field not in row or field not in old or
                         row[field] != old[field] or (field != 'prediction' and row[field] is None)]
        if fields_differ:
            mismatches.append(dict(dataset=key[0], id=key[1], fields=fields_differ))
    return dict(passed=not mismatches, checked=checked, frame_count_changed=len(left) - checked,
                mismatches=mismatches)


def select_nfloor(correct, fixed=None):
    if set(correct) != set(FLOORS) or any(not 0 <= n <= DATASET_COUNTS['Video-MME'] for n in correct.values()):
        raise ValueError('Selection requires all four Video-MME correct counts')
    peak = max(correct.values())
    eligible = [floor for floor in FLOORS if correct[floor] >= peak - 2]
    if fixed is not None and fixed not in FLOORS:
        raise ValueError('Fixed floor is outside the declared sweep')
    return dict(selected_nfloor=fixed if fixed is not None else eligible[0], correct_by_floor=correct,
                max_correct=peak, tolerance_questions=2, eligible_floors=eligible, fixed_override=fixed,
                rationale=('Explicit fixed-floor override after the full sweep' if fixed is not None else
                           'Smallest floor within two correct answers of the Video-MME sweep peak'))


def cohort_metrics(rows, wall_seconds, qwen_seconds):
    frames = [row['num_frames_input'] for row in rows]
    correct = sum(row['correct'] for row in rows)
    generate_ms = sum(row['generate_ms'] for row in rows)
    return dict(questions=len(rows), correct=correct, accuracy_pct=100 * correct / len(rows),
                wall_seconds=wall_seconds,
                speedup_vs_qwen_1112=qwen_seconds / wall_seconds if qwen_seconds is not None else None,
                effective_inference_ratio=generate_ms / (1000 * wall_seconds),
                total_generate_ms=generate_ms, mean_input_frames=mean(frames), median_input_frames=median(frames),
                peak_allocated_gib=max(row['peak_allocated_bytes'] for row in rows) / GIB,
                peak_reserved_gib=max(row['peak_reserved_bytes'] for row in rows) / GIB,
                median_gate_ms=median(row['gate_ms'] for row in rows),
                median_prune_ms=median(row['prune_ms'] for row in rows))


def arm_observations(run, dataset, arm):
    root = run / 'formal' / dataset / arm
    rows = read_rows(root / 'per_sample.jsonl')
    receipt = read_json(root / 'ARM_COMPLETE.json')
    if (not receipt['passed'] or len(rows_by_id(rows)) != receipt['planned'] or
            any(row['status'] != 'ok' or row.get('error') for row in rows)):
        raise RuntimeError(f'Incomplete reporting cohort {root}')
    return rows, receipt['summary']['arm_wall_ms'] / 1000


def calibration(result, reference, samples):
    current_root = result / 'calib_videomme30/Video-MME/qwen_uniform32'
    keys = rows_by_id(samples).keys()
    old = rows_by_id(arm_observations(reference, 'Video-MME', 'qwen_uniform32')[0])
    current = rows_by_id(read_rows(current_root / 'per_sample.jsonl'))
    if len(keys) != 30 or current.keys() != keys or not keys <= old.keys():
        raise RuntimeError('Calibration cohorts differ')
    fields = 'query_wall_ms_including_selection'
    previous = sum(old[key][fields] for key in keys) / 1000
    new = sum(current[key][fields] for key in keys) / 1000
    data = dict(questions=len(keys), ids=[key[1] for key in keys], timing_field=fields,
                historical_query_wall_seconds=previous, current_query_wall_seconds=new,
                speed_ratio_1112_over_current=previous / new, time_ratio_current_over_1112=new / previous,
                current_arm_wall_seconds=read_json(current_root / 'ARM_COMPLETE.json')['summary']['arm_wall_ms'] / 1000,
                historical_environment={name: read_json(reference / 'ENVIRONMENT.json')[name]
                                        for name in ('cpu_model', 'cpu_max', 'driver_gpu')})
    write_json(result / 'CALIBRATION_TIMING.json', data)
    return data


def pareto(result, reference):
    table = []
    for floor in (0, *FLOORS):
        arm = f'fasteromni_full_nf{floor}' if floor else 'fasteromni_full'
        rows, wall = arm_observations(result if floor else reference, 'Video-MME', arm)
        if len(rows) != 518:
            raise RuntimeError('Video-MME sweep denominator changed')
        metrics = cohort_metrics(rows, wall, QWEN_VIDEOMME_SECONDS)
        if floor == 0 and metrics['correct'] != 380:
            raise RuntimeError('Historical FasterOmni result must be 380/518')
        table.append(dict(arm=arm, n_floor=floor, source='current' if floor else '2026-11-12', **metrics))
    for arm in HISTORICAL_ARMS[:4]:
        rows, wall = arm_observations(reference, 'Video-MME', arm)
        if len(rows) != 518:
            raise RuntimeError('Historical Video-MME denominator changed')
        table.append(dict(arm=arm, n_floor=None, source='2026-11-12',
                          **cohort_metrics(rows, wall, QWEN_VIDEOMME_SECONDS)))
    write_json(result / 'PARETO_VIDEOMME.json', dict(qwen_1112_wall_seconds=QWEN_VIDEOMME_SECONDS, rows=table))
    return table


def main_table(result, reference, floor):
    dataset_qwen = {dataset: arm_observations(reference, dataset, 'qwen_uniform32')[1]
                    for dataset in DATASET_COUNTS}
    dataset_qwen['Video-MME'] = QWEN_VIDEOMME_SECONDS
    arms = [(reference, arm, '2026-11-12') for arm in HISTORICAL_ARMS]
    arms += [(result, f'fasteromni_{mode}_nf{floor}', 'current') for mode in ('off', 'full')]
    table = []
    for run, arm, source in arms:
        per_dataset, pooled_rows, pooled_wall = {}, [], 0.0
        for dataset, expected in DATASET_COUNTS.items():
            rows, wall = arm_observations(run, dataset, arm)
            audio_subset = arm == 'omnizip_joint_audio' and dataset == 'MVBench'
            if len(rows) != (106 if audio_subset else expected):
                raise RuntimeError(f'Unexpected denominator for {dataset}/{arm}')
            per_dataset[dataset] = cohort_metrics(rows, wall, None if audio_subset else dataset_qwen[dataset])
            pooled_rows.extend(rows)
            pooled_wall += wall
        comparable = len(pooled_rows) == 1322
        table.append(dict(arm=arm, source=source,
                          n_floor=(floor if source == 'current' else 0) if arm.startswith('fasteromni_') else None,
                          per_dataset=per_dataset,
                          pooled=cohort_metrics(pooled_rows, pooled_wall, QWEN_POOLED_SECONDS if comparable else None),
                          cohort='full_1322' if comparable else 'audio_applicable_1190'))
    report = dict(n_floor_selected=floor, qwen_1112_pooled_wall_seconds=QWEN_POOLED_SECONDS,
                  qwen_1112_dataset_wall_seconds=dataset_qwen,
                  effective_inference_ratio_definition='Sum of per-query generate_ms divided by arm wall time in ms',
                  pooled_definition='Sum of dataset wall times, maximum of dataset memory peaks, median over pooled queries',
                  rows=table)
    write_json(result / 'MAIN_TABLE_1322.json', report)
    return report


def markdown_number(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def report(result, sweep, main, selected, timings):
    lines = ['# Dual-threshold I-frame gating', '',
             f"Selected floor **{selected['selected_nfloor']}**. {selected['rationale']}.", '',
             f"The 30 matched Video-MME Qwen requests took {timings['current_query_wall_seconds']:.3f} s on this host "
             f"and {timings['historical_query_wall_seconds']:.3f} s on 2026-11-12 "
             f"({timings['speed_ratio_1112_over_current']:.3f}× historical/current). "
             'Speedups below use the raw historical Qwen arm wall time.', '',
             '## Video-MME sweep and baselines', '',
             '| Arm | Floor | Correct | Accuracy % | Wall s | Speedup | Frames mean | Frames median | Allocated GiB | Reserved GiB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in sweep:
        fields = [row['arm'], markdown_number(row['n_floor'], 0), f"{row['correct']}/{row['questions']}"]
        fields.extend(markdown_number(row[k]) for k in ('accuracy_pct', 'wall_seconds', 'speedup_vs_qwen_1112',
                       'mean_input_frames', 'median_input_frames', 'peak_allocated_gib', 'peak_reserved_gib'))
        lines.append('| ' + ' | '.join(fields) + ' |')
    lines += ['', '## Main results', '',
              '| Scope | Arm | Correct | Accuracy % | Wall s | Speedup | Inference share % | Allocated GiB | Reserved GiB | Gate median ms | Prune median ms |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in main['rows']:
        for dataset, row in [*arm['per_dataset'].items(), (arm['cohort'], arm['pooled'])]:
            fields = [dataset, arm['arm'], f"{row['correct']}/{row['questions']}"]
            fields += [markdown_number(row[k]) for k in ('accuracy_pct', 'wall_seconds', 'speedup_vs_qwen_1112')]
            fields += [markdown_number(100 * row['effective_inference_ratio'])]
            fields += [markdown_number(row[k]) for k in ('peak_allocated_gib', 'peak_reserved_gib',
                                                        'median_gate_ms', 'median_prune_ms')]
            lines.append('| ' + ' | '.join(fields) + ' |')
    lines += ['', 'OmniZip covers 106 audio-applicable MVBench questions and 1,190 questions overall. '
              'Its MVBench and pooled timings have no matched full-cohort speedup.', '',
              'Inference share is summed generation time divided by arm wall time. The gate and prune '
              'medians describe per-question telemetry, including the recorded preparation time copied '
              'onto questions that reuse the same video input.']
    (result / 'FINAL_REPORT.md').write_text('\n'.join(lines) + '\n')
