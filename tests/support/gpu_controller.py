"""Run the source-locked n_floor sweep and matched 1,322-question evaluation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
from importlib import metadata
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback

from eval.arm_config import MAIN_ARMS
from eval.experiment import (AUTH, BASE, DATASET_COUNTS, EXPANDED, EXP_ROOT, FLOORS, MODEL, PINS, REFERENCE,
                        configure_imports, now, read_json, read_rows, rows_by_id, sha, sources, verify_lock,
                        verify_pipeline_origin, write_json)
from .gpu_reporting import (REUSE_FIELDS, SMOKE_FIELDS, calibration, main_table, pareto, report,
                           select_nfloor, verify_parity)
from .gpu_shutdown_guard import EXPORT_ACK_TIMEOUT_SECONDS, power_off, verified_export, verified_local_package

ARMS = {arm.name: arm for arm in MAIN_ARMS}
PHASES = ('smoke', 'calib_videomme30', 'formal')
TOTAL = 3 * 30 + len(FLOORS) * 518 + 518 + 2 * 566 + 2 * 238
MIN_DISK = 5 * 1024**3


@contextmanager
def exclusive(path):
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Status:
    def __init__(self, root=Path('/tmp')):
        self.root = root
        self.done = 0
        self.phase = 'preflight'

    def start(self):
        for name in ('exp_status.json', 'exp_errors.jsonl', 'exp_success', 'exp_failed', 'exp_heartbeat'):
            (self.root / name).unlink(missing_ok=True)
        self.update()

    def update(self, phase=None, *, done=None, error=None):
        if phase is not None and phase != self.phase:
            self.phase = phase
            print(f'{now()} {phase}', flush=True)
        if done is not None:
            if not self.done <= done <= TOTAL:
                raise RuntimeError(f'Invalid experiment progress {self.done} → {done}')
            self.done = done
        stamp = now()
        write_json(self.root / 'exp_status.json', dict(timestamp=stamp, phase=self.phase,
                   progress=dict(done=self.done, total=TOTAL), healthy=error is None, last_error=error))
        heartbeat = self.root / 'exp_heartbeat.tmp'
        heartbeat.write_text(f'{time.time()}\n')
        heartbeat.replace(self.root / 'exp_heartbeat')
        if error:
            with (self.root / 'exp_errors.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(time=stamp, phase=self.phase, **error)) + '\n')
            (self.root / 'exp_failed').touch()

    def success(self):
        if self.done != TOTAL:
            raise RuntimeError('Cannot publish success before completing all scheduled questions')
        self.update('complete')
        (self.root / 'exp_success').touch()


def ensure_disk(result):
    if shutil.disk_usage(result).free < MIN_DISK:
        raise RuntimeError('Free disk below 5 GiB')


def cpu_info():
    cpu = Path('/proc/cpuinfo').read_text().splitlines()
    model = next(line.partition(':')[2].strip() for line in cpu if line.startswith('model name'))
    return dict(cpu_model=model, cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip())


def gpu_info():
    import torch

    if not torch.cuda.is_available() or 'RTX 5090' not in torch.cuda.get_device_name():
        raise RuntimeError('A CUDA-visible NVIDIA GeForce RTX 5090 is required')
    driver_gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                         '--format=csv,noheader'], text=True).strip()
    if 'RTX 5090' not in driver_gpu:
        raise RuntimeError('nvidia-smi did not report the requested RTX 5090')
    return dict(driver_gpu=driver_gpu, gpu_name=torch.cuda.get_device_name(), torch_cuda=torch.version.cuda,
                torch_build=str(torch.__version__))


def preflight(result, status):
    ensure_disk(result)
    machine = dict(**cpu_info(), **gpu_info())
    lock = verify_lock(remote=True)
    pins = read_json(PINS)
    status.update()
    source_lock_sha256 = sha(EXP_ROOT / 'SOURCE_LOCK.json')
    offline = read_json(EXP_ROOT / 'CPU_PREFLIGHT_PASS.json')
    if (not offline['passed'] or offline['source_lock_sha256'] != source_lock_sha256 or
            offline['video_file_stats_verified'] != 766 or len(offline['real_media_gop_checks']) != 9 or
            offline['pipeline_source'] != str(EXP_ROOT / 'fasteromni/pipeline.py')):
        raise RuntimeError('A matching remote CPU preflight receipt is required')
    versions = {name: metadata.version(name) for name in
                ('torch', 'torchvision', 'transformers', 'numpy', 'av', 'qwen-omni-utils', 'librosa')}
    stable = dict(**machine, libraries=versions, python=sys.version, source_lock_sha256=source_lock_sha256,
                  pipeline_source=verify_pipeline_origin(), sources=lock, model_revision=pins['revision'])
    env_path = result / 'ENVIRONMENT.json'
    if env_path.exists():
        old = read_json(env_path)
        for key, value in stable.items():
            if old.get(key) != value:
                raise RuntimeError(f'Run environment changed in {key}. Use a new result directory.')
    model_hashes = {}
    for name, expected in pins['files'].items():
        path = MODEL / name
        actual = dict(bytes=path.stat().st_size, sha256=sha(path))
        if actual != expected:
            raise RuntimeError(f'Checkpoint pin mismatch for {name}')
        model_hashes[name] = actual
        write_json(result / 'MODEL_HASH_PROGRESS.json', model_hashes)
        status.update()
    model_configs = {p.name: sha(p) for p in MODEL.iterdir() if p.is_file() and p.suffix in {'.json', '.txt', '.pt'}}
    historical = read_json(REFERENCE / 'ENVIRONMENT.json')
    if model_configs != historical['model_config_sha256']:
        raise RuntimeError('Model/tokenizer configuration differs from the 11.12 run')
    write_json(env_path, dict(**stable, timestamp=now(), model_files=model_hashes, model_configs=model_configs,
                              historical_environment={key: historical[key] for key in
                                                      ('torch', 'transformers', 'python', 'cpu_model', 'cpu_max', 'driver_gpu')},
                              checkpoint_pins_sha256=sha(PINS), free_bytes=shutil.disk_usage(result).free,
                              arm_configs=[arm.asdict() for arm in MAIN_ARMS]))


def sample_rows(phase, dataset):
    if phase == 'smoke':
        return read_rows(EXPANDED / 'data/smoke_mvbench30.jsonl')
    rows = [row for row in read_rows(EXPANDED / 'data/expanded_holdout.jsonl') if row['dataset'] == dataset]
    return rows[:30] if phase == 'calib_videomme30' else rows


def arm_path(result, phase, dataset, arm):
    return result / phase / dataset / arm


def check_child_rows(path, expected, arm_config):
    rows = read_rows(path)
    actual = rows_by_id(rows)
    if actual.keys() != expected.keys():
        raise RuntimeError(f'Arm returned the wrong questions: {path}')
    for key, row in actual.items():
        sample = expected[key]
        if (row['status'] != 'ok' or row.get('error') or row['arm_config'] != arm_config or
                row['video_path'] != sample['video_path']):
            raise RuntimeError(f'Unexpected result at {path}: {key}')
    return rows


def child(args):
    env_path = args.result / 'ENVIRONMENT.json'
    environment = read_json(env_path)
    if (environment['source_lock_sha256'] != sha(EXP_ROOT / 'SOURCE_LOCK.json') or
            sources() != environment['sources']['sources'] or verify_pipeline_origin() != environment['pipeline_source']):
        raise RuntimeError('Arm source changed since controller preflight')
    from eval.evaluator import Evaluator, GlobalFatal, RealRuntime

    arm = ARMS[args.arm]
    rows = sample_rows(args.phase, args.dataset)
    expected = rows_by_id(rows)
    output = arm_path(args.result, args.phase, args.dataset, args.arm)
    output.mkdir(parents=True, exist_ok=False)
    warmup = next(row for row in read_rows(BASE / 'data/smoke_18.jsonl') if row['audio_present'])
    config = arm.asdict()
    write_json(output / 'ARM_START.json', dict(timestamp=now(), planned=len(rows), arm=config,
               pipeline_source=environment['pipeline_source']))

    class AuditedEvaluator(Evaluator):
        def append(self, row):
            super().append(row)
            if row.get('status') != 'ok' or row.get('error'):
                write_json(output / 'ROW_STOP.json', row)
                raise GlobalFatal(f"Inference error for {row['id']}: {row.get('error')}")

    runtime = RealRuntime(MODEL, audit_pixels=args.phase == 'smoke')
    try:
        evaluator = AuditedEvaluator(output, runtime, scope='nfloor_gating_20261201 real GPU',
                                     warmup_sample=warmup, stage='smoke' if args.phase == 'smoke' else 'formal',
                                     guard=lambda: ensure_disk(args.result))
        summary = evaluator.run_arm(arm, rows)
    finally:
        runtime.close()
    path = output / 'per_sample.jsonl'
    actual = check_child_rows(path, expected, config)
    write_json(output / 'ARM_COMPLETE.json', dict(passed=True, phase=args.phase, dataset=args.dataset,
               arm=args.arm, arm_config=config, planned=len(rows), correct=sum(row['correct'] for row in actual),
               source_lock_sha256=environment['source_lock_sha256'], per_sample_sha256=sha(path),
               timestamp=now(), summary=summary))


def completed(output, phase, dataset, arm, expected, source_lock):
    receipt = read_json(output / 'ARM_COMPLETE.json')
    path = output / 'per_sample.jsonl'
    bindings = dict(passed=True, phase=phase, dataset=dataset, arm=arm, arm_config=ARMS[arm].asdict(),
                    planned=len(expected), source_lock_sha256=source_lock, per_sample_sha256=sha(path))
    if any(receipt.get(key) != value for key, value in bindings.items()):
        raise RuntimeError(f'Completion receipt mismatch for {output}')
    rows = check_child_rows(path, expected, bindings['arm_config'])
    if receipt['correct'] != sum(row['correct'] for row in rows) or receipt['summary']['arm_wall_ms'] <= 0:
        raise RuntimeError(f'Completion accuracy or timing mismatch for {output}')
    return receipt


def stop_child(worker):
    if worker.poll() is not None:
        return
    try:
        os.killpg(worker.pid, signal.SIGTERM)
        worker.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(worker.pid, signal.SIGKILL)
        worker.wait(timeout=10)
    except ProcessLookupError:
        pass


def count_appended_rows(path, offset):
    if not path.exists():
        return offset, 0
    with path.open('rb') as stream:
        stream.seek(offset)
        block = stream.read()
    last_newline = block.rfind(b'\n') + 1
    return offset + last_newline, block.count(b'\n')


def supervise_arm(result, phase, dataset, arm, status, counted):
    key = (phase, dataset, arm)
    output = arm_path(result, *key)
    expected = rows_by_id(sample_rows(phase, dataset))
    source_lock = sha(EXP_ROOT / 'SOURCE_LOCK.json')
    starting_progress = status.done
    label = '/'.join(key)
    status.update(label)
    ensure_disk(result)
    if not (output / 'ARM_COMPLETE.json').exists():
        if output.exists():
            interrupted = result / 'interrupted_arms'
            interrupted.mkdir(exist_ok=True)
            output.rename(interrupted / (label.replace('/', '_') + f'_{time.time_ns()}'))
        log = result / 'logs' / (label.replace('/', '_') + '.log')
        log.parent.mkdir(exist_ok=True)
        environment = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                           OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
        command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--execute-gpu',
                   '--authorization', AUTH, '--mode', 'child', '--result', str(result),
                   '--phase', phase, '--dataset', dataset, '--arm', arm]
        with log.open('a') as stream:
            worker = subprocess.Popen(command, cwd=EXP_ROOT, env=environment, stdin=subprocess.DEVNULL,
                                      stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                offset = processed = 0
                started = last_progress = time.monotonic()
                while worker.poll() is None:
                    offset, appended = count_appended_rows(output / 'per_sample.jsonl', offset)
                    processed += appended
                    if appended:
                        last_progress = time.monotonic()
                    status.update(done=starting_progress + min(processed, len(expected)))
                    ensure_disk(result)
                    if time.monotonic() - last_progress > 900:
                        raise RuntimeError(f'No query progress in 15 minutes for {label}')
                    if time.monotonic() - started > 8 * 3600:
                        raise RuntimeError(f'Eight-hour arm timeout for {label}')
                    time.sleep(3)
                _, appended = count_appended_rows(output / 'per_sample.jsonl', offset)
                status.update(done=starting_progress + min(processed + appended, len(expected)))
                if worker.returncode:
                    raise RuntimeError(f'{label} exited {worker.returncode}. See {log}')
            finally:
                stop_child(worker)
    receipt = completed(output, *key, expected, source_lock)
    if key not in counted:
        status.update(done=starting_progress + len(expected))
        counted.add(key)
    return receipt


def record_parity(path, current, old, fields, *, only_same_frames=False):
    data = verify_parity(read_rows(current / 'per_sample.jsonl'), read_rows(old / 'per_sample.jsonl'),
                         fields, only_same_frames=only_same_frames)
    write_json(path, data)
    if not data['passed']:
        raise RuntimeError(f"{len(data['mismatches'])} parity mismatches. See {path}")
    return data


def run_stages(result, status, fixed):
    counted = set()

    def run(phase, dataset, arm):
        return supervise_arm(result, phase, dataset, arm, status, counted)

    smoke = {}
    for arm, old_arm in [('qwen_uniform32', 'qwen_uniform32'), ('fasteromni_full_nf0', 'fasteromni_full')]:
        run('smoke', 'MVBench', arm)
        smoke[arm] = record_parity(result / f'SMOKE_{arm}_PARITY.json',
                                   arm_path(result, 'smoke', 'MVBench', arm),
                                   arm_path(REFERENCE, 'smoke', 'MVBench', old_arm), SMOKE_FIELDS)
    write_json(result / 'SMOKE30_PASS.json', dict(passed=True, checked_calls=60, parity=smoke))
    run('calib_videomme30', 'Video-MME', 'qwen_uniform32')
    timing = calibration(result, REFERENCE, sample_rows('calib_videomme30', 'Video-MME'))

    correct = {floor: run('formal', 'Video-MME', f'fasteromni_full_nf{floor}')['correct'] for floor in FLOORS}
    sweep = pareto(result, REFERENCE)
    selection = select_nfloor(correct, fixed)
    write_json(result / 'SELECTED_NFLOOR.json', selection)
    floor = selection['selected_nfloor']
    off, full = f'fasteromni_off_nf{floor}', f'fasteromni_full_nf{floor}'

    for dataset in DATASET_COUNTS:
        run('formal', dataset, off)
        run('formal', dataset, full)
        record_parity(result / f'{dataset}_REUSE_PARITY.json', arm_path(result, 'formal', dataset, full),
                      arm_path(result, 'formal', dataset, off), REUSE_FIELDS)
    record_parity(result / 'MVBench_SAME_FRAME_COUNT_PARITY.json', arm_path(result, 'formal', 'MVBench', full),
                  arm_path(REFERENCE, 'formal', 'MVBench', 'fasteromni_full'), SMOKE_FIELDS, only_same_frames=True)
    if status.done != TOTAL:
        raise RuntimeError(f'Unexpected completed-call total {status.done}')
    status.update('reporting')
    main = main_table(result, REFERENCE, floor)
    report(result, sweep, main, selection, timing)
    return selection


def package(result, status):
    status.update('exporting')
    ensure_disk(result)
    excluded = {'EXPORT_MANIFEST.json', 'EXPORT_READY.json', 'EXPORT_ACK.json', 'export.tgz', 'export.tgz.tmp',
                'controller.log', 'shutdown_guard.log', 'POWER_REQUEST.json', 'SHUTDOWN_ALLOWED.json',
                'SHUTDOWN.lock', 'CONTROLLER.lock'}
    files = {}
    for path in sorted(result.rglob('*')):
        if path.is_symlink():
            raise RuntimeError(f'Symbolic link in run output: {path}')
        if path.is_file() and path.name not in excluded:
            files[str(path.relative_to(result))] = sha(path)
    write_json(result / 'EXPORT_MANIFEST.json', files)
    temp = result / 'export.tgz.tmp'
    with tarfile.open(temp, 'w:gz', compresslevel=4) as archive:
        for name in [*files, 'EXPORT_MANIFEST.json']:
            archive.add(result / name, arcname=name, recursive=False)
            if time.time() - float((status.root / 'exp_heartbeat').read_text()) > 15:
                status.update()
                ensure_disk(result)
    temp.replace(result / 'export.tgz')
    write_json(result / 'EXPORT_READY.json', dict(archive_sha256=sha(result / 'export.tgz'),
               manifest_sha256=sha(result / 'EXPORT_MANIFEST.json'), files=len(files), timestamp=now()))


def validate_result(path):
    result = path.resolve()
    for protected in (EXPANDED / 'data', BASE, MODEL, PINS.parent):
        protected = protected.resolve()
        if result.is_relative_to(protected) or protected.is_relative_to(result):
            raise RuntimeError('Result directory overlaps protected experiment inputs')
    if EXP_ROOT.is_relative_to(result) or (result.is_relative_to(EXP_ROOT) and
            (not result.is_relative_to(EXP_ROOT / 'runs') or result == EXP_ROOT / 'runs')):
        raise RuntimeError('Result directory overlaps package sources. Use a directory below runs/.')
    return result


def controller(args):
    result = validate_result(args.result)
    result.mkdir(parents=True, exist_ok=True)
    with exclusive(Path('/tmp/nfloor_gating_20261201.lock')), exclusive(result / 'CONTROLLER.lock'):
        config_path = result / 'RUN_CONFIG.json'
        config = dict(fixed_best_nfloor=args.fixed_best_nfloor)
        if config_path.exists() and read_json(config_path) != config:
            raise RuntimeError('Floor override differs from this run. Use a new result directory.')
        if (result / 'POWER_REQUEST.json').exists():
            raise RuntimeError('This run already requested shutdown. Use a new result directory.')
        status = Status()
        status.start()
        for name in ('FAILURE.json', 'FULL_SUCCESS.json', 'EXPORT_READY.json', 'SHUTDOWN_ALLOWED.json'):
            (result / name).unlink(missing_ok=True)
        write_json(config_path, config)
        try:
            preflight(result, status)
            selection = run_stages(result, status, args.fixed_best_nfloor)
            verify_lock(remote=True)
            write_json(result / 'FULL_SUCCESS.json', dict(passed=True, questions=TOTAL,
                       selected_nfloor=selection['selected_nfloor'], timestamp=now()))
            package(result, status)
            shutdown_token = None
            if args.auto_shutdown:
                ack_wait_started = time.monotonic()
                while True:
                    status.update('waiting_for_export_ack')
                    ready = verified_export(result)
                    if ready is not None:
                        shutdown_token = dict(reason='verified_export_ack', ready=ready, timestamp=now())
                        break
                    if time.monotonic() - ack_wait_started >= EXPORT_ACK_TIMEOUT_SECONDS:
                        local_ready = verified_local_package(result)
                        if local_ready is None:
                            raise RuntimeError('Local export archive failed verification after ACK timeout')
                        shutdown_token = dict(reason='export_ack_timeout', ready=local_ready, timestamp=now(),
                                              timeout_seconds=EXPORT_ACK_TIMEOUT_SECONDS)
                        break
                    time.sleep(5)
            status.success()
            if args.auto_shutdown:
                write_json(result / 'SHUTDOWN_ALLOWED.json', shutdown_token)
        except BaseException as error:
            failure = dict(type=type(error).__name__, msg=str(error) or repr(error))
            status.update(error=failure)
            write_json(result / 'FAILURE.json', dict(timestamp=now(), phase=status.phase, **failure,
                       traceback=traceback.format_exc()))
            raise
        if args.auto_shutdown:
            power_off(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-gpu', action='store_true')
    parser.add_argument('--authorization', required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--fixed-best-nfloor', type=int, choices=FLOORS, default=24)
    parser.add_argument('--auto-shutdown', action='store_true')
    parser.add_argument('--mode', choices=('controller', 'child'), default='controller', help=argparse.SUPPRESS)
    parser.add_argument('--phase', choices=PHASES, help=argparse.SUPPRESS)
    parser.add_argument('--dataset', choices=DATASET_COUNTS, help=argparse.SUPPRESS)
    parser.add_argument('--arm', choices=ARMS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.execute_gpu or args.authorization != AUTH:
        parser.error('Explicit GPU execution and experiment authorization are required')
    args.result = args.result.resolve()
    configure_imports()
    if args.mode == 'child':
        if not all((args.phase, args.dataset, args.arm)):
            parser.error('Internal arm execution requires --phase, --dataset and --arm')
        child(args)
    else:
        controller(args)


if __name__ == '__main__':
    main()
