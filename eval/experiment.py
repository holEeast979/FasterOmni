"""Paths, frozen inputs and source verification shared by the experiment."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timedelta, timezone

EXP_ROOT = Path(__file__).resolve().parents[1]
STAGING = EXP_ROOT
BASE = Path(os.environ.get('FASTEROMNI_BASELINE_ROOT', EXP_ROOT / 'baselines'))
EXPANDED = Path(os.environ.get('FASTEROMNI_DATA_ROOT', EXP_ROOT))
REFERENCE = EXPANDED / 'gpu_run_20261112'
PINS = Path(os.environ.get('FASTEROMNI_CHECKPOINT_PINS', EXP_ROOT / 'configs/checkpoint_pins.json'))
MODEL = Path(os.environ.get('FASTEROMNI_MODEL', 'Qwen/Qwen2.5-Omni-7B'))
AUTH = 'nfloor_gating_20261201_approved'
FLOORS = (16, 18, 20, 24)
DATASET_COUNTS = {'Video-MME': 518, 'NExT-QA': 566, 'MVBench': 238}
HISTORICAL_ARMS = ('qwen_uniform32', 'fastv_k2_r50', 'focus32', 'omnizip_joint_audio',
                   'fasteromni_off', 'fasteromni_full')
MANIFEST_HASHES = {
    'expanded_holdout.jsonl': 'a428080989c6d6f16b4677a7320e0ff5c2c52ea27f17f6566e492a642de935c1',
    'smoke_mvbench30.jsonl': 'c32bb9bd282d0e8074e3a3d4574e3e3f64879acec9375fe792f956ec54b48379',
}
WARMUP_HASH = '7d65ae83c741c78e66ea152edeb0eafd785636e18372861a3de5bfbdd53dbbb6'
PINS_HASH = '4f9b9331254f001571e127dd8c8ebf0db243e8da403bcd4a6d1e71eed7610304'


def configure_imports():
    # Spawn inherits both the parent's sys.path and its environment. Keep
    # explicit launchers and Python-launched children in the same order.
    paths = [str(EXP_ROOT)]
    forbidden = {EXP_ROOT}

    def shared_path(path):
        return Path(path or '.').resolve() in forbidden

    sys.path[:] = paths + [path for path in sys.path if not shared_path(path)]
    inherited = os.environ.get('PYTHONPATH', '').split(os.pathsep)
    os.environ['PYTHONPATH'] = os.pathsep.join(paths + [p for p in inherited if p and not shared_path(p)])
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True


def verify_pipeline_origin():
    from fasteromni import pipeline

    source = Path(pipeline.__file__).resolve()
    if source != STAGING / 'fasteromni/pipeline.py':
        raise RuntimeError(f'Unexpected FasterOmni pipeline source: {source}')
    return str(source)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def require_hash(path, expected):
    actual = sha(path)
    if actual != expected:
        raise RuntimeError(f'SHA256 mismatch for {path}: expected {expected}, got {actual}')
    return actual


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def rows_by_id(rows):
    index = {(row['dataset'], str(row['id'])): row for row in rows}
    if len(index) != len(rows):
        raise RuntimeError('Duplicate dataset/question ID')
    return index


def sources():
    roots = [EXP_ROOT.glob('*.py'), EXP_ROOT.glob('*.sh'), (EXP_ROOT / 'tests').rglob('*.py'),
             (EXP_ROOT / 'fasteromni').rglob('*.py'), (EXP_ROOT / 'baselines').rglob('*.py'),
             (EXP_ROOT / 'eval').rglob('*.py')]
    return {str(path.relative_to(EXP_ROOT)): sha(path) for path in sorted(
        path for group in roots for path in group if path.is_file()
        and '__pycache__' not in path.parts and '.bak' not in path.name
        and path.suffix not in {'.pyc', '.DS_Store'})}


def reference_paths():
    yield 'ENVIRONMENT.json'
    for dataset in DATASET_COUNTS:
        for arm in HISTORICAL_ARMS:
            for name in ('per_sample.jsonl', 'ARM_COMPLETE.json'):
                yield f'formal/{dataset}/{arm}/{name}'
    for arm in ('qwen_uniform32', 'fasteromni_full'):
        for name in ('per_sample.jsonl', 'ARM_COMPLETE.json'):
            yield f'smoke/MVBench/{arm}/{name}'


def verify_lock(expanded=EXPANDED, reference=REFERENCE, *, remote=False):
    lock = read_json(EXP_ROOT / 'SOURCE_LOCK.json')
    if lock['sources'] != sources():
        raise RuntimeError('Experiment source lock changed')
    if lock['manifests'] != MANIFEST_HASHES:
        raise RuntimeError('Frozen manifest definitions changed')
    for name, expected in MANIFEST_HASHES.items():
        require_hash(expanded / 'data' / name, expected)
    if set(lock['reference']) != set(reference_paths()):
        raise RuntimeError('Historical reference inventory changed')
    for name, expected in lock['reference'].items():
        require_hash(reference / name, expected)
    if remote:
        require_hash(BASE / 'data/smoke_18.jsonl', WARMUP_HASH)
        require_hash(PINS, PINS_HASH)
    return lock
