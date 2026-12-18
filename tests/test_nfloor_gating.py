"""CPU coverage for the isolated gate, real spawn path and orchestration."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import replace
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from eval.experiment import BASE, DATASET_COUNTS, EXP_ROOT, FLOORS, STAGING, configure_imports, read_json, write_json

configure_imports()

from eval.arm_config import MAIN_ARMS, Arm
from eval.evaluator import RealRuntime, digest
from fasteromni import pipeline
from fasteromni.cpu_worker import IsolatedCPUWorker
from fasteromni.encoder_cache import EncoderCacheHook
from fasteromni.prefetch_buffer import PrefetchRingBuffer
from tests.support.gpu_controller import Status, TOTAL, package, run_stages, validate_result
from tests.support.gpu_export_monitor import extract_verified
from tests.support.gpu_reporting import select_nfloor, verify_parity
from tests.support.gpu_shutdown_guard import power_off, verified_export, verified_local_package
from tests.support.legacy_gate import _prepare_gated as legacy_prepare_gated


@contextmanager
def preparation_fixture(module, valid):
    gops = [SimpleNamespace(num_frames=12, i_frame_pts=12 * i, end_time_sec=(i + 1) / 2)
            for i in range(valid)]
    analysis = SimpleNamespace(gops=gops, total_frames=12 * valid, num_gops=valid)

    def decode(_path, entries, *, stats):
        stats['returned_pts'] = [x.gop.i_frame_pts for x in entries if x.selected]
        return [object()] * len(stats['returned_pts']), 0

    def baseline(pipe, path, question='', max_frames=32, skip_audio=False):
        selected = module.SelectedFrames(conversation=[], videos=[], preprocess_ms=0, audio=None,
                                        use_audio_in_video=False, video_path=path, num_frames_input=32,
                                        frame_times_sec=tuple(range(32)), selection_strategy='baseline_uniform')
        return pipe._finalize_prepared(selected, {'mode': 'baseline_uniform', 'max_frames': max_frames})

    media = dict(common_origin_sec=0, audio_first_sec=None, video_duration_sec=60, video_time_base=(1, 24))
    with ExitStack() as stack:
        cls = module.SparseInferencePipeline
        for obj, patches in [(module, dict(parse_gops=lambda _: analysis, decode_i_frames=decode,
                             extract_audio_from_video=lambda *_, **__: (None, 16000),
                             configure_media_runtime=lambda **_: {})),
                             (cls, dict(_probe_media=lambda *_: media, _frames_to_video_tensor=lambda *_: None,
                                        _select_baseline=baseline))]:
            for name, replacement in patches.items():
                stack.enter_context(patch.object(obj, name, replacement))
        yield


def child_probe(video_path):
    """Run inside the isolated worker and exercise its normal selector dispatch."""
    from fasteromni import pipeline as imported_pipeline
    from fasteromni.cpu_prepare import execute_selector

    prepared = execute_selector('_prepare_gated', 'fasteromni.pipeline',
                                'SparseInferencePipeline._prepare_gated',
                                dict(video_path=video_path, n_floor=18))
    return dict(pipeline=str(Path(imported_pipeline.__file__).resolve()), pythonpath=os.environ['PYTHONPATH'],
                sys_path=sys.path[:1], gate_expected_retained=prepared.metadata['gate_expected_retained'],
                route=prepared.gate_route, actual_frames=prepared.num_frames_input,
                valid=prepared.metadata['gate_valid_gops'])


class RetentionTests(unittest.TestCase):
    def test_fixed_edge_cases_and_frame_cap(self):
        for valid in [*range(0, 16), *range(20, 36), 63, 64, 65, 100]:
            counts = [12] * valid + [9] * 3 if valid else []
            for cap in (0, 5, 32):
                for floor in (0, *FLOORS):
                    with self.subTest(valid=valid, floor=floor, cap=cap):
                        base = max(1, math.ceil(valid / 2))
                        expected = min(valid, max(floor, base)) if floor and valid else base
                        self.assertEqual(pipeline.compute_retained_frames(counts, max_frames=cap, n_floor=floor),
                                         (min(expected, cap) if cap else expected, valid, 10))

    def test_adaptive_mode_does_not_use_floor(self):
        for counts, expected in [((), (8, 0, 2)), ([1] * 9, (8, 0, 2)),
                                 ([4, 7, 12, 12, 20], (4, 4, 6)), ([20] * 64, (32, 64, 10))]:
            for floor in (0, *FLOORS):
                with self.subTest(counts=counts, floor=floor):
                    self.assertEqual(pipeline.compute_retained_frames(counts, gop_filter_mode='adaptive', n_floor=floor),
                                     expected)

    def test_legacy_fixed_counts_and_nonnegative_validation(self):
        self.assertEqual(pipeline.compute_retained_frames([12] * 24, keep_ratio=1.5, max_frames=0), (36, 24, 10))
        self.assertEqual(pipeline.compute_retained_frames([12] * 24, keep_ratio=1.5, max_frames=0, n_floor=16),
                         (24, 24, 10))
        self.assertEqual(pipeline.compute_retained_frames([8, 9, 10], min_gop_frames=9), (1, 2, 9))
        self.assertEqual(pipeline.compute_retained_frames([1] * 24, n_floor=18), (1, 0, 10))
        with self.assertRaisesRegex(ValueError, 'n_floor must be non-negative'):
            pipeline.compute_retained_frames([], n_floor=-1)
        with self.assertRaisesRegex(ValueError, 'n_floor must be non-negative'):
            Arm('invalid', n_floor=-1)

    def test_gate_routes_on_base_count(self):
        expected = [(4, 2, 'token_only', 2, 32), (5, 3, 'token_only', 3, 32),
                    (6, 3, 'token_only', 3, 32), (7, 4, 'frame_token', 7, 7), (24, 12, 'frame_token', 18, 18)]
        with tempfile.TemporaryDirectory() as directory:
            video = str(Path(directory) / 'fixture.mp4')
            Path(video).touch()
            for valid, base, route, retained, frames in expected:
                with self.subTest(valid=valid), preparation_fixture(pipeline, valid):
                    with pipeline.SparseInferencePipeline(prefetch_capacity=0) as pipe:
                        output = pipe._prepare_gated(video, n_floor=18)
                    self.assertEqual(output.gate_route, route)
                    self.assertEqual(output.num_frames_input, frames)
                    self.assertEqual(output.metadata['gate_expected_retained'], retained)
                    self.assertEqual(output.metadata['gate_base_retained'], base)
                    self.assertEqual(output.metadata['gate_n_floor'], 18)
                    self.assertEqual(output.metadata['preparation_policy']['gate_n_floor'], 18)
                    if route == 'frame_token':
                        self.assertEqual(output.metadata['preparation_policy']['n_floor'], 18)

    def test_cache_and_frame_identity_match_legacy_at_zero_floor(self):
        with tempfile.TemporaryDirectory() as directory:
            video = str(Path(directory) / 'fixture.mp4')
            Path(video).touch()
            for valid in (5, 24):
                with self.subTest(valid=valid), preparation_fixture(pipeline, valid):
                    with patch.object(pipeline.SparseInferencePipeline, "_prepare_gated", legacy_prepare_gated):
                        with pipeline.SparseInferencePipeline(prefetch_capacity=0) as original:
                            old = original._prepare_gated(video)
                    with pipeline.SparseInferencePipeline(prefetch_capacity=0) as trial:
                        zero = trial._prepare_gated(video, n_floor=0)
                        sixteen = trial._prepare_gated(video, n_floor=16)
                        twenty = trial._prepare_gated(video, n_floor=20)
                    self.assertEqual(old.cache_identity, zero.cache_identity)
                    fields = ('cache_identity', 'frame_indices', 'frame_pts', 'frame_times_sec')
                    self.assertEqual(digest({key: getattr(old, key) for key in fields}),
                                     digest({key: getattr(zero, key) for key in fields}))
                    self.assertEqual(old.metadata['preparation_policy'], zero.metadata['preparation_policy'])
                    self.assertEqual(zero.metadata['gate_n_floor'], 0)
                    self.assertNotEqual(sixteen.cache_identity, twenty.cache_identity)
                    if valid == 24:
                        self.assertEqual((sixteen.num_frames_input, twenty.num_frames_input), (16, 20))

    def test_public_and_evaluator_preparation_forward_floor(self):
        with pipeline.SparseInferencePipeline(prefetch_capacity=0) as pipe:
            with patch.object(pipe, '_execute_prepared') as execute:
                for method, default_floor in ((pipe.run_iframe_gated, 24), (pipe.run_naive, 0)):
                    method('video.mp4', 'question')
                    self.assertEqual(execute.call_args.args[3]['n_floor'], default_floor)
                    method('video.mp4', 'question', n_floor=20)
                    self.assertEqual(execute.call_args.args[3]['n_floor'], 20)
        runtime = RealRuntime.__new__(RealRuntime)
        runtime.pipe = Mock()
        runtime.arm = next(arm for arm in MAIN_ARMS if arm.name == 'fasteromni_full_nf20')
        for selector in ('gated', 'forced_iframe'):
            runtime.arm = replace(runtime.arm, selector=selector)
            runtime.prefetch({'video_path': 'video.mp4'})
            self.assertEqual(runtime.pipe.prefetch_video.call_args.kwargs['n_floor'], 20)


class CacheTests(unittest.TestCase):
    def test_video_cache_retains_only_pooled_features(self):
        import torch
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        pooled = torch.tensor([[0.0, -0.0, 1.5]], dtype=torch.bfloat16)
        output = BaseModelOutputWithPooling(last_hidden_state=torch.ones((4, 8)), pooler_output=pooled)
        video_encoder = Mock(return_value=output)
        thinker = SimpleNamespace(get_video_features=video_encoder, get_audio_features=Mock())
        cache = EncoderCacheHook(SimpleNamespace(thinker=thinker))
        cache.enable()
        self.addCleanup(cache.disable, clear_cache=True)
        pixels = torch.zeros((4, 2))
        grid = torch.tensor([[1, 2, 2]])
        with cache.active_cache_key('video'):
            miss = thinker.get_video_features(pixels, grid, return_dict=True)
            hit = thinker.get_video_features(pixels, grid, return_dict=True)

        self.assertIs(miss, output)
        self.assertIsNotNone(miss.last_hidden_state)
        self.assertIsInstance(hit, BaseModelOutputWithPooling)
        self.assertIsNone(hit.last_hidden_state)
        self.assertNotIn('last_hidden_state', hit)
        self.assertTrue(torch.equal(hit.pooler_output.view(torch.uint8), pooled.view(torch.uint8)))
        self.assertNotEqual(hit.pooler_output.data_ptr(), pooled.data_ptr())
        self.assertEqual(cache.stats()['resident_bytes'], pooled.numel() * pooled.element_size())
        self.assertEqual(video_encoder.call_count, 1)

    def test_prefetch_key_normalizes_zero_floor(self):
        for selector in ('_prepare_gated', '_select_naive'):
            with self.subTest(selector=selector):
                omitted = PrefetchRingBuffer._make_key('video.mp4', selector, {}, False)
                zero = PrefetchRingBuffer._make_key('video.mp4', selector, {'n_floor': 0}, False)
                default = PrefetchRingBuffer._make_key('video.mp4', selector, {'n_floor': 24}, False)
                self.assertEqual(omitted, zero)
                self.assertNotEqual(default, zero)


class SpawnTests(unittest.TestCase):
    def test_parent_and_spawn_use_local_pipeline_with_real_video(self):
        expected = str(STAGING / 'fasteromni/pipeline.py')
        paths = [str(EXP_ROOT)]
        self.assertEqual(str(Path(pipeline.__file__).resolve()), expected)
        self.assertEqual(sys.path[:1], paths)
        self.assertEqual(os.environ['PYTHONPATH'].split(os.pathsep)[:1], paths)
        with tempfile.TemporaryDirectory() as directory:
            video = str(Path(directory) / 'fixture.mp4')
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=64x64:r=24',
                            '-frames:v', '288', '-c:v', 'libx264', '-g', '12', '-keyint_min', '12',
                            '-sc_threshold', '0', '-threads', '1', '-pix_fmt', 'yuv420p', video],
                           check=True, timeout=20)
            worker = IsolatedCPUWorker()
            try:
                task = worker.run('probe', __name__, 'child_probe', {'video_path': video}, timeout=30)
            finally:
                worker.close()
        self.assertNotEqual(task.worker_pid, os.getpid())
        self.assertEqual(task.result['pipeline'], expected)
        self.assertEqual(task.result['sys_path'], paths)
        self.assertEqual(task.result['pythonpath'].split(os.pathsep)[:1], paths)
        self.assertEqual((task.result['route'], task.result['valid'], task.result['gate_expected_retained'],
                          task.result['actual_frames']), ('frame_token', 24, 18, 18))
        print(f'Parent and spawned CPU worker loaded {expected}', flush=True)


class ControllerTests(unittest.TestCase):
    def test_select_smallest_eligible_floor(self):
        cases = [({16: 400, 18: 401, 20: 402, 24: 401}, 16),
                 ({16: 399, 18: 400, 20: 401, 24: 402}, 18),
                 ({16: 399, 18: 399, 20: 399, 24: 402}, 24),
                 (dict.fromkeys(FLOORS, 400), 16)]
        for scores, expected in cases:
            with self.subTest(scores=scores):
                self.assertEqual(select_nfloor(scores)['selected_nfloor'], expected)
                self.assertEqual(select_nfloor(scores, fixed=20)['selected_nfloor'], 20)
        with self.assertRaises(ValueError):
            select_nfloor({16: 409})

    def test_schedule_counts_4288_queries_with_selected_full_receipt_reused(self):
        def supervised(_result, phase, dataset, arm, status, counted):
            key = (phase, dataset, arm)
            if key not in counted:
                status.update(done=status.done + (DATASET_COUNTS[dataset] if phase == 'formal' else 30))
                counted.add(key)
            return {'correct': 400}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status = Status(root)
            status.start()
            with patch('tests.support.gpu_controller.supervise_arm', side_effect=supervised) as supervise, ExitStack() as stack:
                for name in ('record_parity', 'calibration', 'sample_rows', 'pareto', 'main_table', 'report'):
                    stack.enter_context(patch(f'tests.support.gpu_controller.{name}', return_value={}))
                selection = run_stages(root, status, None)
            keys = [call.args[1:4] for call in supervise.call_args_list]
            self.assertEqual(len(keys), 13)
            self.assertEqual(len(set(keys)), 12)
            self.assertEqual(keys.count(('formal', 'Video-MME', 'fasteromni_full_nf16')), 2)
            self.assertEqual(selection['selected_nfloor'], 16)
            self.assertEqual(read_json(root / 'exp_status.json')['progress'], {'done': 4288, 'total': 4288})
            self.assertTrue(read_json(root / 'exp_status.json')['timestamp'].endswith('+08:00'))
            self.assertGreater(float((root / 'exp_heartbeat').read_text()), 0)
            status.success()
            self.assertTrue((root / 'exp_success').exists())

    def test_status_marks_failure_and_clears_stale_markers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'exp_success').touch()
            (root / 'exp_failed').touch()
            status = Status(root)
            status.start()
            self.assertFalse((root / 'exp_success').exists())
            self.assertFalse((root / 'exp_failed').exists())
            error = {'type': 'RuntimeError', 'msg': 'GPU fixture failure'}
            status.update('smoke', error=error)
            value = read_json(root / 'exp_status.json')
            self.assertFalse(value['healthy'])
            self.assertEqual(value['last_error'], error)
            self.assertTrue((root / 'exp_failed').exists())
            self.assertEqual(read_json(root / 'exp_errors.jsonl')['phase'], 'smoke')

    def test_mismatched_parity_cohorts_and_frame_condition(self):
        row = dict(dataset='MVBench', id=1, prediction='A', num_frames_input=12)
        with self.assertRaisesRegex(RuntimeError, 'Parity cohorts differ'):
            verify_parity([row], [], ('prediction',))
        changed = dict(row, num_frames_input=18, prediction='B')
        self.assertFalse(verify_parity([row], [changed], ('prediction',))['passed'])
        result = verify_parity([row], [changed], ('prediction',), only_same_frames=True)
        self.assertTrue(result['passed'])
        self.assertEqual((result['checked'], result['frame_count_changed']), (0, 1))

    def test_export_guard_requires_valid_ack_and_local_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = root / 'run'
            result.mkdir()
            write_json(result / 'FULL_SUCCESS.json', {'passed': True, 'questions': TOTAL})
            status = Status(root)
            status.start()
            with patch('tests.support.gpu_controller.ensure_disk'):
                package(result, status)
            ready = read_json(result / 'EXPORT_READY.json')
            write_json(result / 'SHUTDOWN_ALLOWED.json', ready)
            with patch('tests.support.gpu_shutdown_guard.subprocess.run', return_value=SimpleNamespace(returncode=0)) as run:
                self.assertFalse(power_off(result))
                run.assert_not_called()
                extract_verified(result / 'export.tgz', root / 'verified', ready)
                ack = dict(verified=True, **ready)
                write_json(result / 'EXPORT_ACK.json', dict(ack, archive_sha256='incorrect'))
                self.assertIsNone(verified_export(result))
                self.assertFalse(power_off(result))
                run.assert_not_called()
                write_json(result / 'EXPORT_ACK.json', ack)
                self.assertEqual(verified_export(result), ready)
                self.assertTrue(power_off(result))
                self.assertTrue(power_off(result))
                run.assert_called_once()
            with tempfile.TemporaryDirectory() as fallback_dir:
                fb = Path(fallback_dir)
                write_json(fb / 'FULL_SUCCESS.json', {'passed': True, 'questions': TOTAL})
                fb_status = Status(fb)
                fb_status.start()
                with patch('tests.support.gpu_controller.ensure_disk'):
                    package(fb, fb_status)
                fb_ready = verified_local_package(fb)
                self.assertIsNotNone(fb_ready)
                write_json(fb / 'SHUTDOWN_ALLOWED.json', {'reason': 'export_ack_timeout', 'ready': fb_ready})
                with patch('tests.support.gpu_shutdown_guard.subprocess.run', return_value=SimpleNamespace(returncode=0)) as fb_run:
                    self.assertTrue(power_off(fb))
                    fb_run.assert_called_once()
            with tempfile.TemporaryDirectory() as fail_dir:
                fd = Path(fail_dir)
                write_json(fd / 'FAILURE.json', {'phase': 'smoke', 'msg': 'boom'})
                write_json(fd / 'SHUTDOWN_ALLOWED.json', {'reason': 'controller_failure_timeout'})
                with patch('tests.support.gpu_shutdown_guard.subprocess.run', return_value=SimpleNamespace(returncode=0)) as fd_run:
                    self.assertTrue(power_off(fd))
                    fb_run.assert_called_once()
                    fd_run.assert_called_once()

    def test_protected_result_paths(self):
        for path in (EXP_ROOT, EXP_ROOT / 'fasteromni', BASE, BASE / 'run'):
            with self.subTest(path=path), self.assertRaises(RuntimeError):
                validate_result(path)
        self.assertEqual(validate_result(EXP_ROOT / 'runs/test'), EXP_ROOT / 'runs/test')


if __name__ == '__main__':
    unittest.main()
