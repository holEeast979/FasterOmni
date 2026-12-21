"""CPU checks with a real SDPA Qwen3 decoder and small media encoders."""

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
import re
import shutil
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.feature_extraction_utils import BatchFeature

from eval.arm_config import GENERALIZATION_ARMS, MAIN_ARMS
from eval.evaluator import Evaluator, RealRuntime
from fasteromni import GenerationOutput, ModelBackend, PreparedModelInputs, list_backends, register_backend, resolve_backend
from fasteromni.backends import _BACKENDS
from fasteromni.encoder_cache import EncoderCacheHook
from fasteromni.minicpm_backend import (
    generate_minicpmo, is_minicpmo_model, partition_audio_for_frames, prepare_minicpmo_inputs,
)
from fasteromni.pipeline import SelectedFrames, SparseInferencePipeline
from fasteromni.time_alignment import MediaTimeline
from fasteromni.token_plugins.calibration import CalibrationResult, calibrate_layers, capture_first_next_token_logits
from fasteromni.token_plugins.vtw import VTWAdapter


class MiniConfig(Qwen3Config):
    model_type = "minicpmo"
    audio_chunk_length = 1.0


class MiniTextDecoder(Qwen3ForCausalLM):
    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs):
        if past_key_values is not None and past_key_values.get_seq_length() > 0:
            inputs_embeds = None
        return super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs,
        )


class FakeMiniCPMO(nn.Module):
    terminators = ["<|im_end|>", "<|endoftext|>"]

    def __init__(self):
        super().__init__()
        self.config = MiniConfig(
            hidden_size=64, intermediate_size=128, head_dim=16, vocab_size=128, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, bos_token_id=None, eos_token_id=None,
            attn_implementation="sdpa",
        )
        self.llm = MiniTextDecoder(self.config)
        self.vpm = nn.Linear(3, 8)
        self.resampler = nn.Linear(8, 128)
        self.apm = nn.Conv1d(80, 8, 1)
        self.audio_projection_layer = nn.Linear(8, 64)
        self.audio_avg_pooler = nn.AvgPool1d(2)

    @property
    def device(self):
        return next(self.parameters()).device

    def get_vision_embedding(self, data):
        if "vision_hidden_states" in data:
            return data["vision_hidden_states"]
        pixels = torch.stack(data["pixel_values"][0])
        return [self.resampler(self.vpm(pixels)).reshape(-1, 2, 64)]

    def get_audio_embedding(self, data, chunk_length=-1, dummy=True):
        features = data.get("audio_features", [])
        if len(features) == 0:
            return []
        return [list(self.audio_projection_layer(self.audio_avg_pooler(self.apm(features)).transpose(1, 2)))]

    def get_vllm_embedding(self, data):
        visual = self.get_vision_embedding(data)
        embeddings = self.llm.model.embed_tokens(data["input_ids"])
        for (start, end), feature in zip(data["image_bound"][0], visual[0]):
            embeddings[0, start:end] = feature
        return embeddings, visual

    def get_omni_embedding(self, data, input_embeddings, chunk_length):
        audio = self.get_audio_embedding(data, chunk_length=chunk_length)
        if audio:
            for (start, end), feature in zip(data["audio_bounds"][0], audio[0]):
                input_embeddings[0, start:end] = feature
        return input_embeddings


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True,
                              use_tts_template="<audio>" in messages[0]["content"], enable_thinking=False)
        return messages[0]["content"]

    def convert_tokens_to_ids(self, token):
        return 1000 if token == "<|im_end|>" else 1001

    def decode(self, ids):
        return " ".join(map(str, ids))


class FakeProcessor:
    tokenizer = FakeTokenizer()

    def __call__(self, prompts, images, audios, audio_parts, **options):
        assert len(prompts) == len(images) == len(audios) == 1
        assert all(image.mode == "RGB" for image in images[0])
        assert audio_parts is None
        assert options == dict(max_slice_nums=1, use_image_id=False, stream_input=False,
                               return_tensors="pt", max_length=32768)
        ids, images_bounds, audio_bounds = [1], [], []
        for tag in re.findall(r"<(?:image|audio)>", prompts[0]):
            ids.append(2)
            bounds = images_bounds if tag == "<image>" else audio_bounds
            bounds.append((len(ids), len(ids) + 2))
            ids.extend([3, 3, 4])
        assert len(images_bounds) == len(images[0]) and len(audio_bounds) == len(audios[0])
        ids.extend([10 + ord(char) % 90 for char in prompts[0].split("\n")[-1]])
        pixels = [torch.tensor(np.asarray(image).mean(axis=(0, 1)), dtype=torch.float32) / 255 for image in images[0]]
        features = torch.tensor([[float(chunk.mean())] for chunk in audios[0]]).unsqueeze(-1)
        return BatchFeature({
            "input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
            "pixel_values": [pixels], "tgt_sizes": [torch.tensor([[4, 4]] * len(pixels))],
            "image_bound": [images_bounds], "audio_bounds": [audio_bounds],
            "audio_features": features.expand(-1, 80, 4).contiguous() if audios[0] else [],
            "audio_feature_lens": [torch.tensor([len(chunk) for chunk in audios[0]])],
        })


@pytest.fixture
def model_and_proc():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(41)
    try:
        yield FakeMiniCPMO().eval(), FakeProcessor()
    finally:
        torch.set_num_threads(previous)


def selected(times=(0.0, 0.5), *, audio=True):
    waveform = np.linspace(-0.5, 0.5, 16000, dtype=np.float32)
    return SelectedFrames(
        conversation=[], videos=[torch.ones(2, 3, 4, 4) * 100],
        audio=[waveform] if audio else None, use_audio_in_video=audio, num_frames_input=2,
        frame_indices=[0, 12], frame_times_sec=times, video_path="sample.mp4",
        timeline=MediaTimeline(times, 1.0), has_audio=audio, source_has_audio=audio,
        cache_identity=hashlib.sha256(repr(times).encode()).hexdigest(),
    )


def test_partition_audio():
    waveform = np.arange(16000, dtype=np.float32)
    chunks = partition_audio_for_frames(waveform, (0, 0.5, 1))
    assert [len(group[0]) for group in chunks] == [4000, 8000, 4000]
    np.testing.assert_array_equal(np.concatenate([group[0] for group in chunks]), waveform)
    assert partition_audio_for_frames(None, (0, 1)) == [[], []]
    chunks = partition_audio_for_frames(waveform, (0, 0.02))
    np.testing.assert_array_equal(chunks[0][0][:160], waveform[:160])
    assert len(chunks[0][0]) == 1600 and not np.any(chunks[0][0][160:])
    waveform = np.arange(801601, dtype=np.float32)
    chunks = partition_audio_for_frames(waveform, (0,))[0]
    assert [len(chunk) for chunk in chunks] == [400000, 400000, 1601]
    np.testing.assert_array_equal(np.concatenate(chunks), waveform)
    waveform = waveform[:400001]
    chunks = partition_audio_for_frames(waveform, (0,))[0]
    assert [len(chunk) for chunk in chunks] == [398401, 1600]
    np.testing.assert_array_equal(np.concatenate(chunks), waveform)


def test_partition_audio_aligns_boundaries_to_stream_start():
    waveform = np.arange(18000, dtype=np.float32)
    times = (0, 0.5, 1.5)
    for group, default in zip(partition_audio_for_frames(waveform, times, audio_start_sec=0.0),
                              partition_audio_for_frames(waveform, times)):
        np.testing.assert_array_equal(group[0], default[0])
    first, middle, last = partition_audio_for_frames(waveform, times, audio_start_sec=0.138)
    np.testing.assert_array_equal(first[0], waveform[:1792])
    np.testing.assert_array_equal(middle[0], waveform[1792:13792])
    np.testing.assert_array_equal(last[0], waveform[13792:])


@pytest.mark.parametrize(("timeline_start", "legacy_start_ms", "first_chunk"), [
    (None, None, 4000), (None, 138, 1792), (0.138, 0, 1792), (0.0, 138, 4000),
])
def test_input_audio_offset_precedence(model_and_proc, timeline_start, legacy_start_ms, first_chunk):
    model, proc = model_and_proc
    media = selected()
    if timeline_start is not None:
        media.timeline = replace(media.timeline, audio_start_sec=timeline_start, audio_end_sec=timeline_start + 1.0)
    media.audio_start_ms = legacy_start_ms
    inputs, *_ = prepare_minicpmo_inputs(model, proc, media, "Question?")
    assert inputs["audio_feature_lens"][0].tolist() == [first_chunk, 16000 - first_chunk]


def test_registered_backend_consumes_prepared_media_with_cache_and_vtw(model_and_proc):
    _, proc = model_and_proc

    class ThirdPartyModel(FakeMiniCPMO):
        def get_vision_embedding(self, data):
            return self.encode_frames(torch.stack(data["pixel_values"][0]), data["tgt_sizes"][0])

        def encode_frames(self, pixels, grid):
            return [self.resampler(self.vpm(pixels)).reshape(-1, 2, 64)]

    class ThirdPartyBackend(ModelBackend):
        name = "third-party-test"

        def matches(self, model_or_dir):
            return model_or_dir == "third-party/checkpoint" or isinstance(model_or_dir, ThirdPartyModel)

        def load_model(self, model_dir, dtype):
            assert dtype == torch.bfloat16
            model = ThirdPartyModel().eval()
            model.config.model_type = "qwen3"
            assert not is_minicpmo_model(model)
            return model, proc, None

        def prepare_inputs(self, model, processor, media, question):
            return PreparedModelInputs(*prepare_minicpmo_inputs(model, processor, media, question))

        def generate(self, model, processor, inputs, *, max_new_tokens):
            text, ids = generate_minicpmo(model, processor, inputs, max_new_tokens=max_new_tokens)
            return GenerationOutput(text, ids.numel(), ids.tolist())

        def encoder_cache_config(self, model):
            return dict(video="encode_frames", audio=None, mode="generic")

    previous = list_backends()
    backend = ThirdPartyBackend()
    register_backend(backend)
    try:
        with SparseInferencePipeline(model_dir="third-party/checkpoint", encoder_cache_enabled=True,
                                     token_module="vtw", vtw_layers=2) as pipe:
            media = selected(audio=False)
            first = pipe.consume_prepared(media, "First?", max_new_tokens=2)
            second = pipe.consume_prepared(media, "Second?", max_new_tokens=2)
            assert resolve_backend(pipe._model) is backend
            assert first.error is None and second.error is None, (first.error, second.error)
            assert second.generated_tokens == 2 and len(second.time_metadata["generated_token_ids"]) == 2
            assert second.token_module_stats["withdrawal_count"] == 1 and second.pruned_vis_tokens == 4
            assert pipe._encoder_cache.stats()["video_cache_hits"] == 1
    finally:
        _BACKENDS.remove(backend)
    assert list_backends() == previous


def test_input_and_encoder_cache(model_and_proc, tmp_path):
    model, proc = model_and_proc
    (tmp_path / "config.json").write_text('{"architectures":["MiniCPMO"]}')
    assert is_minicpmo_model(tmp_path) and is_minicpmo_model(model)
    first = prepare_minicpmo_inputs(model, proc, selected(), "First?")
    follow = prepare_minicpmo_inputs(model, proc, selected(), "Follow-up?")
    silent = prepare_minicpmo_inputs(model, proc, selected(audio=False), "First?")
    assert first[3:5] == (4, 4) and silent[3:5] == (4, 0)
    assert not (first[1] & first[2]).any() and not first[1][-1]
    assert not torch.equal(first[0]["input_ids"], follow[0]["input_ids"])
    with torch.inference_mode():
        baseline, baseline_ids = generate_minicpmo(model, proc, follow[0], max_new_tokens=4)
        cache = EncoderCacheHook(model)
        cache.enable()
        vision_spy, audio_spy = Mock(return_value=None), Mock(return_value=None)
        model.vpm.register_forward_hook(vision_spy)
        model.apm.register_forward_hook(audio_spy)
        key = selected().cache_identity
        with cache.active_cache_key(key):
            generate_minicpmo(model, proc, first[0], max_new_tokens=4)
            response, ids = generate_minicpmo(model, proc, follow[0], max_new_tokens=4)
            generate_minicpmo(model, proc, silent[0], max_new_tokens=4)
        assert vision_spy.call_count == audio_spy.call_count == 1
        assert response == baseline and torch.equal(ids, baseline_ids)
        stats = cache.stats()
        assert [stats[k] for k in ("video_cache_hits", "audio_cache_hits", "video_cache_misses",
                                   "audio_cache_misses", "resident_bytes")] == [2, 1, 1, 1, 8 * 64 * 4]
        shifted = selected((0.1, 0.5))
        shifted_inputs, *_ = prepare_minicpmo_inputs(model, proc, shifted, "Follow-up?")
        with cache.active_cache_key(shifted.cache_identity):
            generate_minicpmo(model, proc, shifted_inputs, max_new_tokens=4)
        assert vision_spy.call_count == audio_spy.call_count == 2
        cache.disable(clear_cache=True)
        assert cache.stats()["resident_bytes"] == 0


def test_vtw_embeds_multistep_and_calibration(model_and_proc):
    model, proc = model_and_proc
    inputs, visual, audio, visual_count, audio_count, length = prepare_minicpmo_inputs(model, proc, selected(), "Which?")
    adapter = VTWAdapter(2).install(model)
    records = []
    caches = []

    def observe(module, args, kwargs):
        bound = adapter._bound(module, args, kwargs).arguments
        records.append((bound["position_ids"].clone(), bound["attention_mask"].shape))

    def observe_cache(module, args, output):
        caches.append(tuple(output.past_key_values.get_seq_length(layer) for layer in range(4)))

    handle = model.llm.model.layers[2].register_forward_pre_hook(observe, with_kwargs=True)
    cache_handle = model.llm.register_forward_hook(observe_cache)
    try:
        with torch.inference_mode(), adapter.request(visual_mask=visual):
            _, generated = generate_minicpmo(model, proc, inputs, max_new_tokens=4)
            assert len(generated) == 4
            assert adapter._state.visual_mask[audio].sum() == 0 and audio_count == 4
            assert adapter.stats["kept_vis_tokens"] == 0 and adapter.stats["withdrawal_count"] == 1
            assert adapter.stats["cached_lengths"] == {2: length - visual_count + 3, 3: length - visual_count + 3}
            assert caches == [(length + step,) * 2 + (length - visual_count + step,) * 2 for step in range(4)]
            assert records[0][0].flatten().tolist() == torch.arange(length)[~visual].tolist()
            for step, (positions, mask_shape) in enumerate(records[1:], 1):
                assert positions.item() == length + step - 1
                assert mask_shape[-2:] == (1, length - visual_count + step)
    finally:
        handle.remove()
        cache_handle.remove()
        adapter.uninstall()

    def run(_sample, layer=None):
        with capture_first_next_token_logits(model) as captured:
            if layer is None:
                generate_minicpmo(model, proc, inputs, max_new_tokens=1)
            else:
                trial = VTWAdapter(layer).install(model)
                try:
                    with trial.request(visual_mask=visual[None]):
                        generate_minicpmo(model, proc, inputs, max_new_tokens=1)
                finally:
                    trial.uninstall()
        return captured["logits"]

    samples = [{"sample_id": "a", "video_id": "v", "partition": "calib"}]
    calibration = calibrate_layers(samples, [2, 4], run, run, threshold=1e-12)
    assert calibration.selected_layer == 4 and calibration.mean_kl[1] == 0


def test_real_runtime_arms_and_identity(model_and_proc, monkeypatch, tmp_path):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg and ffprobe are needed for the real CPU preparation path")
    video = tmp_path / "seven-gops.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=24",
                    "-frames:v", "84", "-c:v", "libx264", "-g", "12", "-keyint_min", "12",
                    "-sc_threshold", "0", "-pix_fmt", "yuv420p", str(video)], check=True)
    model, proc = model_and_proc

    def load(pipe):
        if pipe._model is None:
            pipe._model, pipe._proc = model, proc

    monkeypatch.setattr(SparseInferencePipeline, "load_model", load)
    samples = [dict(video_path=str(video), id=index, question=f"Prompt {index}", dataset="Video-MME",
                    audio_present=False, gt_answer="A", num_options=4) for index in range(2)]
    runtime = RealRuntime(tmp_path, audit_pixels=True)
    try:
        evaluator = Evaluator(tmp_path / "evaluation", runtime, scope="CPU fixture")
        arms = {arm.name: arm for arm in (*MAIN_ARMS, *GENERALIZATION_ARMS)}
        for name in ("fasteromni_gate_seek_nf24", "uniform_matched_k_nf24",
                     "fasteromni_off_nf24", "fasteromni_full_nf24"):
            summary = evaluator.run_arm(replace(arms[name], vtw_layers=2, max_new_tokens=4), samples)
            assert summary["ok"] == 2, evaluator.rows[-1]
        evaluator.verify_identity_pairs()
        assert evaluator.identity_pairs[0]["successful_checked"] == 2
        assert evaluator.identity_pairs[0]["passed"]
        assert all(row["num_frames_input"] == 7 for row in evaluator.rows)
        baseline = runtime.base._select_baseline(str(video), max_frames=32)
        matched = next(row for row in evaluator.rows if row["arm"] == "uniform_matched_k_nf24")
        assert matched["actual_reader_backend"] == baseline.metadata["actual_reader_backend"]
        fallback = runtime.base._select_uniform_matched_k(str(video), n_min=100)
        assert fallback.num_frames_input == 32 and fallback.gate_route == "token_only"
        assert fallback.metadata["actual_reader_backend"] == baseline.metadata["actual_reader_backend"]
        assert all(row["generated_ids"] and row["position_hash"] for row in evaluator.rows)
        assert all(row["kept_vis_tokens"] == 0 for row in evaluator.rows if row["module"] == "vtw")
    finally:
        runtime.close()


def test_runner_vtw_layer_override(monkeypatch, tmp_path):
    from eval import evaluator, runner

    video = tmp_path / "sample.mp4"
    video.touch()
    manifest = tmp_path / "rows.jsonl"
    manifest.write_text(json.dumps(dict(video_path=video.name, dataset="Video-MME", audio_present=False)) + "\n")
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["runner", "--manifest", str(manifest), "--warmup-manifest",
                        str(manifest), "--data-root", str(tmp_path), "--output-dir", str(output),
                        "--arms", "fasteromni_off_nf24", "uniform_matched_k_nf24", "--vtw-layers", "3"])
    seen = []
    monkeypatch.setattr(evaluator, "RealRuntime", Mock())

    def inspect_arm(self, arm, samples):
        seen.append((arm.name, arm.vtw_layers, arm.method_label))
        return dict(errors=0, correct=1, planned=len(samples), arm_wall_ms=0)

    monkeypatch.setattr(evaluator.Evaluator, "run_arm", inspect_arm)
    runner.main()
    assert seen == [("fasteromni_off_nf24", 3, "FasterOmni_VTW3_request_reuse_off"),
                    ("uniform_matched_k_nf24", 19, "Uniform_MatchedK_nf24_sequential_noVTW")]


def test_calibration_cli_keeps_one_prepared_payload(model_and_proc, monkeypatch, tmp_path):
    from scripts import calibrate_vtw
    from fasteromni.prefetch_buffer import PrefetchRingBuffer

    model, proc = model_and_proc
    prepared = selected()
    requests = Mock(return_value=prepared)
    monkeypatch.setattr(PrefetchRingBuffer, "get", requests)

    def load(pipe):
        pipe._model, pipe._proc = model, proc

    monkeypatch.setattr(SparseInferencePipeline, "load_model", load)
    manifest = tmp_path / "calib.jsonl"
    manifest.write_text(json.dumps(dict(sample_id="s", video_id="v", dataset="Video-MME", video_path="sample.mp4",
                                        question="Which?", partition="calib")) + "\n")
    output = tmp_path / "calibrated"
    monkeypatch.setattr(sys, "argv", ["calibrate_vtw", "--model", str(tmp_path), "--manifest", str(manifest),
                        "--data-root", str(tmp_path), "--output-dir", str(output),
                        "--threshold", "1e-12"])
    calibrate_vtw.main()
    assert requests.call_count == 1
    report = json.loads((output / "calibration_summary.json").read_text())
    assert report["selected_layer"] == 4 and report["candidate_layers"] == [1, 2, 3, 4]
    assert report["macro_video_mean_kl"] == report["mean_kl"]
    assert report["per_dataset_mean_kl"]["Video-MME"] == report["mean_kl"]
    rows = (output / "calibration_per_sample.csv").read_text().splitlines()
    assert len(rows) == 5 and "dataset" in rows[0] and all("Video-MME" in row for row in rows[1:])


def test_frozen_calibration_split(tmp_path):
    from scripts import calibrate_vtw

    manifest = calibrate_vtw.ROOT / "data/calib_25.jsonl"
    samples = calibrate_vtw.read_manifest(manifest)
    holdout = calibrate_vtw.read_manifest(calibrate_vtw.ROOT / "data/expanded_holdout.jsonl")
    assert len(samples) == len({row["sample_id"] for row in samples}) == 25
    assert Counter(row["dataset"] for row in samples) == {"Video-MME": 9, "NExT-QA": 9, "MVBench": 7}
    assert len({row["canonical_video_path"] for row in holdout}) == 766
    assert all(row["partition"] == "calib" and row["duration_sec"] > 0 for row in samples)
    assert all(not Path(row[key]).is_absolute() for row in samples for key in ("video_path", "canonical_video_path"))
    assert "/root/" not in manifest.read_text()
    calibrate_vtw.verify_video_disjointness(samples, holdout, tmp_path)


def test_calibration_rejects_video_overlap_by_path_or_id(tmp_path):
    from scripts.calibrate_vtw import verify_video_disjointness

    samples = [{"video_path": "dataset/clip.mp4", "video_id": "video-1"}]
    with pytest.raises(ValueError, match="clip.mp4"):
        verify_video_disjointness(samples, [{"canonical_video_path": "dataset/subdir/../clip.mp4"}], tmp_path)
    with pytest.raises(ValueError, match="video-1"):
        verify_video_disjointness(samples, [{"video_path": "another.mp4", "video_id": "video-1"}], tmp_path)


def test_calibration_macro_selection_respects_dataset_weights_and_inclusive_threshold():
    from scripts.calibrate_vtw import default_candidate_layers, summarize_calibration

    assert default_candidate_layers(36) == [9, 14, *range(18, 37)]
    assert default_candidate_layers(4) == [1, 2, 3, 4]
    rows = [dict(video_id=str(index), dataset="A" if index < 3 else "B",
                 completed_full_layers=layer, kl=value)
            for layer, values in ((1, [.001, .001, .001, .007]), (2, [.002, .002, .002, .004]))
            for index, value in enumerate(values)]
    result = CalibrationResult((1, 2), (.0025, .0025), 1, .003, ("0", "1", "2", "3"), tuple(rows))
    summary = summarize_calibration(result, rows)
    assert summary["dataset_macro_mean_kl"] == [.004, .003]
    assert summary["per_dataset_mean_kl"] == {"A": [.001, .002], "B": [.007, .004]}
    assert summary["selected_layer"] == 2 and summary["selected_layer_sample_mean"] == 1
    boundary_result = replace(result, mean_kl=(.004, .003), selected_layer=None)
    fallback = summarize_calibration(boundary_result, [dict(row, dataset=None) for row in rows])
    assert fallback["selected_layer"] == 2 and fallback["selected_layer_sample_mean"] is None
    assert fallback["dataset_macro_mean_kl"] is None and fallback["per_dataset_mean_kl"] == {}
