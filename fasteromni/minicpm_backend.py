"""Input preparation and text-only generation for MiniCPM-o 4.5."""

import json
from os import PathLike
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def is_minicpmo_model(model_or_dir):
    if isinstance(model_or_dir, (str, PathLike)):
        config_path = Path(model_or_dir) / "config.json"
        if not config_path.is_file():
            return str(model_or_dir) == "openbmb/MiniCPM-o-4_5"
        config = json.loads(config_path.read_text())
        return config.get("model_type") == "minicpmo" or "MiniCPMO" in (config.get("architectures") or ())
    config = getattr(model_or_dir, "config", None)
    return (
        getattr(config, "model_type", None) == "minicpmo"
        or "MiniCPMO" in (getattr(config, "architectures", None) or ())
        or type(model_or_dir).__name__ == "MiniCPMO"
    )


def load_minicpmo_model(model_dir, dtype):
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True, attn_implementation="sdpa",
        torch_dtype=dtype, init_vision=True, init_audio=True, init_tts=False,
    ).eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    return model, processor


def partition_audio_for_frames(waveform, frame_times_sec, sr=16000, min_samples=1600, max_samples=400000,
                               *, audio_start_sec: float = 0.0):
    """Return one ordered list of audio chunks per selected frame."""
    times = np.asarray(frame_times_sec, dtype=np.float64)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("Frame timestamps must be finite and ascending")
    if not 0 < min_samples <= max_samples or sr <= 0:
        raise ValueError("Invalid audio sample rate or chunk bounds")
    if waveform is None:
        return [[] for _ in times]
    samples = np.asarray(waveform, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError("MiniCPM-o requires a mono audio waveform")
    if not len(times):
        if len(samples):
            raise ValueError("MiniCPM-o requires at least one frame for interleaved audio")
        return []
    boundaries = [0]
    for previous, current in zip(times[:-1], times[1:]):
        boundary = round((((previous + current) / 2.0) - float(audio_start_sec)) * sr)
        boundaries.append(min(len(samples), max(boundaries[-1], boundary)))
    boundaries.append(len(samples))
    groups = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        chunks = []
        offset = start
        while offset < end:
            stop = min(offset + max_samples, end)
            if 0 < end - stop < min_samples and end - offset >= 2 * min_samples:
                stop = end - min_samples
            chunk = samples[offset:stop]
            if len(chunk) < min_samples:
                chunk = np.pad(chunk, (0, min_samples - len(chunk)))
            chunks.append(chunk)
            offset = stop
        groups.append(chunks or [np.zeros(min_samples, dtype=np.float32)])
    return groups


def selected_rgb_images(selected):
    images = []
    for video in selected.videos:
        frames = (video,) if isinstance(video, Image.Image) or (torch.is_tensor(video) and video.ndim == 3) else video
        for frame in frames:
            if isinstance(frame, Image.Image):
                images.append(frame.convert("RGB"))
            else:
                pixels = frame.detach().permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
                images.append(Image.fromarray(pixels).convert("RGB"))
    return images


def _bound_mask(bounds, input_ids):
    mask = torch.zeros(input_ids.shape[1], dtype=torch.bool)
    if torch.is_tensor(bounds):
        bounds = bounds.tolist()
    for start, end in bounds:
        start, end = int(start), int(end)
        if not 0 <= start <= end <= mask.numel():
            raise ValueError("MiniCPM-o processor returned bounds outside the prompt")
        mask[start:end] = True
    return mask.to(input_ids.device)


def prepare_minicpmo_inputs(model, proc, selected, question):
    images = selected_rgb_images(selected)
    audios, content = [], []
    if selected.has_audio:
        if (not selected.audio or len(selected.audio[0]) == 0 or selected.frame_times_sec is None
                or len(images) != len(selected.frame_times_sec)):
            raise ValueError("MiniCPM-o requires selected frame timestamps and an actual waveform")
        audio_start_sec = getattr(getattr(selected, "timeline", None), "audio_start_sec", None)
        if audio_start_sec is None:
            audio_start_ms = getattr(selected, "audio_start_ms", None)
            audio_start_sec = float(audio_start_ms) / 1000.0 if audio_start_ms is not None else 0.0
        groups = partition_audio_for_frames(selected.audio[0], selected.frame_times_sec,
                                            audio_start_sec=float(audio_start_sec))
        for chunks in groups:
            content.append("<image>./</image>")
            content.extend(["<audio>./</audio>"] * len(chunks))
            audios.extend(chunks)
        content = "".join(content) + "\n" + question
    else:
        content = "\n".join(["<image>./</image>"] * len(images) + [question])
    prompt = proc.tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
        use_tts_template=selected.has_audio, enable_thinking=False,
    )
    inputs = proc(
        [prompt], [images], [audios], None, max_slice_nums=1, use_image_id=False,
        stream_input=False, return_tensors="pt", max_length=32768,
    ).to(model.device)
    input_ids = inputs["input_ids"]
    visual = _bound_mask(inputs["image_bound"][0], input_ids)
    audio = _bound_mask(inputs.get("audio_bounds", [[]])[0], input_ids)
    if bool((visual & audio).any()) or bool(visual[-1]):
        raise ValueError("Invalid MiniCPM-o visual layout: audio overlap or visual final token")
    return inputs, visual, audio, int(visual.sum()), int(audio.sum()), input_ids.shape[1]


def generate_minicpmo(model, proc, inputs, *, max_new_tokens):
    embeddings, _ = model.get_vllm_embedding(inputs)
    embeddings = model.get_omni_embedding(
        inputs, input_embeddings=embeddings, chunk_length=model.config.audio_chunk_length,
    )
    tokenizer = proc.tokenizer
    terminators = [tokenizer.convert_tokens_to_ids(token) for token in model.terminators]
    outputs = model.llm.generate(
        inputs_embeds=embeddings, attention_mask=inputs["attention_mask"], pad_token_id=0,
        eos_token_id=terminators, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        output_hidden_states=False, return_dict_in_generate=True,
    )
    if not bool(outputs.sequences[0].ne(0).any()):
        text = ""
    elif hasattr(model, "_decode_text"):
        text = model._decode_text(outputs.sequences, tokenizer)[0]
    else:
        token_ids = [token for token in outputs.sequences[0].tolist() if token != 0]
        if token_ids[0] == getattr(tokenizer, "bos_id", getattr(tokenizer, "bos_token_id", None)):
            token_ids = token_ids[1:]
        if token_ids and token_ids[-1] in terminators:
            token_ids = token_ids[:-1]
        text = tokenizer.decode(token_ids)
    return text.split("<|tts_eos|>", 1)[0], outputs.sequences[0]
