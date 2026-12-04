"""JSON-lines / .npy BLIP ITM worker; weights load only in explicit official mode."""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time


def caption_processor(text, max_words=50):
    # Exact SeViLA BlipCaptionProcessor.pre_caption normalization, default prompt.
    text = re.sub(r'([.!"()*#:;~])', " ", text.lower())
    text = re.sub(r"\s{2,}", " ", text).rstrip("\n").strip(" ")
    return " ".join(text.split(" ")[:max_words])


def official_model(config):
    import torch
    from omegaconf import OmegaConf
    from transformers import BertTokenizer
    from torchvision import transforms
    from torchvision.transforms.functional import InterpolationMode
    from blip_loader import import_blip_class, ROOT
    checkpoint, tokenizer_dir = Path(config["checkpoint"]), Path(config["tokenizer_dir"])
    if not checkpoint.is_file() or not tokenizer_dir.is_dir():
        raise RuntimeError("Pre-staged local BLIP checkpoint and tokenizer are required")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != config["checkpoint_sha256"]:
        raise RuntimeError("BLIP checkpoint SHA mismatch")
    pins = config.get("tokenizer_sha256", {})
    if not pins or "vocab.txt" not in pins:
        raise RuntimeError("BLIP tokenizer requires an audited local vocab SHA")
    for relative, expected in pins.items():
        source = tokenizer_dir / relative
        if source.resolve().parent != tokenizer_dir.resolve() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise RuntimeError("BLIP tokenizer SHA mismatch")
    cls = import_blip_class()
    tokenizer = BertTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    tokenizer.add_special_tokens({"bos_token": "[DEC]"})
    tokenizer.add_special_tokens({"additional_special_tokens": ["[ENC]"]})
    tokenizer.enc_token_id = tokenizer.additional_special_tokens_ids[0]
    # Explicit local tokenizer override avoids hidden tokenizer networking. The
    # same official vocab and added special tokens are required by parity audit.
    class LocalTokenizerBlip(cls):
        @classmethod
        def init_tokenizer(cls):
            return tokenizer
    cfg = OmegaConf.load(ROOT / "vendor/SeViLA/lavis/configs/models/blip_itm_large.yaml").model
    cfg.finetuned = str(checkpoint)
    cfg.load_finetuned = True
    model = LocalTokenizerBlip.from_config(cfg).eval().to(config["device"])
    processor = transforms.Compose([
        transforms.Resize((384, 384), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)),
    ])
    return model, processor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    mode = config.get("mode", "official")
    model, processor = (None, None)
    started = time.perf_counter()
    if mode == "official":
        with redirect_stdout(sys.stderr):
            model, processor = official_model(config)
    elif mode not in {"mock", "mock_timeout", "mock_partial"}:
        raise ValueError("Unknown worker mode")
    print(json.dumps(dict(event="ready", mode=mode, pid=os.getpid(), startup_ms=(time.perf_counter()-started)*1000,
                          model_weights_loaded=mode == "official", score_head="itm-e",
                          device=config.get("device","cpu"), checkpoint_sha256=config.get("checkpoint_sha256"))), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("op") == "close":
            return
        try:
            import numpy as np
            request_started = time.perf_counter()
            load_started = time.perf_counter()
            pixels = np.load(request["pixels_path"], allow_pickle=False)
            payload_load_ms = (time.perf_counter() - load_started) * 1000
            stem = request["question_stem"]
            if not isinstance(stem, str) or "Answer with the option letter only" in stem or any(re.match(r"^[A-E]\.\s+", s) for s in stem.splitlines()):
                raise ValueError("Worker accepts question stem only")
            if pixels.dtype != np.uint8 or pixels.ndim != 4 or pixels.shape[-1] != 3:
                raise ValueError("Worker expects CPU uint8 THWC pixels")
            preprocess_ms = transfer_ms = forward_ms = postprocess_ms = 0.0
            if mode == "mock_partial":
                sys.stdout.write('{"partial":')
                sys.stdout.flush()
                time.sleep(10)
            if mode == "mock_timeout":
                time.sleep(10)
            if mode.startswith("mock"):
                tick = time.perf_counter()
                scores = [float(image.mean()/255) for image in pixels]
                forward_ms = (time.perf_counter() - tick) * 1000
            else:
                import torch
                from PIL import Image
                scores = []
                batch_size = int(config.get("batch_size", 32))
                tick = time.perf_counter()
                text = caption_processor(stem)
                preprocess_ms += (time.perf_counter() - tick) * 1000
                for first in range(0, len(pixels), batch_size):
                    tick = time.perf_counter()
                    batch = torch.stack([processor(Image.fromarray(image)) for image in pixels[first:first+batch_size]])
                    preprocess_ms += (time.perf_counter() - tick) * 1000
                    if config["device"].startswith("cuda"):
                        transfer_start, transfer_end = torch.cuda.Event(True), torch.cuda.Event(True)
                        transfer_start.record();batch = batch.to(config["device"]);transfer_end.record();transfer_end.synchronize()
                        transfer_ms += transfer_start.elapsed_time(transfer_end)
                        model_start, model_end = torch.cuda.Event(True), torch.cuda.Event(True)
                        model_start.record()
                    else:
                        tick = time.perf_counter();batch = batch.to(config["device"]);transfer_ms += (time.perf_counter()-tick)*1000
                        tick = time.perf_counter()
                    with torch.no_grad(), redirect_stdout(sys.stderr):
                        output, _ = model({"image": batch, "text_input": text}, match_head="itm-e")
                    if config["device"].startswith("cuda"):
                        model_end.record();model_end.synchronize();forward_ms += model_start.elapsed_time(model_end)
                    else:
                        forward_ms += (time.perf_counter()-tick)*1000
                    tick = time.perf_counter()
                    scores.extend(torch.nn.functional.softmax(output, dim=1)[:, 1].detach().cpu().tolist())
                    if config["device"].startswith("cuda"):torch.cuda.synchronize()
                    postprocess_ms += (time.perf_counter()-tick)*1000
            print(json.dumps(dict(id=request["id"], scores=scores, scorer_forward_ms=forward_ms,
                                  worker_payload_load_ms=payload_load_ms, model_input_preprocess_ms=preprocess_ms,
                                  model_input_transfer_ms=transfer_ms, score_postprocess_ms=postprocess_ms,
                                  worker_request_ms=(time.perf_counter()-request_started)*1000,
                                  scorer_timing_scope="model_call_only",
                                  scorer_timer_backend="cuda_event" if config.get("device","cpu").startswith("cuda") else "cpu_perf_counter",
                                  mode=mode, device=config.get("device","cpu"), checkpoint_sha256=config.get("checkpoint_sha256"),
                                  finite_scores=bool(np.isfinite(scores).all()))), flush=True)
        except Exception as error:
            print(json.dumps(dict(id=request.get("id"), error=repr(error))), flush=True)


if __name__ == "__main__":
    main()
