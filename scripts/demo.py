#!/usr/bin/env python3
"""Single-video multi-question inference and CPU-only gate inspection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--question", action="append", default=[])
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-7B")
    parser.add_argument("--vtw-layers", type=int, default=None, help="Override the model backend's VTW layer count")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gop-count", type=int, default=30, help="Synthetic number of valid GOPs")
    parser.add_argument("--n-min", type=int, default=4)
    parser.add_argument("--n-floor", type=int, default=24)
    args = parser.parse_args()
    if args.n_min < 1 or args.n_floor < 0 or args.gop_count < 0:
        parser.error("Provide positive n_min and nonnegative n_floor and gop_count")
    if args.vtw_layers is not None and args.vtw_layers < 1:
        parser.error("--vtw-layers must be positive")
    from fasteromni import FasterOmniPipeline, resolve_backend
    from fasteromni.pipeline import compute_retained_frames, parse_gops

    vtw_layers = args.vtw_layers if args.vtw_layers is not None else resolve_backend(args.model).default_vtw_layers
    if args.dry_run:
        counts = ([gop.num_frames for gop in parse_gops(str(args.video)).gops]
                  if args.video else [12] * args.gop_count)
        base, valid, _ = compute_retained_frames(counts, n_floor=0)
        retained, _, _ = compute_retained_frames(counts, n_floor=args.n_floor)
        gated = base >= args.n_min
        print(json.dumps({"gops": len(counts), "valid_gops": valid, "n_min": args.n_min,
                          "n_floor": args.n_floor, "base_retained": base,
                          "route": "frame_token" if gated else "token_only",
                          "expected_retained": retained if gated else base,
                          "frame_budget": retained if gated else 32, "vtw_layers": vtw_layers}, indent=2))
        return
    if not args.video or not args.question:
        parser.error("GPU inference requires --video and at least one --question")
    video = str(args.video.resolve())
    with FasterOmniPipeline(model_dir=args.model, dtype="bf16", prefetch_capacity=2,
                            token_module="vtw", enable_pruning=True,
                            vtw_layers=vtw_layers, encoder_cache_enabled=True) as pipeline:
        pipeline.load_model()
        prepared = pipeline._prefetch_buffer.get(video, pipeline._prepare_gated,
            dict(video_path=video, n_min=args.n_min, n_floor=args.n_floor, max_frames=32,
                 keep_ratio=0.5, strategy="iframe_uniform", seed=42))
        try:
            for question in args.question:
                response = pipeline.consume_prepared(prepared, question, token_module="vtw",
                    vtw_layers=vtw_layers, max_new_tokens=256)
                if response.error:
                    raise RuntimeError(response.error)
                print(json.dumps({"question": question, "answer": response.output_text,
                    "generate_ms": response.generate_ms, "frames": response.num_frames_input}, ensure_ascii=False))
        finally:
            pipeline.release_media(prepared)


if __name__ == "__main__":
    main()
