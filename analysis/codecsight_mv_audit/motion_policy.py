"""CPU-only, conservative CodecSight-style mask estimates for Qwen geometry.

Source-pixel displacement is independent of resizing. Rectangles use FFmpeg's
destination block centres. Uncovered area is *unknown*, since AVMotionVector
does not explicitly identify intra-coded blocks. Unknown area is retained.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def smart_resize(height: int, width: int, frame_count: int = 32,
                 min_pixels: int = 128 * 28 * 28,
                 max_pixels: int = 768 * 28 * 28,
                 total_pixels: int = 24883200) -> tuple[int, int]:
    """Frozen Qwen utility/pipeline policy; factor=14patch*2merge.

    Reference: local_dependency_sources/vision_process.py smart_resize and
    staging/fasteromni/pipeline.py _resize_video_tensor. CLI records constants.
    """
    if min(height, width, frame_count) <= 0 or max(height, width) / min(height, width) > 200:
        raise ValueError("Invalid dimensions, frame count, or aspect ratio")
    factor = 28
    maximum = max(min(max_pixels, total_pixels / frame_count * 2), int(min_pixels * 1.05))
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > maximum:
        beta = math.sqrt(height * width / maximum)
        h, w = math.floor(height / beta / factor) * factor, math.floor(width / beta / factor) * factor
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return max(factor, h), max(factor, w)


def uniform_indices(total_frames: int, cap: int = 32) -> list[int]:
    """Even native frame budget; NumPy round-to-even linspace matches pipeline."""
    if total_frames <= 0 or cap <= 0:
        return []
    count = min(total_frames, cap)
    if count > 1:
        count -= count % 2
    return np.linspace(0, total_frames - 1, count).round().astype(int).tolist()


def rectangle_union_area(rectangles: list[tuple[float, float, float, float]]) -> float:
    """Exact clipped axis-aligned union; duplicated B-reference blocks count once."""
    if not rectangles:
        return 0.0
    xs = sorted({r[0] for r in rectangles} | {r[2] for r in rectangles})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        intervals = sorted((y0, y1) for x0, y0, x1, y1 in rectangles if x0 < right and x1 > left)
        if not intervals:
            continue
        low, high = intervals[0]
        length = 0.0
        for start, end in intervals[1:]:
            if start > high:
                length += high - low
                low, high = start, end
            else:
                high = max(high, end)
        area += (right - left) * (length + high - low)
    return area


def build_patch_mask(vectors: Any, width: int, height: int,
                     resized_width: int, resized_height: int,
                     threshold: float = 0.5, patch_size: int = 14) -> dict[str, Any]:
    """Keep motion>=threshold or any unknown area, using exact rectangle union.

    Vector schema: source,w,h,dst_x,dst_y,motion_x,motion_y,motion_scale.
    Source=0, nonpositive scales, malformed coordinates are invalid metadata.
    A valid exported zero-vector remains separate from absent metadata.
    """
    if min(width, height, resized_width, resized_height, patch_size) <= 0 or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Positive geometry and nonnegative threshold required")
    if resized_width % patch_size or resized_height % patch_size:
        raise ValueError("Resized dimensions must divide into whole patches")
    gh, gw = resized_height // patch_size, resized_width // patch_size
    lists: list[list[tuple[float, float, float, float]]] = [[] for _ in range(gh * gw)]
    maximum = np.zeros((gh, gw), dtype=np.float64)
    valid = invalid = zero = active = clipped = 0
    supplied = len(vectors) if vectors is not None else 0
    for vector in [] if vectors is None else vectors:
        try:
            bw, bh = float(vector["w"]), float(vector["h"])
            cx, cy = float(vector["dst_x"]), float(vector["dst_y"])
            mx, my, scale = float(vector["motion_x"]), float(vector["motion_y"]), float(vector["motion_scale"])
            source = int(vector["source"])
            if source == 0 or min(bw, bh, scale) <= 0 or not all(map(math.isfinite, [bw, bh, cx, cy, mx, my, scale])):
                raise ValueError("Invalid vector fields")
            x0, y0 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2)
            x1, y1 = min(float(width), cx + bw / 2), min(float(height), cy + bh / 2)
            if x1 <= x0 or y1 <= y0:
                raise ValueError("Vector block lies outside the frame")
            magnitude = math.hypot(mx / scale, my / scale)
            if not math.isfinite(magnitude):
                raise ValueError("Invalid displacement")
        except (KeyError, ValueError, TypeError, OverflowError, IndexError):
            invalid += 1
            continue
        valid += 1
        zero += magnitude == 0
        active += magnitude >= threshold
        clipped += x0 != cx - bw / 2 or y0 != cy - bh / 2 or x1 != cx + bw / 2 or y1 != cy + bh / 2
        # All coordinates stay in source pixels, including patch inverse footprints.
        gx0 = max(0, int(math.floor(x0 * resized_width / width / patch_size)))
        gx1 = min(gw, int(math.ceil(x1 * resized_width / width / patch_size)))
        gy0 = max(0, int(math.floor(y0 * resized_height / height / patch_size)))
        gy1 = min(gh, int(math.ceil(y1 * resized_height / height / patch_size)))
        for row in range(gy0, gy1):
            py0, py1 = row * patch_size * height / resized_height, (row + 1) * patch_size * height / resized_height
            for col in range(gx0, gx1):
                px0, px1 = col * patch_size * width / resized_width, (col + 1) * patch_size * width / resized_width
                overlap = (max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1))
                if overlap[2] > overlap[0] and overlap[3] > overlap[1]:
                    lists[row * gw + col].append(overlap)
                    maximum[row, col] = max(maximum[row, col], magnitude)
    patch_area = patch_size * width / resized_width * patch_size * height / resized_height
    area = np.array([rectangle_union_area(rects) for rects in lists]).reshape(gh, gw)
    fully_known = area >= patch_area * (1 - 1e-8)
    mask = (maximum >= threshold) | ~fully_known
    return {
        "mask": mask, "coverage_fraction": float(area.sum() / (width * height)),
        "unknown_patch_fraction": float((~fully_known).mean()),
        "intra_or_unknown_area_fraction": float(max(0.0, 1.0 - area.sum() / (width * height))),
        "valid_vectors": int(valid), "invalid_vectors": int(invalid),
        "zero_vectors": int(zero), "active_vectors": int(active),
        "clipped_vectors": int(clipped), "supplied_vectors": int(supplied),
        "has_usable_vectors": valid > 0,
        "threshold_only_retention": float((maximum >= threshold).mean()),
        "conservative_raw_retention": float(mask.mean()),
    }


def merge_closure(mask: np.ndarray, merge: int = 2) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    if h % merge or w % merge:
        raise ValueError("Whole merge groups required")
    groups = mask.reshape(h // merge, merge, w // merge, merge).any(axis=(1, 3))
    return groups.repeat(merge, 0).repeat(merge, 1)


class GOPPolicy:
    """Display-order approximation: I/key resets; preceding P masks accumulate."""
    def __init__(self) -> None:
        self.accumulator = None
        self.resolution_key = None

    def update(self, mask: np.ndarray, pict_type: str,
               key_frame: bool = False, resolution_key: Any = None) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        changed = (self.accumulator is None or self.accumulator.shape != mask.shape
                   or resolution_key != self.resolution_key)
        if changed or key_frame or pict_type == "I":
            self.accumulator = np.zeros_like(mask)
            self.resolution_key = resolution_key
        if pict_type == "I" or key_frame or pict_type != "P":
            return np.ones_like(mask)
        self.accumulator |= mask
        return self.accumulator.copy()


def selected_retention(records: list[dict[str, Any]], cap: int = 32) -> dict[str, Any]:
    indices = uniform_indices(len(records), cap)
    if not indices:
        return {"selected_indices": [], "selected_count": 0, "temporal_pairs": 0,
                "unconstrained_retention": None, "anchor_safe_retention": None,
                "anchor_eligible_frames": 0, "dense_visual_tokens": 0,
                "kept_visual_tokens": 0, "anchor_safe_kept_visual_tokens": 0}
    selected = [records[i] for i in indices]
    anchors = {r["gop_id"] for r in selected if r["is_anchor"]}
    eligible = sum(r["gop_id"] in anchors for r in selected)
    masks, safe = [], []
    for r in selected:
        mask = np.asarray(r["mask"], dtype=bool)
        masks.append(mask)
        safe.append(mask if r["gop_id"] in anchors else np.ones_like(mask))
    if len(masks) % 2:
        masks.append(masks[-1])
        safe.append(safe[-1])
    dense = kept = safe_kept = 0
    for i in range(0, len(masks), 2):
        if masks[i].shape != masks[i + 1].shape:
            raise ValueError("Selected masks have varying resolution")
        closed = merge_closure(masks[i] | masks[i + 1])
        safe_closed = merge_closure(safe[i] | safe[i + 1])
        dense += closed.size // 4
        kept += int(closed.sum()) // 4
        safe_kept += int(safe_closed.sum()) // 4
    return {"selected_indices": indices, "selected_count": len(indices),
            "temporal_pairs": len(masks) // 2, "unconstrained_retention": kept / dense,
            "anchor_safe_retention": safe_kept / dense, "anchor_eligible_frames": eligible,
            "dense_visual_tokens": dense, "kept_visual_tokens": kept,
            "anchor_safe_kept_visual_tokens": safe_kept}
