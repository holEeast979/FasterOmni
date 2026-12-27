#!/usr/bin/env python3
"""Render the FasterOmni paper figures from verified results."""
from __future__ import annotations

import argparse
import json
import warnings
from bisect import bisect_left
from math import comb
from pathlib import Path
from statistics import mean, median
from generate_figures_v2 import (
    BLUE, GRID, INK, PAPER_WIDTH, SLATE, TEAL, annotate_value, clean_axis,
    configure_style, plot_gating_effect,
    validate_layout as validate_bar_labels,
)
from figure_layout import validate_layout
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.transforms import ScaledTranslation


PAPERS = Path(__file__).resolve().parent
RESULTS = PAPERS.parent / "results"
PAPER_FIGURES = PAPERS.parent / "outputs/figures"
TEAL_TEXT = "#00775A"
CORE_LABEL = "FasterOmni-Core"
FULL_LABEL = "FasterOmni-Full"
DATASETS = {"Video-MME": (518, 259), "NExT-QA": (566, 283), "MVBench": (238, 224)}
BINS = ("0–2", "3–10", "11–24", "25–40", "41+")
SPEEDUP = "speedup_vs_qwen_1112"
DEFAULT_FLOOR = 24
FLOORS = (DEFAULT_FLOOR, 20, 18, 16, 0)
OFF_ARM = "fasteromni_off_nf24"
BASELINES = {
    "qwen_uniform32": "Qwen baseline",
    "fastv_k2_r50": "FastV",
    "focus32": "FOCUS",
}
MAIN_METHODS = {
    **BASELINES,
    OFF_ARM: CORE_LABEL,
    "fasteromni_full_nf24": FULL_LABEL,
}


def load_iframe_supply(results):
    supply = {}
    all_paths = set()
    for dataset, (question_count, video_count) in DATASETS.items():
        source = results / f"formal/{dataset}/fasteromni_full_nf24/per_sample.jsonl"
        by_path = {}
        count = 0
        with source.open(encoding="utf-8") as stream:
            for count, line in enumerate(stream, start=1):
                row = json.loads(line)
                video, iframes = row["video_path"], row["gate_iframes"]
                if (row["gate_enabled"], row["gate_n_min"], row["gate_n_floor"]) != (
                    True, 4, DEFAULT_FLOOR
                ):
                    raise ValueError(f"Unexpected gate configuration in {source}:{count}")
                if type(iframes) is not int or iframes < 0:
                    raise ValueError(f"Invalid I-frame count in {source}:{count}")
                if by_path.setdefault(video, iframes) != iframes:
                    raise ValueError(f"Inconsistent I-frame count in {source}:{count}")
        if len(by_path) != video_count or count != question_count:
            raise ValueError(f"Unexpected question or video count in {source}")
        if all_paths.intersection(by_path):
            raise ValueError(f"Video paths shared across datasets in {source}")
        all_paths.update(by_path)
        supply[dataset] = tuple(by_path.values())
    return supply


def load_main_metrics(results):
    data = json.loads((results / "MAIN_TABLE_1322.json").read_text(encoding="utf-8"))
    if data["n_floor_selected"] != DEFAULT_FLOOR:
        raise ValueError("Unexpected selected floor in the main table")
    rows = {row["arm"]: row["pooled"] for row in data["rows"] if row["cohort"] == "full_1322"}
    metrics = [rows[arm] for arm in MAIN_METHODS]
    if any(row["questions"] != 1322 for row in metrics):
        raise ValueError("The main comparison must use 1,322 questions for every method")
    return metrics


def load_overall_tradeoff(results):
    data = json.loads((results / "MAIN_TABLE_1322.json").read_text(encoding="utf-8"))
    if data["n_floor_selected"] != DEFAULT_FLOOR:
        raise ValueError("Unexpected selected floor in the main table")
    rows = {row["arm"]: row["pooled"] for row in data["rows"] if row["cohort"] == "full_1322"}
    arms = (*BASELINES, OFF_ARM, "fasteromni_full_nf24", "fasteromni_full")
    tradeoff = {arm: rows[arm] for arm in arms}
    if any(row["questions"] != 1322 for row in tradeoff.values()):
        raise ValueError("The overall trade-off must use 1,322 questions for every method")
    return tradeoff


def load_sweep_metrics(results):
    data = json.loads((results / "PARETO_VIDEOMME.json").read_text(encoding="utf-8"))
    baselines = {row["arm"]: row for row in data["rows"] if row["n_floor"] is None}
    sweep = {row["n_floor"]: row for row in data["rows"] if row["arm"].startswith("fasteromni_full")}
    main = json.loads((results / "MAIN_TABLE_1322.json").read_text(encoding="utf-8"))
    off = next(row for row in main["rows"] if row["arm"] == OFF_ARM)
    baselines[OFF_ARM] = off["per_dataset"]["Video-MME"]
    if any(row["questions"] != DATASETS["Video-MME"][0] for row in [*baselines.values(), *sweep.values()]):
        raise ValueError("The Video-MME sweep must use 518 questions for every method")
    return baselines, [sweep[floor] for floor in FLOORS]


def load_overall_mcnemar(results, qwen_results, overall):
    def read_correctness(root, dataset, arm, questions):
        source = root / f"formal/{dataset}/{arm}/per_sample.jsonl"
        with source.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        correctness = {str(row["id"]): row["correct"] for row in rows}
        if len(rows) != questions or len(correctness) != questions:
            raise ValueError(f"Unexpected paired cohort in {source}")
        return correctness

    qwen_arm, default_arm = "qwen_uniform32", "fasteromni_full_nf24"
    lost = gained = qwen_correct = default_correct = 0
    for dataset, (questions, _) in DATASETS.items():
        qwen = read_correctness(qwen_results, dataset, qwen_arm, questions)
        default = read_correctness(results, dataset, default_arm, questions)
        if qwen.keys() != default.keys():
            raise ValueError(f"Qwen and FasterOmni question IDs differ in {dataset}")
        lost += sum(qwen[key] and not default[key] for key in qwen)
        gained += sum(default[key] and not qwen[key] for key in qwen)
        qwen_correct += sum(qwen.values())
        default_correct += sum(default.values())
    if (qwen_correct, default_correct) != (overall[qwen_arm]["correct"], overall[default_arm]["correct"]):
        raise ValueError("Paired correctness totals differ from the verified main table")
    discordant = lost + gained
    return min(1, 2 * sum(comb(discordant, i) for i in range(min(lost, gained) + 1)) / 2**discordant)


def plot_two_stage_compression(results, qwen_results):
    question_id = "149-1"
    video_name = "5fPtlxR3s3c.mp4"
    samples = []
    for root, arm in ((qwen_results, "qwen_uniform32"), (results, "fasteromni_full_nf24")):
        source = root / "formal" / "Video-MME" / arm / "per_sample.jsonl"
        with source.open(encoding="utf-8") as stream:
            matches = [row for row in map(json.loads, stream) if str(row["id"]) == question_id]
        if len(matches) != 1 or Path(matches[0]["video_path"]).name != video_name:
            raise ValueError(f"Unexpected compression example in {source}")
        samples.append(matches[0])
    gated = samples[1]
    qwen_frames, gated_frames = (row["num_frames_input"] for row in samples)
    qwen_tokens, gated_tokens = (row["visual_tokens"] for row in samples)
    if (gated["gate_route"], gated["gate_n_floor"], gated["effective_vtw_completed_layers"],
            gated["kept_vis_tokens"]) != ("frame_token", DEFAULT_FLOOR, 19, 0):
        raise ValueError("Unexpected default gate or VTW configuration in the compression example")
    if gated_frames * qwen_tokens != qwen_frames * gated_tokens:
        raise ValueError("The compression example has different reductions for frames and visual tokens")

    fig, ax = plt.subplots(figsize=(PAPER_WIDTH, 3.0))
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.055, top=0.97)
    ax.set_xlim(0, PAPER_WIDTH)
    ax.set_ylim(0, 3.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")
    ax.text(0.10, 2.83, "Two-stage compression", fontsize=9, fontweight="medium", va="center")
    ax.text(3.45, 2.83, f"Measured: Video-MME question {question_id}", fontsize=8,
            color=SLATE, va="center")
    stages = (
        ("Ordinary uniform sampling", f"{qwen_frames} frames", f"{qwen_tokens:,} visual tokens",
         SLATE, "#F1F3F5"),
        (rf"Stage 1: I-frame gate ($N_{{\mathrm{{floor}}}}={DEFAULT_FLOOR}$)", f"{gated_frames} frames",
         f"{gated_tokens:,} visual tokens", BLUE, "#EDF5FA"),
        ("Stage 2: VTW19 pruning", f"{gated_frames} frames (input unchanged)",
         "0 visual tokens in blocks 20–28", TEAL, "#EDF8F4"),
    )
    row_y = (2.25, 1.40, 0.55)
    for y, (label, frames, tokens, color, fill) in zip(row_y, stages):
        ax.add_patch(FancyBboxPatch((0.12, y - 0.25), 2.78, 0.50,
                                  boxstyle="round,pad=0.025,rounding_size=0.04",
                                  linewidth=0.75, edgecolor=color, facecolor=fill))
        ax.text(1.51, y, label, ha="center", va="center", fontsize=8.5,
                fontweight="medium", color=INK)
        ax.text(3.45, y + 0.10, frames, va="center", fontsize=8.5)
        ax.text(3.45, y - 0.10, tokens, va="center", fontsize=8.5,
                color=INK if color == SLATE else color)
    frame_reduction = 1 - gated_frames / qwen_frames
    steps = (
        (f"−{frame_reduction:.0%} frames and visual tokens", BLUE),
        ("visual tokens withdrawn after 19 of 28 blocks", TEAL),
    )
    for (upper, lower), (label, color) in zip(zip(row_y, row_y[1:]), steps):
        ax.add_patch(FancyArrowPatch((1.51, upper - 0.29), (1.51, lower + 0.29),
                                     arrowstyle="-|>", mutation_scale=9, linewidth=0.9, color=color))
        ax.text(1.88, (upper + lower) / 2, label, va="center", fontsize=8.5,
                color=color, fontweight="medium")
    ax.plot([0.12, 6.73], [0.12, 0.12], color=GRID, linewidth=0.6)
    ax.text(0.12, -0.01, "Visual encoding and the first 19 Thinker blocks still process all "
            f"{gated_tokens:,} gated visual tokens.", fontsize=8, va="center")
    return fig


def plot_iframe_distribution(supply):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(PAPER_WIDTH, 2.85))
    fig.subplots_adjust(left=0.081, right=0.986, bottom=0.34, top=0.95, wspace=0.22)
    for index, (ax, (dataset, values), color) in enumerate(zip(axes, supply.items(), (BLUE, TEAL, SLATE))):
        counts = [0] * len(BINS)
        for value in values:
            counts[bisect_left((2, 10, 24, 40), value)] += 1
        clean_axis(ax)
        ax.bar(range(len(BINS)), counts, width=0.65, color=color, edgecolor="white", linewidth=0.45)
        ax.text(0.5, -0.33, f"({chr(97 + index)}) {dataset} (n={len(values)})",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.5, fontweight="medium")
        ax.text(0.5, -0.44, f"Mean {mean(values):.1f}  ·  Median {median(values):g}",
                transform=ax.transAxes, fontsize=8, ha="center", va="top")
        ax.set_xticks(range(len(BINS)), BINS)
        ax.tick_params(axis="x", length=0, pad=6, labelsize=7.5)
        ax.set_xlim(-0.58, 4.58)
        ax.set_ylim(0, 222)
        ax.set_yticks([0, 50, 100, 150, 200])
        for x, value in enumerate(counts):
            if value:
                annotate_value(ax, (x, value), str(value), offset=(0, 3))
        if dataset == "MVBench":
            note = ax.text(0.97, 0.94, f"{counts[0] / len(values):.1%} with ≤2 I-frames",
                           transform=ax.transAxes, ha="right", va="top", fontsize=8,
                           bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7})
            note.set_gid("key-value")
        print(f"{dataset}: {len(values)} videos, {counts}, mean {mean(values):.1f}, median {median(values):g}")
    axes[0].set_ylabel("Video count", labelpad=5)
    fig.supxlabel("Number of I-frames per video", x=0.533, y=0.19, fontsize=8.5)
    return fig


def reserved_tint(color):
    return tuple(0.8 + 0.2 * channel for channel in to_rgb(color))


def plot_baseline_comparison(metrics):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(PAPER_WIDTH, 2.85))
    fig.subplots_adjust(left=0.192, right=0.982, bottom=0.30, top=0.95, wspace=0.36)
    methods = tuple(MAIN_METHODS.values())
    y = range(len(methods))
    colors = (SLATE, SLATE, SLATE, BLUE, TEAL)
    label_colors = (INK, INK, INK, BLUE, TEAL_TEXT)
    markers = ("o", "o", "o", "s", "D")
    panels = (
        ("accuracy_pct", "(a) Accuracy ↑", "Accuracy (%)", (75.8, 79.2), [76, 77, 78, 79], "%"),
        (SPEEDUP, "(b) Speedup ↑", "Relative to Qwen (×)", (0, 4.8), [0, 1, 2, 3, 4], "×"),
        ("peak_allocated_gib", "(c) Peak memory ↓", "Peak GPU memory (GiB)", (0, 56), [0, 10, 20, 30], ""),
    )
    for ax, (key, title, xlabel, limits, ticks, unit) in zip(axes, panels):
        clean_axis(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.set_ylim(4.65, -0.65)
        ax.set_yticks(y)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.text(0.5, -0.34, title, transform=ax.transAxes, ha="center", va="top",
                fontsize=9, fontweight="medium")
        ax.set_xlabel(xlabel, labelpad=7)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        if key == SPEEDUP:
            ax.barh(y, [row[key] for row in metrics], height=0.5, color=colors,
                    edgecolor="white", linewidth=0.45, zorder=2)
            ax.axvline(1, color=SLATE, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
        for index, (row, color, marker) in enumerate(zip(metrics, colors, markers)):
            if key == "peak_allocated_gib":
                alloc, resv = row[key], row["peak_reserved_gib"]
                if not 0 <= alloc <= resv:
                    raise ValueError(f"Invalid memory peaks for {methods[index]}: {alloc}/{resv}")
                ax.barh(index, resv - alloc, left=alloc, height=0.5,
                        color=reserved_tint(color), edgecolor=color, linewidth=0.85, zorder=2)
                ax.barh(index, alloc, height=0.5, color=color, edgecolor=color,
                        linewidth=0.85, zorder=3)
                label = annotate_value(ax, (resv, index), f"{alloc:.2f}/{resv:.2f}",
                                       offset=(4.5, 0), color=label_colors[index], ha="left", va="center")
                label.set_fontsize(7.8)
                label.set_fontweight("normal")
                label.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 0.5})
                continue
            value = row[key]
            if key != SPEEDUP:
                ax.scatter(value, index, s=34, color=color, marker=marker,
                           edgecolor="white", linewidth=0.45, zorder=3)
            label_left = key == "accuracy_pct" and index < 3
            annotate_value(ax, (value, index), f"{value:.2f}{unit}",
                           offset=(-6 if label_left else 6, 0),
                           color=label_colors[index],
                           ha="right" if label_left else "left", va="center")
    axes[0].set_yticklabels(methods)
    for tick in axes[0].get_yticklabels()[-2:]:
        tick.set_fontweight("medium")
    legend = axes[2].legend(
        handles=(
            Patch(facecolor=SLATE, edgecolor=SLATE, linewidth=0.85, label="Allocated"),
            Patch(facecolor=reserved_tint(SLATE), edgecolor=SLATE, linewidth=0.85, label="Reserved"),
        ),
        loc="upper center", bbox_to_anchor=(0.5, 1.055), borderaxespad=0,
        ncol=2, frameon=False, fontsize=7.4, handlelength=1.1, handleheight=0.8,
        columnspacing=0.9,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_bounds = legend.get_window_extent(renderer)
    if not (fig.bbox.x0 < legend_bounds.x0 < legend_bounds.x1 < fig.bbox.x1
            and fig.bbox.y0 < legend_bounds.y0 < legend_bounds.y1 < fig.bbox.y1):
        raise ValueError("Memory legend crosses the figure edge")
    if any(legend_bounds.overlaps(bar.get_window_extent(renderer)) for ax in axes for bar in ax.patches):
        raise ValueError("Memory legend overlaps a bar")
    return fig


def plot_videomme_sweep(overall, baselines, sweep, p_value, *, chinese_font=None, chinese_semibold=None):
    chinese = chinese_font is not None
    emphasis_font = chinese_semibold or chinese_font
    floor_label = r"N_{\mathrm{floor}}"
    main_default, main_no_floor = overall["fasteromni_full_nf24"], overall["fasteromni_full"]
    video_default = sweep[0]
    main_count, video_count = main_default["questions"], video_default["questions"]
    fig, (main_ax, video_ax) = plt.subplots(1, 2, sharey=True, figsize=(PAPER_WIDTH, 3.15))
    fig.subplots_adjust(left=0.082, right=0.984, bottom=0.28, top=0.83, wspace=0.085)
    titles = (
        (f"(a) 全集汇总（{main_count:,} 题）", f"(b) Video-MME 保底帧数消融（{video_count:,} 题）")
        if chinese else (
            f"(a) Overall ({main_count:,} questions)",
            f"(b) Video-MME ({video_count:,} questions)",
        )
    )
    font = FontProperties(fname=chinese_font, size=8.5)
    main_ax.set_ylim(60, 85)
    main_ax.set_yticks([60, 65, 70, 75, 80, 85])
    main_ax.set_ylabel("准确率 (%)" if chinese else "Accuracy (%)", fontproperties=font, labelpad=5)

    panels = (
        (main_ax, 4.50, (1, 2, 3, 4), overall, (main_default, main_no_floor)),
        (video_ax, 5.62, (1, 2, 3, 4, 5), baselines, sweep),
    )
    baseline_styles = {
        "qwen_uniform32": ("Qwen 原始" if chinese else "Qwen baseline (32f)", "s", "#303940"),
        "fastv_k2_r50": ("FastV", "^", "#71879E"),
        "focus32": ("FOCUS", "v", "#8C7768"),
        "omnizip_joint_audio": ("OmniZip（有声题）" if chinese else "OmniZip (audio)", "P", "#5D6B7B"),
    }
    marker_edge = {"markeredgecolor": "white", "markeredgewidth": 0.55}
    baseline_handles = {
        arm: Line2D([], [], label=name, marker=marker, color=color, markersize=4.8,
                    linestyle="none", **marker_edge)
        for arm, (name, marker, color) in baseline_styles.items()
    }
    sweep_style = {"color": TEAL, "linewidth": 1.4, "marker": "o", "markersize": 5,
                   **marker_edge}
    off_style = {"color": BLUE, "linestyle": "none", "marker": "o", "markersize": 5.8, **marker_edge}
    default_style = {"color": TEAL, "linestyle": "none", "marker": "D", "markersize": 7.5,
                     "markeredgecolor": "white", "markeredgewidth": 0.85}
    default_label = f"${floor_label}={DEFAULT_FLOOR}$"
    handles = [
        *baseline_handles.values(),
        Line2D([], [], label=f"{CORE_LABEL}（无缓存）" if chinese else f"{CORE_LABEL} ({default_label})",
               **off_style),
        Line2D([], [],
               label=f"{FULL_LABEL}（${floor_label}$）" if chinese else f"{FULL_LABEL} (${floor_label}$)",
               **sweep_style),
        Line2D([], [], label=f"默认档（{default_label}）" if chinese else f"Default ({default_label})",
               **default_style),
    ]
    main_ax.legend(
        handles=[handles[index] for index in (0, 4, 1, 5, 2, 6, 3)],
        loc="upper center", bbox_to_anchor=(0.5, 0.985), bbox_transform=fig.transFigure,
        ncol=4, frameon=False, handlelength=1.7, handletextpad=0.45,
        columnspacing=1.15, borderaxespad=0, prop=FontProperties(fname=chinese_font, size=7.3),
    )

    for (ax, xmax, ticks, reference, tradeoff), title in zip(panels, titles):
        clean_axis(ax)
        ax.set_xlim(0.35, xmax)
        ax.set_xticks(ticks)
        ax.set_xlabel("相对 Qwen 原始加速比 (×)" if chinese else "Speedup relative to Qwen (×)",
                      fontproperties=font, labelpad=5)
        ax.text(0.5, -0.33, title, transform=ax.transAxes, ha="center", va="top",
                fontproperties=font)
        qwen = reference["qwen_uniform32"]
        baseline_x = qwen[SPEEDUP]
        ax.axvspan(0.45, 1.18, color="#71889A", alpha=0.10, linewidth=0, zorder=0)
        ax.vlines(baseline_x, 66.5, 85, color=SLATE, alpha=0.6,
                  linestyles=(0, (3, 3)), linewidth=0.75, zorder=1)
        ax.axhline(qwen["accuracy_pct"], color="#BAC4CC",
                   linestyle=(0, (3, 3)), linewidth=0.7, zorder=1)
        panel_baselines = {arm: reference[arm] for arm in baseline_styles if arm in reference}
        if chinese:
            baseline_speeds = [row[SPEEDUP] for row in panel_baselines.values()]
            ax.text((0.45 + 1.18) / 2, 61.7,
                    f"对比基线\n({min(baseline_speeds):.1f}–{max(baseline_speeds):.1f}×)",
                    ha="center", va="center", color="#546370", linespacing=1.06,
                    fontproperties=FontProperties(fname=chinese_font, size=5.7))

        for arm, row in panel_baselines.items():
            # FastV and Qwen nearly coincide. Separate their glyphs in display points.
            offset = 3.4 / 72 if arm == "fastv_k2_r50" else 0
            transform = ax.transData + ScaledTranslation(offset, 0, fig.dpi_scale_trans)
            handle = baseline_handles[arm]
            ax.plot(row[SPEEDUP], row["accuracy_pct"], transform=transform, zorder=4,
                    marker=handle.get_marker(), color=handle.get_color(),
                    markersize=handle.get_markersize(), linestyle="none", **marker_edge)

        x = [row[SPEEDUP] for row in tradeoff]
        y = [row["accuracy_pct"] for row in tradeoff]
        ax.plot(x, y, color=TEAL, linewidth=sweep_style["linewidth"], zorder=2)
        ax.plot(x[1:], y[1:], **{**sweep_style, "linestyle": "none"}, zorder=4)
        ax.plot(x[0], y[0], **default_style, zorder=5)
        off = reference[OFF_ARM]
        off_point = (off[SPEEDUP], off["accuracy_pct"])
        ax.plot(*off_point, **off_style, zorder=5)
        ax.annotate(f"{off[SPEEDUP]:.2f}×", off_point, xytext=(0, -12), textcoords="offset points",
                    ha="center", va="top", color=BLUE, zorder=6,
                    fontproperties=FontProperties(fname=chinese_font, size=7.1))
        if chinese:
            annotate_sweep(ax, tradeoff[0], f"默认档 {default_label}\n{sweep_values(tradeoff[0])}",
                           (0, 12), font=emphasis_font, selected=True)
        else:
            annotate_sweep(ax, tradeoff[0], str(DEFAULT_FLOOR), (0, 6),
                           font=emphasis_font, selected=True)

    annotate_sweep(main_ax, main_no_floor, f"${floor_label}=0$" if chinese else "0",
                   (5, -5), ha="left", font=chinese_font)
    sweep_offsets = {20: ((-4, -5), "right"), 18: ((0, 5), "center"),
                     16: ((4, 5), "left"), 0: ((5, -5), "left")}
    for row in sweep[1:]:
        floor = row["n_floor"]
        offset, ha = sweep_offsets[floor]
        annotate_sweep(video_ax, row, str(floor), offset, ha=ha, font=chinese_font)

    overall_speedup = f"{main_default[SPEEDUP]:.2f}×"
    video_speedup = f"{video_default[SPEEDUP]:.2f}×"
    annotate_speedup(
        main_ax, overall["qwen_uniform32"][SPEEDUP], main_default[SPEEDUP],
        f"提速 {overall_speedup}（p={p_value:.3f}）" if chinese else overall_speedup,
        emphasis_font,
    )
    annotate_speedup(video_ax, baselines["qwen_uniform32"][SPEEDUP], video_default[SPEEDUP],
                     f"默认档提速 {video_speedup}" if chinese else video_speedup, emphasis_font)
    return fig


def sweep_values(row):
    return f"{row[SPEEDUP]:.2f}×, {row['accuracy_pct']:.2f}%"


def annotate_speedup(ax, start, end, text, font):
    y = 66.5
    ax.annotate("", xy=(end, y), xytext=(start, y), zorder=3,
                arrowprops={"arrowstyle": "<->", "color": TEAL, "linewidth": 1.2,
                            "mutation_scale": 9, "shrinkA": 0, "shrinkB": 0})
    ax.annotate(text, ((start + end) / 2, y), xytext=(0, -10), textcoords="offset points",
                ha="center", va="top", color=TEAL_TEXT, zorder=6,
                fontproperties=FontProperties(fname=font, size=7.8, weight="bold"))


def annotate_sweep(ax, row, text, offset, *, font, ha="center", selected=False):
    properties = FontProperties(fname=font, size=8 if selected else 7.1,
                                weight="semibold" if selected else "normal")
    bbox = {"facecolor": "white", "edgecolor": "none", "pad": 0.9} if selected and font else None
    ax.annotate(text, (row[SPEEDUP], row["accuracy_pct"]), xytext=offset, textcoords="offset points",
                ha=ha, va="bottom" if offset[1] > 0 else "top", color=TEAL_TEXT,
                fontproperties=properties, bbox=bbox, zorder=6)


def plot_component_contribution(results_dir):
    metrics_path = results_dir / "FIG6_METRICS.json"
    if not metrics_path.is_file():
        metrics_path = RESULTS / metrics_path.name
    metrics = json.loads(metrics_path.read_text())
    return plot_component_metrics(metrics)


def plot_component_metrics(metrics):
    # The saved metrics use the historical method names as keys.
    methods = (
        ("Qwen baseline", "Qwen baseline", INK),
        ("FastV", "FastV", INK),
        ("FOCUS", "FOCUS", INK),
        ("FasterOmni-off", CORE_LABEL, BLUE),
        ("FasterOmni-full", FULL_LABEL, TEAL_TEXT),
    )
    host_color = "#9AA5B1"
    stages = (
        ("gpu_generate_s", "GPU model.generate", BLUE),
        ("processor_prompt_s", "Processor & prompt", "#7FB3D5"),
        ("host_decode_wait_s", "(a) Host decode & wait", host_color),
        ("aux_blip_s", "Aux. FOCUS selection", "#D95F02"),
    )
    fig = plt.figure(figsize=(6.875, 2.65))
    stage_ax = fig.add_axes([0.178, 0.22, 0.432, 0.49])
    turn_ax = fig.add_axes([0.682, 0.22, 0.304, 0.49])
    for axis, direction in ((stage_ax, "x"), (turn_ax, "y")):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis=direction, color=GRID, linewidth=0.55)
        axis.tick_params(axis="y", labelsize=8)

    stage_ax.spines["left"].set_visible(False)
    stage_ax.tick_params(axis="y", length=0, pad=4)
    stage_metrics = metrics["panel_a"]
    queries = stage_metrics["Qwen baseline"]["queries"]
    stage_ax.set_title(f"(a) End-to-end stage breakdown\n({queries:,} queries)", loc="left", pad=8)
    stage_ax.set_yticks(range(len(methods)), [label for _, label, _ in methods])
    stage_ax.get_yticklabels()[-1].set_fontweight("bold")
    stage_ax.set_ylim(len(methods) - 0.4, -0.6)
    stage_ax.set_xlim(0, 17600)
    stage_ax.set_xticks([0, 4000, 8000, 12000], ["0", "4k", "8k", "12k"])
    stage_ax.set_xlabel("Total wall time (s)", labelpad=4)
    for row, (method, name, color) in enumerate(methods):
        values = stage_metrics[method]
        left = 0
        for key, _, stage_color in stages:
            width = values[key]
            if width:
                stage_ax.barh(row, width, left=left, height=0.56, color=stage_color,
                              edgecolor="white", linewidth=0.45)
            left += width
        label = stage_ax.annotate(
            f'{values["wall_s"]:,.0f} s ({values["speedup"]:.2f}×)',
            (left, row), xytext=(3, 0), textcoords="offset points",
            ha="left", va="center", fontsize=7.5, color=color,
            fontweight="bold" if name in (CORE_LABEL, FULL_LABEL) else "normal",
        )
        label.set_gid("key-value")

    paired = f'{metrics["paired_videos"]:,} videos, {metrics["paired_queries"]:,} queries'
    turn_ax.set_title(f"(b) Latency by query turn\n({paired})", loc="left", pad=8)
    turn_ax.set_ylabel("Mean latency (s)", labelpad=3)
    turn_ax.set_ylim(0, 6.5)
    turn_ax.set_yticks([0, 2, 4, 6])
    turn_ax.set_xlim(-0.54, 6.14)
    paired_methods = ("Qwen baseline", "FasterOmni-off", "FasterOmni-full")
    turn_groups = (("turn_1", "First query", 1), ("turn_2", "Follow-up query", 4.6))
    positions = []
    for turn, group_label, center in turn_groups:
        for offset, method in zip((-1, 0, 1), paired_methods):
            position = center + offset
            positions.append(position)
            values = metrics["panel_b"][method][turn]
            gpu = values["gpu_generate_s"]
            total = values["request_s"]
            turn_ax.bar(position, gpu, width=0.68, color=BLUE,
                        edgecolor="white", linewidth=0.45)
            turn_ax.bar(position, values["host_processor_s"], bottom=gpu, width=0.68,
                        color=host_color, edgecolor="white", linewidth=0.45)
            full = method == "FasterOmni-full"
            label = turn_ax.annotate(
                f"{total:.2f}", (position, total), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.5, color=TEAL_TEXT if full else INK,
                fontweight="bold" if full else "normal",
            )
            label.set_gid("key-value")
        turn_ax.text(center, -0.24, group_label, transform=turn_ax.get_xaxis_transform(),
                     ha="center", va="top", fontsize=8, fontweight="medium")
    turn_ax.set_xticks(positions, ["Qwen", "Core", "Full"] * len(turn_groups))
    turn_ax.tick_params(axis="x", length=0, pad=3, labelsize=8)

    legend = [(label, color) for _, label, color in stages]
    legend.append(("(b) Host + processor", host_color))
    fig.legend([Patch(facecolor=color) for _, color in legend], [label for label, _ in legend],
               loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=len(legend), frameon=False,
               fontsize=7.5, handlelength=1.05, handletextpad=0.4, columnspacing=0.85)
    fig.text(0.5, 0.884,
             f"{FULL_LABEL} adds input reuse, prefetch to cut waits, and EncoderCache to skip re-encoding.",
             ha="center", va="center", fontsize=7.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--qwen-results-dir", type=Path)
    parser.add_argument("--output-dir", "--pdf-dir", dest="output_dir", type=Path, default=PAPER_FIGURES)
    figure_only = parser.add_mutually_exclusive_group()
    figure_only.add_argument("--figure5-only", action="store_true", help="Render only Figure 5")
    figure_only.add_argument("--figure6-only", action="store_true", help="Render only Figure 6")
    parser.add_argument("--paper-results-only", action="store_true",
                        help="Render the six results PDFs without replacing the hand-drawn Figure 2")
    args = parser.parse_args()
    configure_style()
    warnings.filterwarnings("error", message=r"Glyph .* missing from font")
    qwen_results = args.qwen_results_dir or args.results_dir / "reference"
    figures = []
    if not (args.figure5_only or args.figure6_only):
        supply = load_iframe_supply(args.results_dir)
        metrics = load_main_metrics(args.results_dir)
        figures.extend((
            ("iframe_distribution", plot_iframe_distribution(supply)),
            ("baseline_comparison", plot_baseline_comparison(metrics)),
            ("gating_effect_accuracy", plot_gating_effect("accuracy")),
            ("gating_effect_frames", plot_gating_effect("frames")),
        ))
        if not args.paper_results_only:
            figures.append(("two_stage_compression", plot_two_stage_compression(args.results_dir, qwen_results)))
    if not args.figure6_only:
        overall = load_overall_tradeoff(args.results_dir)
        baselines, sweep = load_sweep_metrics(args.results_dir)
        p_value = load_overall_mcnemar(args.results_dir, qwen_results, overall)
        figures.append(("pareto_videomme", plot_videomme_sweep(overall, baselines, sweep, p_value)))
    if not args.figure5_only:
        figures.append(("component_contribution", plot_component_contribution(args.results_dir)))
    for name, fig in figures:
        validate_layout(fig)
        validate_bar_labels(fig)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, fig in figures:
        fig.savefig(args.output_dir / f"{name}.pdf",
                    metadata={"Title": name, "Creator": "FasterOmni figure generator"})
        fig.savefig(args.output_dir / f"{name}.png", dpi=400)
        plt.close(fig)
        print(f"Validated and generated {name}.pdf")


if __name__ == "__main__":
    main()
