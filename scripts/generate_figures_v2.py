#!/usr/bin/env python3
"""Render compact, vector-first figures for a two-column CV/ML paper.

Values retain the reported precision of the original figures. Latency is warm
resident-model arm wall time; memory is Qwen's PyTorch peak allocated memory.
FOCUS's independent BLIP worker is outside the allocated-memory metric.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PAPER_WIDTH = 6.875  # inches, standard two-column paper figure width
SLATE = "#8C969F"
BLUE = "#0072B2"  # color-vision-friendly Okabe-Ito palette
TEAL = "#009E73"
INK = "#27323A"
GRID = "#E1E5E8"
METHODS = ["Qwen baseline", "FastV", "FOCUS", "FasterOmni-off", "FasterOmni-full"]
ACCURACY = np.array([74.8, 74.8, 74.8, 75.8, 75.8])
SPEEDUP = np.array([1.00, 1.08, 0.60, 1.37, 2.93])
MEMORY = np.array([22.04, 20.07, 22.04, 19.18, 19.38])
COMPONENT_TIMES = np.array([255.5, 218.6, 148.0, 144.4])


def configure_style():
    """Readable final-size typography and embedded TrueType PDF text."""
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "axes.titleweight": "medium",
        "axes.titlepad": 9,
        "axes.linewidth": 0.65,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.unicode_minus": True,
    })


def clean_axis(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.55)


def annotate_value(ax, xy, text, *, offset=(0, 5), color=INK, ha="center", va=None):
    label = ax.annotate(
        text, xy=xy, xytext=offset, textcoords="offset points",
        ha=ha, va=va or ("bottom" if offset[1] >= 0 else "top"),
        fontsize=8.5, color=color, fontweight="semibold",
        annotation_clip=False, zorder=5,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.65},
    )
    label.set_gid("key-value")
    return label


def comparison_bracket(ax, x0, x1, y, text, *, height=2, color=TEAL):
    """Place a comparison in reserved headroom, clear of bars and value labels."""
    ax.plot([x0, x0, x1, x1], [y-height, y, y, y-height],
            color=color, linewidth=0.9, clip_on=False)
    label = annotate_value(ax, ((x0+x1)/2, y), text, offset=(0, 3), color=color)
    label.set_gid("comparison-label")


def plot_baseline_comparison():
    # Separate aligned metrics avoid dual-axis visual coupling. Accuracy and
    # memory use dot plots, so their zoomed axes do not distort bar lengths.
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(PAPER_WIDTH, 2.68))
    fig.subplots_adjust(left=0.192, right=0.982, bottom=0.225, top=0.825, wspace=0.43)
    y = np.arange(len(METHODS))
    colors = [SLATE, SLATE, SLATE, BLUE, TEAL]
    markers = ["o", "o", "o", "s", "D"]
    for ax in axes:
        clean_axis(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.set_ylim(4.65, -0.65)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.set_yticks(y)
    axes[0].set_yticklabels(METHODS)
    for tick in axes[0].get_yticklabels():
        if tick.get_text().startswith("FasterOmni"):
            tick.set_fontweight("medium")

    accuracy_ax, speed_ax, memory_ax = axes
    for row, (acc, mem, color, marker) in enumerate(zip(ACCURACY, MEMORY, colors, markers)):
        accuracy_ax.scatter(acc, row, s=34, color=color, marker=marker,
                            edgecolor="white", linewidth=0.45, zorder=3)
        memory_ax.scatter(mem, row, s=34, color=color, marker=marker,
                          edgecolor="white", linewidth=0.45, zorder=3)
    accuracy_ax.set_title("(a) Accuracy ↑", loc="left")
    accuracy_ax.set_xlabel("Accuracy (%)", labelpad=7)
    accuracy_ax.set_xlim(73.7, 77.45)
    accuracy_ax.set_xticks([74, 75, 76, 77])
    # Both FasterOmni arms tie at 75.8%; label full only as requested.
    annotate_value(accuracy_ax, (ACCURACY[4], 4), "75.8%",
                   offset=(7, 0), color=TEAL, ha="left", va="center")

    speed_ax.barh(y, SPEEDUP, height=0.50, color=colors,
                  edgecolor="white", linewidth=0.45, zorder=2)
    speed_ax.axvline(1, color=SLATE, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
    speed_ax.set_title("(b) Speedup ↑", loc="left")
    speed_ax.set_xlabel("Relative to Qwen (×)", labelpad=7)
    speed_ax.set_xlim(0, 3.85)
    speed_ax.set_xticks([0, 1, 2, 3])
    for index in (2, 4):
        annotate_value(speed_ax, (SPEEDUP[index], index), f"{SPEEDUP[index]:.2f}×",
                       offset=(5, 0), color=colors[index] if index == 4 else INK,
                       ha="left", va="center")

    memory_ax.set_title("(c) Peak memory ↓", loc="left")
    memory_ax.set_xlabel("Qwen allocated (GiB)", labelpad=7)
    memory_ax.set_xlim(17.7, 23.55)
    memory_ax.set_xticks([18, 20, 22])
    annotate_value(memory_ax, (MEMORY[3], 3), "19.18",
                   offset=(7, 0), color=BLUE, ha="left", va="center")
    return fig


def plot_gating_effect(metric):
    configs = ["Forced I-frame\n(no gating)", "Gating\nenabled"]
    fig, ax = plt.subplots(figsize=(3.25, 2.50))
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.22, top=0.96)
    x = np.arange(2)
    clean_axis(ax)
    ax.set_xticks(x, configs)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.set_xlim(-0.65, 1.65)
    if metric == "accuracy":
        values, unit = [50.84, 67.23], "%"
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80])
    elif metric == "frames":
        values, unit = [2.98, 30.49], ""
        ax.set_ylabel("Mean frames per question")
        ax.set_ylim(0, 37)
        ax.set_yticks([0, 10, 20, 30])
    else:
        raise ValueError(f"Unknown gating metric {metric!r}")
    ax.bar(x, values, color=[SLATE, TEAL], width=0.52,
           edgecolor="white", linewidth=0.5)
    for xi, value in zip(x, values):
        annotate_value(ax, (xi, value), f"{value:.2f}{unit}")
    if metric == "accuracy":
        comparison_bracket(ax, 0, 1, 84, "+16.39 pp", height=2)
    return fig


def plot_component_contribution():
    stages = ["A\nPer-query", "B\n+Input\nreuse", "C\n+Async\nprefetch", "D\n+Encoder\ncache"]
    fig, ax = plt.subplots(figsize=(3.25, 3.45))
    fig.subplots_adjust(left=0.165, right=0.985, bottom=0.18, top=0.965)
    x = np.arange(4)
    clean_axis(ax)
    ax.bar(x, COMPONENT_TIMES, width=0.55, color=[SLATE, "#AACBDF", BLUE, TEAL],
           edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, stages)
    ax.tick_params(axis="x", length=0, pad=7, labelsize=8)
    ax.set_ylabel("End-to-end latency (s) ↓")
    ax.set_ylim(0, 385)
    ax.set_yticks([0, 100, 200, 300])
    ax.set_xlim(-0.62, 3.62)
    for xi, value in zip(x, COMPONENT_TIMES):
        annotate_value(ax, (xi, value), f"{value:.1f} s")
    comparison_bracket(ax, 0, 1, 302, "−14.5%", height=7, color=BLUE)
    comparison_bracket(ax, 1, 2, 266, "−32.3%", height=7, color=BLUE)
    comparison_bracket(ax, 2, 3, 208, "−2.4%", height=7, color=TEAL)
    comparison_bracket(ax, 0, 3, 350, "−43.5% total", height=7)
    return fig


def validate_layout(fig):
    """Fail on clipped text or collisions between quantitative annotations."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    quantitative = []
    for ax in fig.axes:
        labels = [*ax.get_xticklabels(), *ax.get_yticklabels(), *ax.texts,
                  ax.xaxis.label, ax.yaxis.label, ax.title, ax._left_title]
        for label in labels:
            if not label.get_visible() or not label.get_text():
                continue
            bbox = label.get_window_extent(renderer)
            if bbox.x0 < bounds.x0-1 or bbox.x1 > bounds.x1+1 or bbox.y0 < bounds.y0-1 or bbox.y1 > bounds.y1+1:
                raise ValueError(f"Text outside canvas: {label.get_text()!r}")
            if label.get_gid() in {"key-value", "comparison-label"}:
                # Quantitative callouts occupy white space outside filled bars.
                for bar in ax.patches:
                    if bar.get_visible() and bbox.overlaps(bar.get_window_extent(renderer)):
                        raise ValueError(f"Annotation overlaps a bar: {label.get_text()!r}")
                quantitative.append((label, bbox))
    for i, (left, a) in enumerate(quantitative):
        for right, b in quantitative[i+1:]:
            if a.overlaps(b):
                raise ValueError(f"Overlapping annotations: {left.get_text()!r}, {right.get_text()!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent/"figures")
    parser.add_argument("--dpi", type=int, default=400, help="PNG resolution; PDF remains vector")
    args = parser.parse_args()
    if args.dpi < 300:
        parser.error("Use at least 300 dpi for raster output")
    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, plot in (("baseline_comparison", plot_baseline_comparison),
                       ("gating_effect_accuracy", lambda: plot_gating_effect("accuracy")),
                       ("gating_effect_frames", lambda: plot_gating_effect("frames")),
                       ("component_contribution", plot_component_contribution)):
        fig = plot()
        validate_layout(fig)
        # Fixed physical dimensions are preserved for reproducible paper sizing.
        fig.savefig(args.output_dir/f"{name}.pdf", metadata={"Creator": "FasterOmni figure generator", "Title": name})
        fig.savefig(args.output_dir/f"{name}.png", dpi=args.dpi)
        print(f"Generated {args.output_dir/name}.pdf/png (layout check passed)")
        plt.close(fig)


if __name__ == "__main__":
    main()
