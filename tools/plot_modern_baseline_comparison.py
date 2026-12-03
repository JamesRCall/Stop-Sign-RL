#!/usr/bin/env python3
"""Publication figures for the audited five-method revision-3 comparison."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["DIRP", "Greedy", "Random", "FIPatch", "IMPACT"]
LABELS = ["DIRP", "Greedy", "Random", "FIPatch*", "IMPACT*"]
DETECTORS = ["yolo8", "yolo11", "fasterrcnn_v2", "fcos", "retinanet_v2", "rtdetr"]
NAMES = ["YOLOv8", "YOLOv11", "Faster R-CNN v2", "FCOS", "RetinaNet v2", "RT-DETR"]
COLORS = ["#0072B2", "#6B7280", "#E69F00", "#CC79A7", "#009E73"]
MARKERS = ["D", "s", "^", "o", "P"]
BLUE = LinearSegmentedColormap.from_list("paper_blue", ["#F1F5F9", "#94BED8", "#205E89", "#103B59"])


def matrix(rows, key):
    return np.array([[float(rows[d, m][key]) for m in METHODS] for d in DETECTORS])


def draw_matrix(ax, values, cmap, formatter, show_rows=True, fontsize=11):
    image = ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(5), LABELS)
    ax.set_yticks(range(6), NAMES if show_rows else [""]*6)
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=10)
    ax.get_xticklabels()[0].set_fontweight("bold")
    for i in range(6):
        for j in range(5):
            rgb = image.cmap(image.norm(values[i, j]))[:3]
            luminance = np.dot(rgb, [.2126, .7152, .0722])
            ax.text(j, i, formatter(values[i, j]), ha="center", va="center",
                fontsize=fontsize, color="white" if luminance < .52 else "#162B3A",
                fontweight="bold" if j == 0 else "normal")
    ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def save(fig, output, stem):
    for extension in ["png", "pdf"]:
        fig.savefig(output/f"{stem}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def notes(fig, line1, line2, y1=.08, y2=.04):
    fig.text(.035, y1, line1, fontsize=8.3, color="#415365")
    fig.text(.035, y2, line2, fontsize=8.3, color="#415365")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    # Imported server evidence is kept separate from new locally generated runs.
    p.add_argument("--input", default="results/imported/modern_baselines_v3_results/runs/modern_baselines_v3_rgb/comparison.csv")
    p.add_argument("--output", default="runs/modern_baseline_figures_v3")
    args = p.parse_args()
    source, output = ROOT/args.input, ROOT/args.output
    data = list(csv.DictReader(source.open(newline="", encoding="utf-8-sig")))
    rows = {(r["detector"], r["method"]): r for r in data}
    expected = {(d, m) for d in DETECTORS for m in METHODS}
    if set(rows) != expected or len(data) != len(expected):
        raise ValueError("Expected exactly one row per detector/method")
    for row in data:
        if int(row["completed_seeds"]) != 5 or int(row["incomplete_seeds"]) != 0:
            raise ValueError("These finalized figures require all five seeds")
        for key in ["ASR", "mean_after_conf", "mean_area"]:
            if not 0 <= float(row[key]) <= 1:
                raise ValueError(f"Invalid {key}")
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    asr, confidence, area = (matrix(rows, key) for key in ["ASR", "mean_after_conf", "mean_area"])

    fig = plt.figure(figsize=(10.5, 5.5))
    fig.text(.035, .94, "Attack success across detectors", fontsize=17, weight="bold", color="#163A52")
    fig.text(.035, .885, "Confidence-based ASR: activated stop-sign confidence ≤ 0.20", fontsize=10.5, color="#415365")
    ax = fig.add_axes([.205, .215, .65, .56])
    def percent(value):
        x = value*100
        return f"{x:.0f}%" if np.isclose(x, round(x)) else f"{x:.1f}%"
    im = draw_matrix(ax, asr, BLUE, percent, fontsize=12)
    bar = fig.colorbar(im, cax=fig.add_axes([.885, .215, .017, .56]))
    bar.set_ticks([0, .2, .4, .6, .8, 1], labels=["0", "20", "40", "60", "80", "100"])
    bar.set_label("ASR (%)", labelpad=8)
    bar.outline.set_visible(False)
    notes(fig,
        "* Detector/UV adaptations. Five seed groups per detector; Random includes all 50 trials per seed.",
        "Saved DIRP/Greedy/Random results are reused. Clean-reference differences prevent exact paired-scene claims.")
    save(fig, output, "01_baseline_asr_matrix")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6))
    fig.subplots_adjust(left=.155, right=.975, top=.72, bottom=.24, wspace=.14)
    fig.text(.025, .945, "Confidence suppression and patch footprint", fontsize=17, weight="bold", color="#163A52")
    fig.text(.025, .89, "Mean values across the five configured seed groups; lower is better in both panels", fontsize=10.5, color="#415365")
    for ax, values, title, fmt, label in zip(axes,
            [confidence, area], ["(a) Activated stop-sign confidence", "(b) Patch area"],
            [lambda v: f"{v:.3f}", lambda v: f"{100*v:.1f}%"], ["Confidence", "Area (% of sign)"]):
        im = draw_matrix(ax, values, BLUE.reversed(), fmt, show_rows=ax is axes[0], fontsize=10.5)
        ax.set_title(title, loc="left", pad=39, weight="bold")
        box = ax.get_position()
        cax = fig.add_axes([box.x0+.02, .165, box.width-.04, .018])
        bar = fig.colorbar(im, cax=cax, orientation="horizontal")
        ticks = [0, .25, .5, .75, 1]
        bar.set_ticks(ticks, labels=["0", "0.25", "0.50", "0.75", "1"] if label == "Confidence" else ["0", "25", "50", "75", "100"])
        bar.set_label(label, fontsize=8.5, labelpad=1)
        bar.ax.tick_params(labelsize=8)
        bar.outline.set_visible(False)
    notes(fig,
        "* Detector/UV adaptations. Random means include 50 trials per seed. A mean below 0.20 does not imply every seed succeeds.",
        "DIRP/Greedy/Random reuse saved results; scenes are not verified identical to the new runs. Patch area is not a hard shared constraint.",
        y1=.055, y2=.018)
    save(fig, output, "02_baseline_confidence_and_area")

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 8.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.98, top=.82, bottom=.245, wspace=.14, hspace=.28)
    fig.text(.035, .95, "Confidence–area trade-off", fontsize=17, weight="bold", color="#163A52")
    fig.text(.035, .90, "Each point is one detector/method mean; lower confidence and smaller area are preferable", fontsize=10.5, color="#415365")
    for i, (ax, name) in enumerate(zip(axes.flat, NAMES)):
        ax.set_axisbelow(True)
        ax.grid(color="#E4EAF0", linewidth=.7)
        ax.axhline(.2, color="#6D7D8A", linestyle=(0, (4, 3)), linewidth=1.1, zorder=1)
        ax.axvline(.3, color="#6D7D8A", linestyle=(0, (4, 3)), linewidth=1.1, zorder=1)
        for j, (color, marker) in enumerate(zip(COLORS, MARKERS)):
            ax.scatter(area[i, j], confidence[i, j], s=87 if j == 0 else 74,
                marker=marker, facecolor=color, edgecolor="#243747" if j == 0 else "white",
                linewidth=1.1, zorder=5 if j == 0 else 4)
        ax.set_title(f"({chr(97+i)}) {name}", loc="left", weight="bold", fontsize=10.5)
        ax.set_xlim(-.04, 1.06)
        ax.set_ylim(-.04, 1.055)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.set_yticks([0, .2, .4, .6, .8, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(labelsize=9)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("#ABB8C4")
    fig.text(.535, .175, "Mean patch area (% of sign)", ha="center", fontsize=11)
    fig.text(.021, .55, "Mean activated stop-sign confidence", va="center", rotation=90, fontsize=11)
    handles = [Line2D([], [], color=c, marker=m, linestyle="none", markersize=8, label=l)
               for c, m, l in zip(COLORS, MARKERS, LABELS)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .10), ncol=5, frameon=False, columnspacing=2.6)
    notes(fig,
        "Dashed guides: confidence 0.20 and nominal area 30%. Means do not determine ASR; daylight preservation is not encoded.",
        "* Detector/UV adaptations. Saved DIRP/Greedy/Random results are reused; exact paired-scene equivalence is unverified.",
        y1=.065, y2=.025)
    save(fig, output, "03_baseline_confidence_area_tradeoff")

    metadata = dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        detectors=dict(zip(DETECTORS, NAMES)), methods=METHODS,
        notes=["No runtime chart: original/new hardware differs and Random timing is per candidate.",
               "Random ASR averages all 50 trials per seed, not a best-of-50 search.",
               "Confidence ASR and stricter joint area/daylight success must not be conflated.",
               "Original 30% area setting was a soft penalty. Joint success for saved methods is unavailable.",
               "Mean confidence/area scatter points do not establish per-seed joint success.",
               "The new methods use 1500 candidates per search; budgets of the saved methods are not equalized."])
    (output/"figure_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    (output/"source_comparison.csv").write_bytes(source.read_bytes())
    print("\n".join(str(path) for path in sorted(output.glob("*.png"))))


if __name__ == "__main__":
    main()
