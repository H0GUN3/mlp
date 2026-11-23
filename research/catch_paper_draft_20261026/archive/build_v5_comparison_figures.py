"""Replot archived CATCH/Linear results; no model execution or new measurements.

Figures are 175 mm wide with 12 pt minimum lettering at their intended size.
Run this file to regenerate the PNG (600 dpi), PDF, and SVG versions.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "catch_decoder_target_audit_20261024" / "ANALYSIS.json"
OUTPUT = ROOT / "figures"
WIDTH = 17.5 / 2.54
MODELS = ("CATCH", "Linear")
COLORS = ("#3A3A3A", "#FFFFFF")
METRICS = ("auroc", "auprc", "f1", "affiliation_f1")
METRIC_LABELS = ("AUROC", "AP", "F1", "Aff-F1")


def prepare_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#888888")
        ax.spines[side].set_linewidth(0.7)
    ax.tick_params(axis="both", length=3, color="#888888")


def save_figure(fig, name):
    fig.canvas.draw()
    # Keep the physical page width fixed rather than cropping away the margins.
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT / f"{name}.{extension}", dpi=600, facecolor="white")
    return fig


def build_figures(data):
    assert data["status"] == "PASS"
    records = [data["api_summary"][key] for key in ("original", "linear")]
    assert all(len(record["quality_gate_per_draw"]) == 3 for record in records)
    assert all(0 <= record["metrics_mean"][key] <= 1
               for record in records for key in METRICS)
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "semibold",
        "axes.labelsize": 13,
        "axes.labelweight": "semibold",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "hatch.linewidth": 0.6,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    cost, axes = plt.subplots(1, 2, figsize=(WIDTH, 8.6 / 2.54))
    cost.subplots_adjust(left=0.12, right=0.985, bottom=0.14, top=0.86,
                         wspace=0.65)
    cost_specs = (
        ("time_median_seconds", "Prediction time", "Time (s)",
         1.65, [0, 0.4, 0.8, 1.2, 1.6], ".2f"),
        ("peak_allocated_MiB", "GPU memory", "Peak allocation (MiB)",
         4300, [0, 1000, 2000, 3000, 4000], ",.1f"),
    )
    for ax, (key, title, ylabel, ymax, ticks, number_format) in zip(axes, cost_specs):
        values = [record[key] for record in records]
        assert 0 < values[1] < values[0] < ymax
        bars = ax.bar([0, 1], values, width=0.52, color=COLORS,
                      edgecolor="#303030", linewidth=0.7, zorder=3)
        bars[1].set_hatch("///")
        for bar, value in zip(bars, values):
            ax.annotate(format(value, number_format),
                        (bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=12, fontweight="semibold")
        ax.set(title=title, ylabel=ylabel, ylim=(0, ymax),
               xticks=[0, 1], xticklabels=MODELS, yticks=ticks, xlim=(-0.6, 1.6))
        if key == "peak_allocated_MiB":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        prepare_axes(ax)
        assert [bar.get_height() for bar in bars] == values
    save_figure(cost, "cost-comparison-v5")

    detection = plt.figure(figsize=(WIDTH, 8.9 / 2.54))
    ax = detection.add_subplot()
    detection.subplots_adjust(left=0.12, right=0.985, bottom=0.14, top=0.86)
    width = 0.30
    pair_gap = 0.16
    for index, (model, record, color) in enumerate(zip(MODELS, records, COLORS)):
        values = [record["metrics_mean"][key] for key in METRICS]
        positions = [group + (index - 0.5) * (width + pair_gap)
                     for group in range(len(METRICS))]
        bars = ax.bar(positions, values, width=width, label=model, color=color,
                      edgecolor="#303030", linewidth=0.7, zorder=3)
        for bar, value, key in zip(bars, values, METRICS):
            if index == 1:
                bar.set_hatch("///")
            # Extra AP/AUROC digit prevents near-equal rounded means looking exact.
            label = f"{value:.4f}" if key in ("auroc", "auprc") else f"{value:.3f}"
            ax.annotate(label, (bar.get_x() + bar.get_width() / 2, value),
                        xytext=(-5 if index == 0 else 5, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=12, fontweight="semibold")
        assert [bar.get_height() for bar in bars] == values
    ax.set(ylabel="Metric value", ylim=(0, 1),
           xticks=list(range(len(METRICS))), xticklabels=METRIC_LABELS,
           yticks=[0, 0.2, 0.4, 0.6, 0.8, 1], xlim=(-0.6, 3.6))
    prepare_axes(ax)
    detection.legend(loc="upper center", bbox_to_anchor=(0.54, 1),
                     ncol=2, frameon=False, handlelength=1.6, columnspacing=2)
    save_figure(detection, "detection-comparison-v5")
    return cost, detection


if __name__ == "__main__":
    figures = build_figures(json.loads(SOURCE.read_text()))
    assert len(figures) == 2
    print("PASS: two zero-baseline figures; plotted values match archived summaries.")
    for figure in figures:
        plt.close(figure)
