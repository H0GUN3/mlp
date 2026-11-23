"""Plot the single post-hoc passing mask condition; never substitute for all draws."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from build_v5_comparison_figures import COLORS, METRICS, METRIC_LABELS, MODELS, save_figure

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "catch_decoder_target_audit_20261024" / "benchmark"
NOTE = "Condition 3 only: selected post hoc (1 of 3 passed)"


def main():
    raw = [json.loads((DATA / arm / "ARM.json").read_text())
           for arm in ("original", "linear")]
    indexed = [{record["draw"]: record for record in arm["records"]} for arm in raw]
    passing = []
    for draw in indexed[0]:
        passes = all(indexed[1][draw]["metrics"][key]
                     >= indexed[0][draw]["metrics"][key] - 1e-6 for key in METRICS)
        assert passes == indexed[1][draw]["quality_non_degradation"]
        if passes:
            passing.append(draw)
    assert passing == [2]
    records = [arm[2] for arm in indexed]
    times = [record["cost"]["seconds"] for record in records]
    memory = [record["cost"]["peak_allocated_bytes"] / 2**20 for record in records]
    parameters = [arm["parameters"] for arm in raw]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 15,
        "axes.titlesize": 16, "axes.titleweight": "semibold",
        "axes.labelsize": 15, "xtick.labelsize": 15, "ytick.labelsize": 15,
        "legend.fontsize": 15, "pdf.fonttype": 42, "svg.fonttype": "none",
    })

    def style(ax):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#888888")
        ax.tick_params(axis="y", length=0, pad=9)

    def bar_pair(ax, values, labels):
        for index, (value, label) in enumerate(zip(values, labels)):
            bars = ax.barh(1 - index, value, height=0.42, color=COLORS[index],
                           edgecolor="#303030", hatch="///" if index else None)
            assert bars[0].get_width() == value
            ax.annotate(label, (value, 1 - index), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=16,
                        fontweight="semibold")
        ax.set(yticks=[1, 0], yticklabels=MODELS, ylim=(-0.65, 1.65))
        style(ax)

    def export(fig, name):
        fig.canvas.draw()
        for ax in fig.axes:
            for text in ax.texts:
                box = text.get_window_extent()
                assert fig.bbox.contains(box.x0, box.y0)
                assert fig.bbox.contains(box.x1, box.y1)
        save_figure(fig, name)
        plt.close(fig)

    cost, axes = plt.subplots(1, 2, figsize=(17.5 / 2.54, 10 / 2.54))
    cost.subplots_adjust(left=0.12, right=0.98, top=0.84, bottom=0.16, wspace=0.85)
    for ax, values, labels, title, ylabel, ymax, ticks in (
        (axes[0], times, [f"{v:.3f}" for v in times],
         "Prediction time", "Time (s)", 1.65, [0, 0.5, 1, 1.5]),
        (axes[1], memory, [f"{v:,.1f}" for v in memory],
         "GPU memory", "Peak allocation (MiB)", 4400, [0, 1000, 2000, 3000, 4000]),
    ):
        for index, (value, label) in enumerate(zip(values, labels)):
            bars = ax.bar(index, value, width=0.50, color=COLORS[index],
                          edgecolor="#303030", hatch="///" if index else None)
            assert bars[0].get_height() == value
            ax.annotate(label, (index, value), xytext=(0, 7),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=15, fontweight="semibold")
        ax.set(ylim=(0, ymax), yticks=ticks, ylabel=ylabel,
               xticks=[0, 1], xticklabels=MODELS, xlim=(-0.65, 1.65))
        ax.set_title(title, pad=13)
        style(ax)
        ax.grid(False, axis="x")
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    export(cost, "cost-selected-condition3-v5")

    performance, (scores, size) = plt.subplots(
        2, 1, figsize=(17.5 / 2.54, 17 / 2.54))
    scores.set_position((0.16, 0.44, 0.80, 0.41))
    size.set_position((0.16, 0.09, 0.80, 0.18))
    score_labels = []
    for index, record in enumerate(records):
        values = [record["metrics"][key] for key in METRICS]
        positions = [3 - group + (0.5 - index) * 0.46 for group in range(4)]
        bars = scores.barh(positions, values, height=0.30, color=COLORS[index],
                           edgecolor="#303030", label=MODELS[index],
                           hatch="///" if index else None)
        assert [bar.get_width() for bar in bars] == values
        for bar, value, key in zip(bars, values, METRICS):
            label = f"{value:.4f}" if key in ("auroc", "auprc") else f"{value:.3f}"
            score_labels.append(scores.annotate(
                label, (value, bar.get_y() + 0.15), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=15,
                fontweight="semibold"))
    scores.set(xlim=(0, 1), ylim=(-0.65, 3.65), xlabel="Score",
               yticks=[3, 2, 1, 0], yticklabels=METRIC_LABELS)
    scores.set_title("Detection performance", loc="left", pad=13)
    style(scores)
    performance.legend(*scores.get_legend_handles_labels(), loc="upper center",
                       bbox_to_anchor=(0.56, 0.99), ncol=2, frameon=False)
    bar_pair(size, [value / 1e6 for value in parameters], ["837.4M", "54.2K"])
    size.set(xlim=(0, 1100), xticks=[0, 250, 500, 750, 1000],
             xlabel="Total parameters (millions)")
    size.set_title("Model size", loc="left", pad=13)
    performance.canvas.draw()
    boxes = [label.get_window_extent() for label in score_labels]
    assert all(not a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i+1:])
    export(performance, "performance-size-selected-condition3-v5")
    print(json.dumps({
        "condition": 3, "draw": 2, "selection": NOTE,
        "models": {model: {"metrics": record["metrics"], "seconds": time,
                          "peak_allocated_MiB": mem, "parameters": count}
                   for model, record, time, mem, count
                   in zip(MODELS, records, times, memory, parameters)},
        "time_reduction_percent": (1 - times[1] / times[0]) * 100,
        "memory_reduction_percent": (1 - memory[1] / memory[0]) * 100,
    }, indent=2))
    print("PASS: only draw 2 passes; two selected-condition figures exported.")


if __name__ == "__main__":
    main()
