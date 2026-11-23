"""Figure 3: metric means with sample SD, above a continuous log-axis comparison.

These are not independent training runs or confidence intervals.
Output: 175 mm wide PNG (600 dpi), PDF, and SVG; minimum lettering 12 pt.
"""

import json
import math
import statistics

from build_v5_comparison_figures import (
    METRICS,
    METRIC_LABELS,
    OUTPUT,
    SOURCE,
    WIDTH,
    prepare_axes,
    save_figure,
)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def build_figure():
    summary = json.loads(SOURCE.read_text())
    assert summary["status"] == "PASS"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.labelweight": "semibold",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "hatch.linewidth": 0.6,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    figure = Figure(figsize=(WIDTH, 13 / 2.54))
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_axes((0.14, 0.46, 0.84, 0.47))
    size_ax = figure.add_axes((0.14, 0.13, 0.80, 0.18))
    models = ("CATCH", "Proposed")
    colors = ("#777777", "#FFFFFF")
    width, gap = 0.30, 0.16

    for index, (arm, model, color) in enumerate(
        zip(("original", "linear"), models, colors)
    ):
        stored = json.loads((SOURCE.parent / "benchmark" / arm / "ARM.json").read_text())
        records = sorted(stored["records"], key=lambda record: record["draw"])
        assert [record["draw"] for record in records] == [0, 1, 2]
        count = summary["api_summary"][arm]["parameters"]
        assert count == stored["parameters"]
        size_ax.plot(
            count, 0.5, marker="o" if index == 0 else "s",
            markersize=9, markerfacecolor=color, markeredgecolor="#303030",
            markeredgewidth=1.2, linestyle="none", zorder=3,
        )
        count_label = f"{count / 1e6:.1f}M" if count >= 1e6 else f"{count / 1e3:.1f}K"
        size_ax.annotate(
            model, (count, 0.5), xytext=(0, 15),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=12, fontweight="semibold",
        )
        size_ax.annotate(
            count_label, (count, 0.5), xytext=(0, -15),
            textcoords="offset points", ha="center", va="top",
            fontsize=12, fontweight="semibold",
        )
        means, deviations = [], []
        for metric in METRICS:
            values = [record["metrics"][metric] for record in records]
            assert all(math.isfinite(value) and 0 <= value <= 1 for value in values)
            mean, deviation = statistics.mean(values), statistics.stdev(values)
            assert math.isclose(
                mean, summary["api_summary"][arm]["metrics_mean"][metric],
                rel_tol=0, abs_tol=1e-12,
            )
            assert 0 <= mean - deviation <= mean + deviation <= 1
            means.append(mean)
            deviations.append(deviation)
            print(f"{model} {metric}: {mean:.4f} +/- {deviation:.4f}")

        positions = [group + (index - 0.5) * (width + gap)
                     for group in range(len(METRICS))]
        bars = ax.bar(
            positions, means, width=width, label=model, color=color,
            edgecolor="#303030", linewidth=0.7, zorder=3,
            yerr=deviations, capsize=3.5,
            error_kw={"ecolor": "#000000", "elinewidth": 1.2, "capthick": 1.2},
        )
        for bar, mean, deviation, metric in zip(bars, means, deviations, METRICS):
            if index == 1:
                bar.set_hatch("///")
            ax.annotate(
                f"{mean:.4f}",
                (bar.get_x() + bar.get_width() / 2, mean + deviation),
                xytext=(-5 if index == 0 else 5, 10 if metric == "f1" else 5),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=12, fontweight="semibold",
            )
        assert [bar.get_height() for bar in bars] == means

    ax.set(
        ylabel="Metric value", ylim=(0, 1), xlim=(-0.6, 3.6),
        xticks=list(range(len(METRICS))), xticklabels=METRIC_LABELS,
        yticks=[0, 0.2, 0.4, 0.6, 0.8, 1],
    )
    prepare_axes(ax)
    figure.legend(
        loc="upper center", bbox_to_anchor=(0.54, 1),
        ncol=2, frameon=False, handlelength=1.6, columnspacing=2,
    )
    size_ax.set(
        xscale="log", xlim=(1e4, 2e9), ylim=(0, 1), yticks=[],
        xticks=[1e4, 1e5, 1e6, 1e7, 1e8, 1e9],
        xticklabels=["10K", "100K", "1M", "10M", "100M", "1B"],
    )
    size_ax.minorticks_off()
    size_ax.set_axisbelow(True)
    size_ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    size_ax.spines[["top", "right", "left"]].set_visible(False)
    size_ax.spines["bottom"].set_color("#888888")
    size_ax.tick_params(axis="x", color="#888888")
    figure.text(0.54, 0.025, "Total parameters (log scale)",
                ha="center", va="bottom", fontsize=13, fontweight="semibold")
    canvas.draw()
    renderer = canvas.get_renderer()
    labels = list(ax.texts) + list(size_ax.texts)
    label_boxes = [label.get_window_extent(renderer) for label in labels]
    overlaps = [
        (labels[index].get_text(), labels[other].get_text())
        for index, left in enumerate(label_boxes)
        for other, right in enumerate(label_boxes)
        if other > index and left.overlaps(right)
    ]
    assert not overlaps, f"Metric value labels overlap: {overlaps}"
    assert all(
        figure.bbox.contains(box.x0, box.y0) and figure.bbox.contains(box.x1, box.y1)
        for box in label_boxes
    ), "Metric value labels are clipped."
    OUTPUT.mkdir(exist_ok=True)
    save_figure(figure, "figure3-performance-and-parameters-log")
    return figure


if __name__ == "__main__":
    result = build_figure()
    print("PASS: archived means and sample SD; 3 mask states; labels unclipped.")
    plt.close(result)
