"""Plot Table 2 detection means and total model parameters from archived results.

The means summarize three mask-randomization conditions, not three retrainings.
At 175 mm width, lettering is 15–16 pt. Exports: 600-dpi PNG, PDF, and SVG.
Run with the existing .venv-eadro/bin/python; no model execution is performed.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from build_v5_comparison_figures import (
    COLORS,
    METRIC_LABELS,
    METRICS,
    MODELS,
    OUTPUT,
    SOURCE,
    prepare_axes,
    save_figure,
)


def build_figure(data):
    assert data["status"] == "PASS"
    records = [data["api_summary"][key] for key in ("original", "linear")]
    assert all(len(record["quality_gate_per_draw"]) == 3 for record in records)
    parameters = [record["parameters"] for record in records]
    assert parameters == [837_423_724, 54_220]
    expected_labels = [
        ["0.7615", "0.0966", "0.153", "0.826"],
        ["0.7621", "0.0965", "0.156", "0.844"],
    ]
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "axes.titlesize": 16,
        "axes.titleweight": "semibold",
        "axes.labelsize": 15,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 15,
        "hatch.linewidth": 0.7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.constrained_layout.h_pad": 0.12,
        "figure.constrained_layout.w_pad": 0.08,
        "figure.constrained_layout.hspace": 0.12,
    })
    figure, (performance, size) = plt.subplots(
        2, 1,
        figsize=(17.5 / 2.54, 16 / 2.54),
        gridspec_kw={"height_ratios": [2.8, 1]},
        constrained_layout=False,
    )
    performance.set_position((0.16, 0.44, 0.80, 0.41))
    size.set_position((0.16, 0.10, 0.80, 0.17))
    value_labels = []
    bar_height = 0.30
    for index, (model, record, color) in enumerate(zip(MODELS, records, COLORS)):
        values = [record["metrics_mean"][key] for key in METRICS]
        assert all(0 <= value <= 1 for value in values)
        labels = [
            f"{value:.4f}" if key in ("auroc", "auprc") else f"{value:.3f}"
            for key, value in zip(METRICS, values)
        ]
        assert labels == expected_labels[index]
        positions = [3 - group + (0.5 - index) * 0.46 for group in range(4)]
        bars = performance.barh(
            positions, values, height=bar_height, label=model, color=color,
            edgecolor="#303030", linewidth=0.9, zorder=3,
            hatch="///" if index else None,
        )
        for bar, label in zip(bars, labels):
            value_labels.append(performance.annotate(
                label, (bar.get_width(), bar.get_y() + bar_height / 2),
                xytext=(6, 0),
                textcoords="offset points", ha="left", va="center",
                fontsize=15, fontweight="semibold",
            ))
        assert [bar.get_width() for bar in bars] == values
    performance.set(
        xlabel="Mean score", xlim=(0, 1), ylim=(-0.65, 3.65),
        yticks=[3, 2, 1, 0], yticklabels=METRIC_LABELS,
        xticks=[0, 0.2, 0.4, 0.6, 0.8, 1],
    )
    performance.set_title("Detection performance", loc="left", pad=13)
    legend = figure.legend(
        *performance.get_legend_handles_labels(),
        loc="upper center", bbox_to_anchor=(0.56, 0.995),
        ncol=2, frameon=False, handlelength=1.4, columnspacing=1.4,
    )
    prepare_axes(performance)
    performance.tick_params(axis="y", length=0, pad=9)
    performance.grid(False, axis="y")
    performance.grid(axis="x", color="#DDDDDD", linewidth=0.6)

    for index, (value, label, color) in enumerate(zip(
        parameters, ("837.4M", "54.2K"), COLORS,
    )):
        bars = size.barh(
            1 - index, value / 1e6, height=0.42, color=color,
            edgecolor="#303030", linewidth=0.9, zorder=3,
            hatch="///" if index else None,
        )
        assert bars[0].get_width() == value / 1e6
        value_labels.append(size.annotate(
            label, (value / 1e6, 1 - index), xytext=(8, 0),
            textcoords="offset points", ha="left", va="center",
            fontsize=16, fontweight="semibold",
        ))
    size.set(
        title="Fewer model parameters", xlabel="Total parameters (millions)",
        xlim=(0, 1100), ylim=(-0.65, 1.65),
        xticks=[0, 250, 500, 750, 1000],
        yticks=[1, 0], yticklabels=MODELS,
    )
    size.set_title("", loc="center")
    size.set_title("Model size", loc="left", pad=13)
    size.minorticks_off()
    size.set_axisbelow(True)
    size.grid(axis="x", color="#DDDDDD", linewidth=0.7)
    size.spines[["top", "right", "left"]].set_visible(False)
    size.spines["bottom"].set_color("#888888")
    size.tick_params(axis="y", length=0, pad=9)
    size.tick_params(axis="x", color="#888888")

    figure.canvas.draw()
    bounds = figure.bbox
    for label in value_labels:
        box = label.get_window_extent()
        assert bounds.contains(box.x0, box.y0)
        assert bounds.contains(box.x1, box.y1)
    performance_boxes = [label.get_window_extent() for label in value_labels[:8]]
    for index, box in enumerate(performance_boxes):
        assert not box.overlaps(legend.get_window_extent())
        assert all(not box.overlaps(other) for other in performance_boxes[index + 1:])
    assert performance.get_xlim() == (0, 1)
    assert size.get_xscale() == "linear"
    assert size.get_xlim()[0] == 0
    assert performance.get_position().x0 == size.get_position().x0
    assert performance.get_position().x1 == size.get_position().x1
    OUTPUT.mkdir(exist_ok=True)
    save_figure(figure, "performance-and-model-size-aligned-v5")
    return figure


if __name__ == "__main__":
    figure = build_figure(json.loads(SOURCE.read_text()))
    plt.close(figure)
    print("PASS: archived means and total parameters match; labels are in bounds.")
    print(OUTPUT / "performance-and-model-size-aligned-v5.png")
