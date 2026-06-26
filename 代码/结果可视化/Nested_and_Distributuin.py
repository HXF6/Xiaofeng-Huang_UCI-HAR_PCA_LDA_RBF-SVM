from pathlib import Path
from collections import Counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties


DATASET_DIR = Path(__file__).resolve().parent / "../../UCI HAR Dataset"
FIGURE_DIR = Path(__file__).resolve().parent / "figures"

ACTIVITY_ORDER = [1, 2, 3, 4, 5, 6]
DYNAMIC_IDS = [1, 2, 3]
STATIC_IDS = [4, 5, 6]

COLORS = ["#B8DBB3", "#72B063", "#719AAC", "#E29135", "#94C6CD", "#4A5F7E"]
INNER_COLORS = ["#94C6CD", "#72B063"]

FONT_SIZE = 25
SMALL_FONT_SIZE = 18

EN_FONT = FontProperties(family="Times New Roman", size=FONT_SIZE)
SMALL_EN_FONT = FontProperties(family="Times New Roman", size=SMALL_FONT_SIZE)

CN_FONT = FontProperties(family="SimSun", size=FONT_SIZE)
SMALL_CN_FONT = FontProperties(family="SimSun", size=SMALL_FONT_SIZE)


def load_activity_labels(dataset_dir: Path) -> dict[int, str]:
    labels = {}
    with (dataset_dir / "activity_labels.txt").open("r", encoding="utf-8") as file:
        for line in file:
            activity_id, activity_name = line.strip().split(maxsplit=1)
            labels[int(activity_id)] = activity_name.replace("_", " ").title()
    return labels


def count_activity_samples(dataset_dir: Path) -> Counter:
    counts = Counter()
    for split in ["train", "test"]:
        label_path = dataset_dir / split / f"y_{split}.txt"
        with label_path.open("r", encoding="utf-8") as file:
            counts.update(int(line.strip()) for line in file if line.strip())
    return counts


def make_percent_label(name: str, value: int, total: int) -> str:
    return f"{name}\n{value / total:.1%}"


def plot_activity_distribution(
    labels: dict[int, str],
    counts: Counter,
    output_path: Path,
) -> None:
    activity_names = [labels[activity_id] for activity_id in ACTIVITY_ORDER]
    sample_counts = [counts[activity_id] for activity_id in ACTIVITY_ORDER]

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(13, 7.5), dpi=220)
    y_positions = np.arange(len(activity_names))

    bars = ax.barh(
        y_positions,
        sample_counts,
        color=COLORS,
        edgecolor="#2F3437",
        linewidth=0.8,
        height=0.68,
    )

    ax.set_yticks(y_positions, activity_names)
    ax.invert_yaxis()
    ax.set_xlabel("样本数量", fontproperties=CN_FONT, labelpad=12)

    max_count = max(sample_counts)
    ax.set_xlim(0, max_count * 1.16)
    ax.xaxis.grid(True, linestyle="--", linewidth=0.65, color="#D7DDE0")
    ax.set_axisbelow(True)

    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontproperties(EN_FONT)

    for bar, sample_count in zip(bars, sample_counts):
        ax.text(
            sample_count + max_count * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{sample_count:,}",
            va="center",
            ha="left",
            fontproperties=SMALL_EN_FONT,
            color="#2F3437",
        )

    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors="#4A4F54", labelsize=FONT_SIZE)

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#9AA3A8")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_activity_nested_pie(
    labels: dict[int, str],
    counts: Counter,
    output_path: Path,
) -> None:
    total_samples = sum(counts[activity_id] for activity_id in ACTIVITY_ORDER)

    outer_values = [counts[activity_id] for activity_id in ACTIVITY_ORDER]
    outer_labels = [
        make_percent_label(labels[activity_id], counts[activity_id], total_samples)
        for activity_id in ACTIVITY_ORDER
    ]

    dynamic_count = sum(counts[activity_id] for activity_id in DYNAMIC_IDS)
    static_count = sum(counts[activity_id] for activity_id in STATIC_IDS)
    inner_values = [dynamic_count, static_count]
    inner_labels = [
        make_percent_label("Dynamic", dynamic_count, total_samples),
        make_percent_label("Static", static_count, total_samples),
    ]

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(10, 10), dpi=220)
    ax.set_aspect("equal")

    ax.pie(
        outer_values,
        radius=1.0,
        labels=outer_labels,
        labeldistance=0.78,
        startangle=90,
        counterclock=False,
        colors=COLORS,
        textprops={
            "fontproperties": SMALL_CN_FONT,  # ========== 修改点 2 ==========
            "color": "#2F3437",
            "ha": "center",
            "va": "center",
        },
        wedgeprops={"width": 0.32, "edgecolor": "white", "linewidth": 3.0},
    )

    ax.pie(
        inner_values,
        radius=0.68,
        labels=inner_labels,
        labeldistance=0.48,
        startangle=90,
        counterclock=False,
        colors=INNER_COLORS,
        textprops={
            "fontproperties": EN_FONT,  # ========== 修改点 3 ==========
            "color": "#263238",
            "ha": "center",
            "va": "center",
            "weight": "bold",
        },
        wedgeprops={"width": 0.68, "edgecolor": "white", "linewidth": 3.2},
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    labels = load_activity_labels(DATASET_DIR)
    counts = count_activity_samples(DATASET_DIR)

    plot_activity_distribution(
        labels,
        counts,
        FIGURE_DIR / "数据集类别分布图.png",
    )
    plot_activity_nested_pie(
        labels,
        counts,
        FIGURE_DIR / "数据集类别占比图.png",
    )

    print(f"Figures saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()