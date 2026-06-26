from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties


DATASET_DIR = Path(__file__).resolve().parent / "../../UCI HAR Dataset"
FIGURE_DIR = Path(__file__).resolve().parent / "figures"
OUTPUT_PATH = FIGURE_DIR / "特征对相关系数分布图.png"

CORRELATION_BINS = [(left / 10, (left + 1) / 10) for left in range(10)]

COLORS = [
    "#B8DBB3",
    "#72B063",
    "#719AAC",
    "#E29135",
    "#94C6CD",
    "#4A5F7E",
    "#B8DBB3",
    "#72B063",
    "#719AAC",
    "#E29135",
]

# 修改字体大小的位置：如需统一调整图中文字和数字字号，只需修改此处。
FONT_SIZE = 25

EN_FONT = FontProperties(family="Times New Roman", size=FONT_SIZE)
CN_FONT = FontProperties(family="SimSun", size=FONT_SIZE)


def load_feature_matrix(dataset_dir: Path) -> np.ndarray:
    train_x = np.loadtxt(dataset_dir / "train" / "X_train.txt")
    test_x = np.loadtxt(dataset_dir / "test" / "X_test.txt")
    return np.vstack([train_x, test_x])


def count_correlation_intervals(feature_matrix: np.ndarray) -> list[int]:
    correlation_matrix = np.corrcoef(feature_matrix, rowvar=False)
    absolute_correlations = np.abs(correlation_matrix)

    upper_triangle_indices = np.triu_indices_from(absolute_correlations, k=1)
    feature_pair_correlations = absolute_correlations[upper_triangle_indices]

    counts = []
    for left, right in CORRELATION_BINS:
        if right == 1.0:
            count = np.sum(
                (feature_pair_correlations >= left)
                & (feature_pair_correlations <= right)
            )
        else:
            count = np.sum(
                (feature_pair_correlations >= left)
                & (feature_pair_correlations < right)
            )
        counts.append(int(count))

    return counts


def plot_correlation_interval_counts(counts: list[int], output_path: Path) -> None:
    interval_labels = [f"{left:.1f} ~ {right:.1f}" for left, right in CORRELATION_BINS]

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(17, 7.5), dpi=220)
    x_positions = np.arange(len(interval_labels))

    bars = ax.bar(
        x_positions,
        counts,
        color=COLORS,
        edgecolor="#2F3437",
        linewidth=0.9,
        width=0.62,
    )

    ax.set_xlabel("相关系数区间", fontproperties=CN_FONT, labelpad=12)
    ax.set_ylabel("特征对数量", fontproperties=CN_FONT, labelpad=12)
    ax.set_xticks(x_positions, interval_labels)

    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontproperties(EN_FONT)

    ax.tick_params(axis="both", colors="#4A4F54", labelsize=FONT_SIZE)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.65, color="#D7DDE0")
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#9AA3A8")
    ax.spines["bottom"].set_color("#9AA3A8")

    max_count = max(counts)
    ax.set_ylim(0, max_count * 1.18)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count + max_count * 0.025,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontproperties=EN_FONT,
            color="#2F3437",
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    feature_matrix = load_feature_matrix(DATASET_DIR)
    counts = count_correlation_intervals(feature_matrix)
    plot_correlation_interval_counts(counts, OUTPUT_PATH)
    print(f"Figure saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
