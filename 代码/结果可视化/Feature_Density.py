from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties


DATASET_DIR = Path(__file__).resolve().parent / "../../UCI HAR Dataset"
FIGURE_DIR = Path(__file__).resolve().parent / "figures"

FEATURES = [
    {
        "name": "tBodyAccMag-mean()",
        "column": 200,
        "output": "典型特征分布图1.png",
    },
    {
        "name": "tBodyAcc-sma()",
        "column": 15,
        "output": "典型特征分布图2.png",
    },
]

ACTIVITY_NAMES = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying",
}

STATIC_ACTIVITIES = [4, 5, 6]
DYNAMIC_ACTIVITIES = [1, 2, 3]

COLORS = {
    1: "#B8DBB3",
    2: "#72B063",
    3: "#719AAC",
    4: "#E29135",
    5: "#94C6CD",
    6: "#4A5F7E",
}

# 修改字体大小的位置：如需统一调整图中文字和数字字号，只需修改此处。
FONT_SIZE = 25

EN_FONT = FontProperties(family="Times New Roman", size=FONT_SIZE)


def load_feature_and_labels(
    dataset_dir: Path,
    feature_column: int,
) -> tuple[np.ndarray, np.ndarray]:
    feature_values = []
    labels = []

    for split in ["train", "test"]:
        x_path = dataset_dir / split / f"X_{split}.txt"
        y_path = dataset_dir / split / f"y_{split}.txt"
        feature_values.append(np.loadtxt(x_path, usecols=[feature_column]))
        labels.append(np.loadtxt(y_path, dtype=int))

    return np.concatenate(feature_values), np.concatenate(labels)


def gaussian_kde(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    values = values[np.isfinite(values)]
    n = len(values)
    std = np.std(values, ddof=1)
    bandwidth = 1.06 * std * n ** (-1 / 5)

    if bandwidth <= 0:
        bandwidth = 1e-3

    scaled = (grid[:, None] - values[None, :]) / bandwidth
    density = np.exp(-0.5 * scaled**2).sum(axis=1)
    density /= n * bandwidth * np.sqrt(2 * np.pi)
    return density


def plot_group_density(
    ax: plt.Axes,
    feature_values: np.ndarray,
    labels: np.ndarray,
    activity_ids: list[int],
    feature_name: str,
    show_ylabel: bool,
) -> None:
    group_values = np.concatenate(
        [feature_values[labels == activity_id] for activity_id in activity_ids]
    )
    x_margin = max((group_values.max() - group_values.min()) * 0.08, 0.05)
    grid = np.linspace(group_values.min() - x_margin, group_values.max() + x_margin, 450)

    for activity_id in activity_ids:
        activity_values = feature_values[labels == activity_id]
        density = gaussian_kde(activity_values, grid)
        ax.plot(
            grid,
            density,
            color=COLORS[activity_id],
            linewidth=2.1,
            label=ACTIVITY_NAMES[activity_id],
        )
        ax.fill_between(grid, density, color=COLORS[activity_id], alpha=0.12)

    ax.set_xlabel(feature_name, fontproperties=EN_FONT)
    if show_ylabel:
        ax.set_ylabel("Density", fontproperties=EN_FONT)

    ax.grid(True, linestyle="--", linewidth=0.6, color="#D7DDE0", alpha=0.8)
    ax.legend(frameon=False, prop=EN_FONT, loc="upper right")
    ax.tick_params(colors="#4A4F54", labelsize=FONT_SIZE)

    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontproperties(EN_FONT)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#9AA3A8")
    ax.spines["bottom"].set_color("#9AA3A8")


def plot_feature_density(feature_name: str, feature_column: int, output_path: Path) -> None:
    feature_values, labels = load_feature_and_labels(DATASET_DIR, feature_column)

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=220)
    plot_group_density(
        axes[0],
        feature_values,
        labels,
        STATIC_ACTIVITIES,
        feature_name,
        show_ylabel=True,
    )
    plot_group_density(
        axes[1],
        feature_values,
        labels,
        DYNAMIC_ACTIVITIES,
        feature_name,
        show_ylabel=False,
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    for feature in FEATURES:
        output_path = FIGURE_DIR / feature["output"]
        plot_feature_density(
            feature["name"],
            feature["column"],
            output_path,
        )

    print(f"Figures saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
