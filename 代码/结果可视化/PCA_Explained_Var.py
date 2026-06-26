from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


DATASET_DIR = Path(__file__).resolve().parent / "../../UCI HAR Dataset"
FIGURE_DIR = Path(__file__).resolve().parent / "figures"
OUTPUT_PATH = FIGURE_DIR / "PCA累计解释方差.png"

MARKED_COMPONENTS = [10, 20, 50, 100, 150, 200, 300, 400, 500, 561]

# 修改字体大小的位置：如需统一调整图中文字和数字字号，只需修改此处。
FONT_SIZE = 25
SMALL_FONT_SIZE = 16

EN_FONT = FontProperties(family="Times New Roman", size=FONT_SIZE)
CN_FONT = FontProperties(family="SimSun", size=FONT_SIZE)
SMALL_EN_FONT = FontProperties(family="Times New Roman", size=SMALL_FONT_SIZE)


def load_train_features(dataset_dir: Path) -> np.ndarray:
    return np.loadtxt(dataset_dir / "train" / "X_train.txt")


def calculate_cumulative_explained_variance(x_train: np.ndarray) -> np.ndarray:
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)

    pca = PCA(n_components=x_train_scaled.shape[1], random_state=42)
    pca.fit(x_train_scaled)
    return np.cumsum(pca.explained_variance_ratio_)


def plot_cumulative_explained_variance(
    cumulative_explained_variance: np.ndarray,
    output_path: Path,
) -> None:
    component_numbers = np.arange(1, len(cumulative_explained_variance) + 1)
    marked_components = [
        component
        for component in MARKED_COMPONENTS
        if component <= len(cumulative_explained_variance)
    ]
    marked_values = cumulative_explained_variance[np.array(marked_components) - 1]

    threshold = 0.95
    threshold_component = int(np.searchsorted(cumulative_explained_variance, threshold) + 1)
    threshold_value = cumulative_explained_variance[threshold_component - 1]
    pca_300_value = cumulative_explained_variance[299]

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(13, 7.5), dpi=220)
    ax.plot(
        component_numbers,
        cumulative_explained_variance,
        color="#4A5F7E",
        linewidth=2.8,
        label="累计解释方差贡献率",
    )
    ax.scatter(
        marked_components,
        marked_values,
        color="#E29135",
        edgecolor="#2F3437",
        linewidth=0.8,
        s=70,
        zorder=3,
        label="指定主成分数量",
    )

    ax.axhline(threshold, color="#72B063", linestyle="--", linewidth=1.8)
    ax.axvline(threshold_component, color="#72B063", linestyle="--", linewidth=1.8)
    ax.axvline(300, color="#719AAC", linestyle="--", linewidth=1.8)

    ax.scatter(
        [threshold_component],
        [threshold_value],
        color="#72B063",
        edgecolor="#2F3437",
        linewidth=0.9,
        s=130,
        zorder=4,
    )
    ax.scatter(
        [300],
        [pca_300_value],
        color="#719AAC",
        edgecolor="#2F3437",
        linewidth=0.9,
        s=130,
        zorder=4,
    )

    ax.annotate(
        f"95%: {threshold_component} PCs",
        xy=(threshold_component, threshold_value),
        xytext=(threshold_component + 35, threshold_value - 0.11),
        arrowprops={"arrowstyle": "->", "color": "#2F3437", "linewidth": 1.2},
        fontproperties=SMALL_EN_FONT,
        color="#2F3437",
    )
    ax.annotate(
        f"PCA-300: {pca_300_value:.4f}",
        xy=(300, pca_300_value),
        xytext=(175, pca_300_value - 0.10),
        arrowprops={"arrowstyle": "->", "color": "#2F3437", "linewidth": 1.2},
        fontproperties=SMALL_EN_FONT,
        color="#2F3437",
    )

    ax.set_xlabel("主成分数量", fontproperties=CN_FONT, labelpad=12)
    ax.set_ylabel("累计方差贡献率", fontproperties=CN_FONT, labelpad=12)
    ax.set_xlim(1, len(cumulative_explained_variance))
    ax.set_ylim(0, 1.02)

    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontproperties(EN_FONT)

    ax.tick_params(axis="both", colors="#4A4F54", labelsize=FONT_SIZE)
    ax.grid(True, linestyle="--", linewidth=0.65, color="#D7DDE0")
    ax.set_axisbelow(True)

    legend = ax.legend(frameon=False, loc="lower right", prop=CN_FONT)
    for text in legend.get_texts():
        text.set_fontproperties(CN_FONT)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#9AA3A8")
    ax.spines["bottom"].set_color("#9AA3A8")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    x_train = load_train_features(DATASET_DIR)
    cumulative_explained_variance = calculate_cumulative_explained_variance(x_train)
    plot_cumulative_explained_variance(cumulative_explained_variance, OUTPUT_PATH)
    print(f"Figure saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
