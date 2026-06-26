from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties


FIGURE_DIR = Path(__file__).resolve().parent / "figures"

OUTPUT_PATHS = {
    "Accuracy": FIGURE_DIR / "Improvement_Accuracy.png",
    "Precision": FIGURE_DIR / "Improvement_Precision.png",
    "Recall": FIGURE_DIR / "Improvement_Recall.png",
    "F1-score": FIGURE_DIR / "Improvement_F1_score.png",
}

# 修改字体大小的位置：如需统一调整图中文字和数字字号，只需修改此处。
FONT_SIZE = 25

EN_FONT = FontProperties(family="Times New Roman", size=FONT_SIZE)
CN_FONT = FontProperties(family="SimSun", size=FONT_SIZE)
SMALL_EN_FONT = FontProperties(family="Times New Roman", size=15)

METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]

PCA_RBF_SVM_RESULTS = {
    10: {"Accuracy": 0.8456, "Precision": 0.8540, "Recall": 0.8456, "F1-score": 0.8427},
    20: {"Accuracy": 0.8755, "Precision": 0.8801, "Recall": 0.8755, "F1-score": 0.8752},
    50: {"Accuracy": 0.9152, "Precision": 0.9169, "Recall": 0.9152, "F1-score": 0.9153},
    100: {"Accuracy": 0.9359, "Precision": 0.9368, "Recall": 0.9359, "F1-score": 0.9358},
    200: {"Accuracy": 0.9491, "Precision": 0.9496, "Recall": 0.9491, "F1-score": 0.9490},
    300: {"Accuracy": 0.9522, "Precision": 0.9526, "Recall": 0.9522, "F1-score": 0.9521},
    400: {"Accuracy": 0.9522, "Precision": 0.9526, "Recall": 0.9522, "F1-score": 0.9521},
    500: {"Accuracy": 0.9522, "Precision": 0.9526, "Recall": 0.9522, "F1-score": 0.9521},
    561: {"Accuracy": 0.9522, "Precision": 0.9526, "Recall": 0.9522, "F1-score": 0.9521},
}

PCA_LDA_RBF_SVM_RESULTS = {
    10: {"Accuracy": 0.8110, "Precision": 0.8206, "Recall": 0.8110, "F1-score": 0.8072},
    20: {"Accuracy": 0.8514, "Precision": 0.8574, "Recall": 0.8514, "F1-score": 0.8496},
    50: {"Accuracy": 0.9006, "Precision": 0.9032, "Recall": 0.9006, "F1-score": 0.9004},
    100: {"Accuracy": 0.9332, "Precision": 0.9338, "Recall": 0.9332, "F1-score": 0.9330},
    200: {"Accuracy": 0.9535, "Precision": 0.9540, "Recall": 0.9535, "F1-score": 0.9535},
    300: {"Accuracy": 0.9746, "Precision": 0.9748, "Recall": 0.9746, "F1-score": 0.9745},
    400: {"Accuracy": 0.9705, "Precision": 0.9706, "Recall": 0.9705, "F1-score": 0.9704},
    500: {"Accuracy": 0.9664, "Precision": 0.9669, "Recall": 0.9664, "F1-score": 0.9664},
    561: {"Accuracy": 0.9678, "Precision": 0.9680, "Recall": 0.9678, "F1-score": 0.9677},
}


def apply_common_style() -> None:
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False


def plot_metric_improvement(
    pca_components: list[int],
    before_values: np.ndarray,
    after_values: np.ndarray,
    metric: str,
    output_path: Path,
) -> None:
    apply_common_style()

    x = np.arange(len(pca_components))
    improvement = after_values - before_values

    fig, ax = plt.subplots(figsize=(13.5, 7.5), dpi=220)

    ax.plot(
        x,
        before_values,
        color="#719AAC",
        linewidth=2.8,
        marker="o",
        markersize=7,
        label="PCA-n + RBF-SVM",
    )
    ax.plot(
        x,
        after_values,
        color="#E29135",
        linewidth=2.8,
        marker="o",
        markersize=7,
        label="PCA-n + LDA-5 + RBF-SVM",
    )

    ax.fill_between(
        x,
        before_values,
        after_values,
        where=after_values >= before_values,
        interpolate=True,
        color="#72B063",
        alpha=0.26,
        label="Positive improvement",
    )
    ax.fill_between(
        x,
        before_values,
        after_values,
        where=after_values < before_values,
        interpolate=True,
        color="#4A5F7E",
        alpha=0.18,
        label="Negative improvement",
    )

    for index, delta in enumerate(improvement):
        if delta > 0:
            ax.text(
                x[index],
                max(before_values[index], after_values[index]) + 0.004,
                f"+{delta:.3f}",
                ha="center",
                va="bottom",
                fontproperties=SMALL_EN_FONT,
                color="#2F3437",
            )

    ax.set_xlabel("PCA维度", fontproperties=CN_FONT, labelpad=12)
    ax.set_ylabel(metric, fontproperties=EN_FONT, labelpad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([str(component) for component in pca_components])
    ax.set_ylim(
        min(before_values.min(), after_values.min()) - 0.025,
        max(before_values.max(), after_values.max()) + 0.025,
    )

    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontproperties(EN_FONT)

    ax.tick_params(axis="both", colors="#4A4F54", labelsize=FONT_SIZE)
    ax.grid(True, linestyle="--", linewidth=0.65, color="#D7DDE0", alpha=0.85)
    ax.set_axisbelow(True)

    legend = ax.legend(frameon=False, loc="lower right", prop=EN_FONT)
    for text in legend.get_texts():
        text.set_fontproperties(EN_FONT)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#9AA3A8")
    ax.spines["bottom"].set_color("#9AA3A8")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pca_components = sorted(set(PCA_RBF_SVM_RESULTS) & set(PCA_LDA_RBF_SVM_RESULTS))

    for metric in METRICS:
        before_values = np.array(
            [PCA_RBF_SVM_RESULTS[component][metric] for component in pca_components]
        )
        after_values = np.array(
            [PCA_LDA_RBF_SVM_RESULTS[component][metric] for component in pca_components]
        )
        plot_metric_improvement(
            pca_components,
            before_values,
            after_values,
            metric,
            OUTPUT_PATHS[metric],
        )

    print(f"Improvement figures saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
