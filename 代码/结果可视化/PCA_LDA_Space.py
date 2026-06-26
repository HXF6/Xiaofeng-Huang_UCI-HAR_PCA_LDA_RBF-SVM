from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler


DATASET_DIR = Path(__file__).resolve().parent / "../../UCI HAR Dataset"
FIGURE_DIR = Path(__file__).resolve().parent / "figures"
OUTPUT_2D = FIGURE_DIR / "PCA_LDA可视化_2D.png"
OUTPUT_3D = FIGURE_DIR / "PCA_LDA可视化_3D.png"

PCA_COMPONENTS = 300
LDA_COMPONENTS = 5

ACTIVITY_NAMES = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying",
}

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


def load_uci_har_data(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train = np.loadtxt(dataset_dir / "train" / "X_train.txt")
    y_train = np.loadtxt(dataset_dir / "train" / "y_train.txt", dtype=int)
    x_test = np.loadtxt(dataset_dir / "test" / "X_test.txt")
    y_test = np.loadtxt(dataset_dir / "test" / "y_test.txt", dtype=int)
    return x_train, y_train, x_test, y_test


def get_pca_lda_embeddings(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    pca = PCA(n_components=PCA_COMPONENTS, random_state=42)
    x_train_pca = pca.fit_transform(x_train_scaled)
    x_test_pca = pca.transform(x_test_scaled)

    lda = LinearDiscriminantAnalysis(n_components=LDA_COMPONENTS)
    x_train_lda = lda.fit_transform(x_train_pca, y_train)
    x_test_lda = lda.transform(x_test_pca)

    return x_train_lda, x_test_lda


def apply_common_style() -> None:
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False


def plot_pca_lda_2d(embedding: np.ndarray, labels: np.ndarray, output_path: Path) -> None:
    apply_common_style()

    fig, ax = plt.subplots(figsize=(11, 8), dpi=220)

    for activity_id, activity_name in ACTIVITY_NAMES.items():
        mask = labels == activity_id
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=18,
            color=COLORS[activity_id],
            edgecolors="none",
            alpha=0.72,
            label=activity_name,
        )

    ax.set_xlabel("LDA 1", fontproperties=EN_FONT, labelpad=10)
    ax.set_ylabel("LDA 2", fontproperties=EN_FONT, labelpad=10)

    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontproperties(EN_FONT)

    ax.tick_params(axis="both", colors="#4A4F54", labelsize=FONT_SIZE)
    ax.grid(True, linestyle="--", linewidth=0.6, color="#D7DDE0", alpha=0.85)
    ax.set_axisbelow(True)

    legend = ax.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        prop=EN_FONT,
        markerscale=1.6,
        borderaxespad=0,
    )
    for text in legend.get_texts():
        text.set_fontproperties(EN_FONT)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#9AA3A8")
    ax.spines["bottom"].set_color("#9AA3A8")

    fig.savefig(output_path, bbox_inches="tight", facecolor="white", format="png")
    plt.close(fig)


def plot_pca_lda_3d(embedding: np.ndarray, labels: np.ndarray, output_path: Path) -> None:
    apply_common_style()

    fig = plt.figure(figsize=(12, 9), dpi=220)
    ax = fig.add_subplot(111, projection="3d")

    for activity_id, activity_name in ACTIVITY_NAMES.items():
        mask = labels == activity_id
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            embedding[mask, 2],
            s=15,
            color=COLORS[activity_id],
            edgecolors="none",
            alpha=0.7,
            label=activity_name,
        )

    ax.set_xlabel("LDA 1", fontproperties=EN_FONT, labelpad=16)
    ax.set_ylabel("LDA 2", fontproperties=EN_FONT, labelpad=16)
    ax.set_zlabel("LDA 3", fontproperties=EN_FONT, labelpad=16)

    for tick_label in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
        tick_label.set_fontproperties(EN_FONT)

    ax.tick_params(axis="both", colors="#4A4F54", labelsize=FONT_SIZE)
    ax.grid(True, linestyle="--", linewidth=0.6, color="#D7DDE0", alpha=0.85)
    ax.view_init(elev=22, azim=-55)

    legend = ax.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.04, 0.5),
        prop=EN_FONT,
        markerscale=1.8,
        borderaxespad=0,
    )
    for text in legend.get_texts():
        text.set_fontproperties(EN_FONT)

    fig.savefig(output_path, bbox_inches="tight", facecolor="white", format="png")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    x_train, y_train, x_test, y_test = load_uci_har_data(DATASET_DIR)
    _, x_test_pca_lda = get_pca_lda_embeddings(x_train, y_train, x_test)

    plot_pca_lda_2d(x_test_pca_lda[:, :2], y_test, OUTPUT_2D)
    plot_pca_lda_3d(x_test_pca_lda[:, :3], y_test, OUTPUT_3D)

    print(f"2D PCA-LDA figure saved to: {OUTPUT_2D}")
    print(f"3D PCA-LDA figure saved to: {OUTPUT_3D}")


if __name__ == "__main__":
    main()