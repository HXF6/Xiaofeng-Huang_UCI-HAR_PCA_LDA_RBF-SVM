from pathlib import Path
import csv
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


DATASET_DIR = Path(__file__).resolve().parent / "../../UCI HAR Dataset"
PCA_COMPONENTS = [10, 20, 50, 100, 200, 300, 400, 500, 561]
RESULT_CSV = Path(__file__).resolve().with_name("PCA_LDA_RBF_SVM_results.csv")


def load_uci_har_data(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train = np.loadtxt(dataset_dir / "train" / "X_train.txt")
    y_train = np.loadtxt(dataset_dir / "train" / "y_train.txt", dtype=int)
    x_test = np.loadtxt(dataset_dir / "test" / "X_test.txt")
    y_test = np.loadtxt(dataset_dir / "test" / "y_test.txt", dtype=int)
    return x_train, y_train, x_test, y_test


def build_pca_features(
    x_train: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    pca = PCA(n_components=max(PCA_COMPONENTS), random_state=42)
    x_train_pca = pca.fit_transform(x_train_scaled)
    x_test_pca = pca.transform(x_test_scaled)
    return x_train_pca, x_test_pca


def evaluate_pca_lda_rbf_svm(
    x_train_pca: np.ndarray,
    y_train: np.ndarray,
    x_test_pca: np.ndarray,
    y_test: np.ndarray,
    component_count: int,
) -> dict[str, float]:
    x_train_selected = x_train_pca[:, :component_count]
    x_test_selected = x_test_pca[:, :component_count]

    model = Pipeline(
        [
            ("lda", LinearDiscriminantAnalysis(n_components=5)),
            (
                "rbf_svm",
                SVC(
                    kernel="rbf",
                    C=1,
                    gamma=0.1,
                    decision_function_shape="ovr",
                    random_state=42,
                ),
            ),
        ]
    )

    start_train = time.perf_counter()
    model.fit(x_train_selected, y_train)
    train_time = time.perf_counter() - start_train

    start_test = time.perf_counter()
    y_pred = model.predict(x_test_selected)
    test_time = time.perf_counter() - start_test

    return {
        "PCA_components": component_count,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1-score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "Train_time_seconds": train_time,
        "Test_time_seconds": test_time,
    }


def save_results(results: list[dict[str, float]], output_path: Path) -> None:
    fieldnames = [
        "PCA_components",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "Train_time_seconds",
        "Test_time_seconds",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def print_results(results: list[dict[str, float]]) -> None:
    print("PCA + LDA + RBF-SVM test results")
    print("PCA_components, Accuracy, Precision, Recall, F1-score")
    for row in results:
        print(
            f"{int(row['PCA_components'])}, "
            f"{row['Accuracy']:.6f}, "
            f"{row['Precision']:.6f}, "
            f"{row['Recall']:.6f}, "
            f"{row['F1-score']:.6f}"
        )


def main() -> None:
    x_train, y_train, x_test, y_test = load_uci_har_data(DATASET_DIR)
    x_train_pca, x_test_pca = build_pca_features(x_train, x_test)

    results = [
        evaluate_pca_lda_rbf_svm(
            x_train_pca,
            y_train,
            x_test_pca,
            y_test,
            component_count,
        )
        for component_count in PCA_COMPONENTS
    ]

    save_results(results, RESULT_CSV)
    print_results(results)
    print(f"Result CSV saved to: {RESULT_CSV}")


if __name__ == "__main__":
    main()
