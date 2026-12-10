"""Breast Cancer Wisconsin Diagnostic veri setinde varsayılan SVM modelini değerlendirir."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CLASS_NAMES = ("İyi huylu", "Kötü huylu")


def save_plots(
    output_dir: Path, class_counts: NDArray[np.int_], matrix: NDArray[np.int_]
) -> None:
    """Sınıf dağılımını ve test karışıklık matrisini 300 DPI ile kaydeder."""
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        font_family = "Times New Roman"
    except ValueError:
        font_family = "DejaVu Serif"

    with rc_context({"font.family": font_family}):
        figure = Figure(figsize=(7, 5), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        bars = axes.bar(CLASS_NAMES, class_counts, color=["#37698a", "#a34f58"])
        axes.bar_label(bars, padding=4)
        axes.margins(y=0.15)
        axes.set(title="Veri Setinde Sınıf Dağılımı", xlabel="Sınıf", ylabel="Örnek sayısı")
        figure.savefig(output_dir / "class_distribution.png", dpi=300)

        figure = Figure(figsize=(7, 5), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
            ax=axes, cmap="Blues", colorbar=False, values_format="d"
        )
        axes.set(
            title="Varsayılan SVM Test Karışıklık Matrisi",
            xlabel="Tahmin edilen sınıf",
            ylabel="Gerçek sınıf",
        )
        figure.savefig(output_dir / "baseline_confusion_matrix.png", dpi=300)


def main() -> None:
    """Veriyi inceler, SVM deneyini çalıştırır ve ölçülen sonuçları kaydeder."""
    random_state = 42
    test_size = 0.2
    dataset = load_breast_cancer()
    features = dataset.data
    # Kaynak veri setinde kötü huylu sınıfın etiketi 0'dır.
    target = (dataset.target == 0).astype(int)
    class_counts = np.bincount(target, minlength=len(CLASS_NAMES))
    missing_by_feature = np.isnan(features).sum(axis=0)
    dataset_summary = {
        "dataset": "Breast Cancer Wisconsin Diagnostic",
        "sample_count": int(features.shape[0]),
        "feature_count": int(features.shape[1]),
        "feature_names": dataset.feature_names.tolist(),
        "missing_value_count": int(missing_by_feature.sum()),
        "missing_values_by_feature": dict(
            zip(dataset.feature_names.tolist(), missing_by_feature.tolist(), strict=True)
        ),
        "class_distribution": [
            {"label": label, "name": name, "count": int(count)}
            for label, (name, count) in enumerate(zip(CLASS_NAMES, class_counts, strict=True))
        ],
    }
    print(f"Veri boyutu: {features.shape[0]} örnek, {features.shape[1]} özellik")
    print("Özellikler: " + ", ".join(dataset_summary["feature_names"]))
    print(f"Eksik değer sayısı: {dataset_summary['missing_value_count']}")
    for entry in dataset_summary["class_distribution"]:
        print(f"{entry['name']} ({entry['label']}): {entry['count']} örnek")

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=random_state, stratify=target
    )
    model = Pipeline([("scaler", StandardScaler()), ("svc", SVC())])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1")

    start = perf_counter()
    model.fit(x_train, y_train)
    training_seconds = perf_counter() - start
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    metrics = {
        "random_state": random_state,
        "test_size": test_size,
        "train_sample_count": len(y_train),
        "test_sample_count": len(y_test),
        "positive_label": 1,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions)),
        "recall": float(recall_score(y_test, predictions)),
        "f1_score": float(f1_score(y_test, predictions)),
        "specificity": float(recall_score(y_test, predictions, pos_label=0)),
        "confusion_matrix_labels": [0, 1],
        "confusion_matrix": matrix.tolist(),
        "training_seconds": training_seconds,
        "cv_f1_mean": float(cv_scores.mean()),
        "cv_f1_std": float(cv_scores.std(ddof=0)),
    }

    output_dir = Path(__file__).resolve().parent / "results" / "breast_cancer"
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in (
        ("dataset_summary.json", dataset_summary),
        ("baseline_metrics.json", metrics),
    ):
        with (output_dir / filename).open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")

    with (output_dir / "baseline_cv_results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(("fold", "f1_score"))
        writer.writerows(enumerate(cv_scores.tolist(), start=1))

    save_plots(output_dir, class_counts, matrix)

    print(f"Veri ayrımı: {len(y_train)} eğitim, {len(y_test)} test örneği")
    for name, label in (
        ("accuracy", "Doğruluk"),
        ("precision", "Kesinlik"),
        ("recall", "Duyarlılık"),
        ("f1_score", "F1 skoru"),
        ("specificity", "Özgüllük"),
        ("cv_f1_mean", "Çapraz doğrulama F1 ortalaması"),
        ("cv_f1_std", "Çapraz doğrulama F1 standart sapması"),
    ):
        print(f"{label}: {metrics[name]:.6f}")
    print(f"Karışıklık matrisi (satır gerçek, sütun tahmin, sınıf sırası 0 ve 1):\n{matrix}")
    print(f"Eğitim süresi: {training_seconds:.6f} saniye")
    print(f"Çıktı dizini: {output_dir}")


if __name__ == "__main__":
    main()
