"""UCI Banknote Authentication veri setinde standart SVM ve DEA-SVM modellerini karşılaştırır."""

import csv
import json
from pathlib import Path
from typing import cast

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.svm import SVC

from breast_cancer_test import (
    SCORE_LABELS,
    MetricValue,
    evaluate_model,
    make_pipeline,
    optimize_svm,
)


CLASS_NAMES = ("Gerçek banknot", "Sahte banknot")
FEATURE_NAMES = ("variance", "skewness", "curtosis", "entropy")


def save_plots(
    output_dir: Path,
    class_counts: NDArray[np.int_],
    baseline: dict[str, MetricValue],
    optimized: dict[str, MetricValue],
    history: dict[str, list[float]],
) -> None:
    """Sınıf dağılımı, karışıklık, yakınsama ve karşılaştırma grafiklerini kaydeder."""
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

        for filename, model_name, metrics in (
            ("baseline_confusion_matrix.png", "Standart SVM", baseline),
            ("optimized_confusion_matrix.png", "DEA-SVM", optimized),
        ):
            figure = Figure(figsize=(7, 5), layout="constrained")
            FigureCanvasAgg(figure)
            axes = figure.subplots()
            ConfusionMatrixDisplay(
                np.asarray(metrics["confusion_matrix"]), display_labels=CLASS_NAMES
            ).plot(ax=axes, cmap="Blues", colorbar=False, values_format="d")
            axes.set(
                title=f"{model_name} Test Karışıklık Matrisi",
                xlabel="Tahmin edilen sınıf",
                ylabel="Gerçek sınıf",
            )
            figure.savefig(output_dir / filename, dpi=300)

        for logarithmic, filename in (
            (False, "dea_convergence.png"),
            (True, "dea_convergence_log.png"),
        ):
            figure = Figure(figsize=(8, 5), layout="constrained")
            FigureCanvasAgg(figure)
            axes = figure.subplots()
            axes.plot(history["best_fitness"], label="En iyi fitness")
            axes.plot(history["mean_fitness"], label="Ortalama fitness", linestyle="--")
            title = "DEA Yakınsaması"
            if logarithmic:
                if not any(history["mean_fitness"]):
                    axes.set_ylim(0.1, 1.0)
                    axes.text(
                        0.5, 0.5, "Tüm fitness değerleri sıfır.",
                        transform=axes.transAxes, ha="center",
                    )
                axes.set_yscale("log", nonpositive="mask")
                title = "DEA Yakınsaması (Logaritmik Ölçek)"
                axes.text(
                    0.02, 0.02, "Logaritmik ölçekte sıfır değerler maskelenir.",
                    transform=axes.transAxes, fontsize=9,
                )
            axes.set(title=title, xlabel="İterasyon", ylabel="Fitness (1 − ortalama F1)")
            axes.grid(True, alpha=0.3)
            axes.legend()
            figure.savefig(output_dir / filename, dpi=300)

        figure = Figure(figsize=(9, 5), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        positions = np.arange(len(SCORE_LABELS))
        for offset, name, metrics in (
            (-0.18, "Standart SVM", baseline),
            (0.18, "DEA-SVM", optimized),
        ):
            bars = axes.bar(
                positions + offset, [metrics[key] for key in SCORE_LABELS],
                width=0.36, label=name,
            )
            axes.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
        axes.set_xticks(positions, list(SCORE_LABELS.values()))
        axes.set(title="Standart SVM ve DEA-SVM Performansı", ylabel="Skor", ylim=(0, 1.16))
        axes.legend(loc="lower right")
        figure.savefig(output_dir / "comparison.png", dpi=300)


def main() -> None:
    """Veriyi inceler, SVM deneyini çalıştırır ve ölçülen sonuçları kaydeder."""
    random_state = 42
    test_size = 0.2
    root = Path(__file__).resolve().parent
    data_path = root / "datasets" / "banknote" / "data_banknote_authentication.txt"
    data = np.genfromtxt(data_path, delimiter=",", dtype=np.float64, encoding="utf-8")
    if data.shape != (1372, len(FEATURE_NAMES) + 1):
        raise ValueError(f"Beklenmeyen UCI veri boyutu: {data.shape}")
    features, labels = data[:, :-1], data[:, -1]
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Kaynak sınıf etiketleri yalnızca 0 ve 1 olmalıdır.")
    target = labels.astype(int)
    class_counts = np.bincount(target, minlength=len(CLASS_NAMES))
    missing_by_feature = np.isnan(features).sum(axis=0)
    if not np.isfinite(features).all():
        raise ValueError("UCI özelliklerinde eksik veya sonlu olmayan değer bulundu.")

    dataset_summary = {
        "dataset": "Banknote Authentication",
        "creator": "Volker Lohweg (2012)",
        "source": "https://archive.ics.uci.edu/dataset/267/banknote+authentication",
        "source_file": (
            "https://archive.ics.uci.edu/ml/machine-learning-databases/"
            "00267/data_banknote_authentication.txt"
        ),
        "doi": "10.24432/C55P57",
        "license": "CC BY 4.0",
        "label_mapping_source": (
            "https://jamesmccaffreyblog.com/2020/08/18/"
            "in-the-banknote-authentication-dataset-class-0-is-genuine-authentic/"
        ),
        "sample_count": int(features.shape[0]),
        "feature_count": int(features.shape[1]),
        "feature_names": list(FEATURE_NAMES),
        "missing_value_count": int(missing_by_feature.sum()),
        "missing_values_by_feature": dict(zip(FEATURE_NAMES, missing_by_feature.tolist(), strict=True)),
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
    model = make_pipeline(SVC())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1", error_score="raise")
    baseline = evaluate_model(
        model, x_train, x_test, y_train, y_test, cv_scores,
        random_state=random_state, test_size=test_size, optimization_seconds=0.0,
    )
    print(f"Standart SVM test F1: {baseline['f1_score']:.6f}", flush=True)
    parameters, history, dea_summary = optimize_svm(x_train, y_train, cv)
    optimized_model = make_pipeline(SVC(**parameters))
    optimized_scores = cross_val_score(
        optimized_model, x_train, y_train, cv=cv, scoring="f1", error_score="raise"
    )
    optimized = evaluate_model(
        optimized_model, x_train, x_test, y_train, y_test, optimized_scores,
        random_state=random_state, test_size=test_size,
        optimization_seconds=cast(float, dea_summary["optimization_seconds"]),
    )

    output_dir = root / "results" / "banknote"
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in (
        ("dataset_summary.json", dataset_summary),
        ("baseline_metrics.json", baseline),
        ("optimized_metrics.json", optimized),
        ("best_hyperparameters.json", parameters),
        ("dea_summary.json", dea_summary),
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

    with (output_dir / "dea_convergence.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("iteration", "best_fitness", "mean_fitness"))
        writer.writerows(
            (iteration, best, mean)
            for iteration, (best, mean) in enumerate(
                zip(history["best_fitness"], history["mean_fitness"], strict=True)
            )
        )

    compared = {
        **SCORE_LABELS,
        "cv_f1_std": "ÇD F1 standart sapması",
        "training_seconds": "Eğitim süresi (s)",
        "optimization_seconds": "Optimizasyon süresi (s)",
        "confusion_matrix": "Karışıklık matrisi (sınıf sırası 0, 1)",
    }
    with (output_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("metric", "baseline_svm", "dea_svm"))
        writer.writerows((name, baseline[name], optimized[name]) for name in compared)

    save_plots(output_dir, class_counts, baseline, optimized, history)

    print(f"En iyi hiperparametreler: {parameters}")
    print(f"Veri ayrımı: {len(y_train)} eğitim, {len(y_test)} test örneği")
    print(f"{'Metrik':<48} {'Standart SVM':>18} {'DEA-SVM':>18}")
    for name, label in compared.items():
        values = [
            f"{value:.6f}" if isinstance(value, float) else str(value)
            for value in (baseline[name], optimized[name])
        ]
        print(f"{label:<48} {values[0]:>18} {values[1]:>18}")
    print(f"Çıktı dizini: {output_dir}")


if __name__ == "__main__":
    main()
