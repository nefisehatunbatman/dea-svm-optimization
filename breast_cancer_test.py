"""Breast Cancer Wisconsin Diagnostic veri setinde SVM ve DEA-SVM modellerini karşılaştırır."""

import csv
import json
from pathlib import Path
from time import perf_counter
from typing import TypedDict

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

from dea import DiferansiyelEvrim


CLASS_NAMES = ("İyi huylu", "Kötü huylu")
KERNELS = ("linear", "rbf", "poly", "sigmoid")
SCORE_LABELS = {
    "accuracy": "Doğruluk",
    "precision": "Kesinlik",
    "recall": "Duyarlılık",
    "f1_score": "Test F1",
    "specificity": "Özgüllük",
    "cv_f1_mean": "ÇD F1 ortalaması",
}
MetricValue = float | int | list[int] | list[list[int]]


class SVCParameters(TypedDict):
    """DEA bireyinden çözümlenen SVC parametreleri."""

    C: float
    gamma: float
    kernel: str
    class_weight: dict[int, float]
    degree: int
    coef0: float


def decode_individual(individual: NDArray[np.float64]) -> SVCParameters:
    """Dört boyutlu DEA bireyini SVC parametrelerine dönüştürür."""
    return {
        "C": 10.0 ** float(individual[0]),
        "gamma": 10.0 ** float(individual[1]),
        "kernel": KERNELS[min(int(individual[2]), len(KERNELS) - 1)],
        "class_weight": {0: 1.0, 1: float(individual[3])},
        "degree": 3,
        "coef0": 0.0,
    }


def make_pipeline(svc: SVC) -> Pipeline:
    """Ölçekleyiciyi ve sınıflandırıcıyı aynı işlem hattında birleştirir."""
    return Pipeline([("scaler", StandardScaler()), ("svc", svc)])


def optimize_svm(
    x_train: NDArray[np.float64], y_train: NDArray[np.int_], cv: StratifiedKFold
) -> tuple[SVCParameters, dict[str, list[float]], dict[str, object]]:
    """Yalnızca eğitim katlarındaki F1 skoruyla SVC parametrelerini arar."""
    calls = 0

    def objective(individual: NDArray[np.float64]) -> float:
        """Adayın beş katlı ortalama F1 skorundan minimizasyon kaybını hesaplar."""
        nonlocal calls
        model = make_pipeline(SVC(**decode_individual(individual)))
        scores = cross_val_score(
            model, x_train, y_train, cv=cv, scoring="f1", error_score="raise"
        )
        calls += 1
        if calls % optimizer.population_size == 0:
            iteration = calls // optimizer.population_size - 1
            if iteration % 10 == 0:
                print(
                    f"DEA ilerlemesi: {iteration}/{optimizer.max_iterations} iterasyon "
                    f"({calls} değerlendirme)",
                    flush=True,
                )
        return 1.0 - float(scores.mean())

    optimizer = DiferansiyelEvrim(
        objective_function=objective,
        bounds=[(-2.0, 3.0), (-4.0, 1.0), (0.0, 4.0), (0.5, 5.0)],
        population_size=30,
        mutation_factor=0.8,
        crossover_rate=0.9,
        max_iterations=100,
        random_seed=42,
    )
    start = perf_counter()
    individual, fitness, history, evaluations = optimizer.optimize()
    elapsed = perf_counter() - start
    summary = {
        "dimension": optimizer.dimension,
        "bounds": optimizer.bounds.tolist(),
        "population_size": optimizer.population_size,
        "mutation_factor": optimizer.mutation_factor,
        "crossover_rate": optimizer.crossover_rate,
        "random_seed": optimizer.random_seed,
        "iterations": len(history["best_fitness"]) - 1,
        "function_evaluations": evaluations,
        "initial_fitness": history["best_fitness"][0],
        "best_fitness": fitness,
        "best_cv_f1_mean": 1.0 - fitness,
        "best_individual": individual.tolist(),
        "optimization_seconds": elapsed,
        "log_zero_handling": "Sıfır fitness logaritmik grafikte maskelenir; CSV değeri korunur.",
    }
    return decode_individual(individual), history, summary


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


def evaluate_model(
    model: Pipeline,
    x_train: NDArray[np.float64],
    x_test: NDArray[np.float64],
    y_train: NDArray[np.int_],
    y_test: NDArray[np.int_],
    cv_scores: NDArray[np.float64],
    *,
    random_state: int,
    test_size: float,
    optimization_seconds: float,
) -> dict[str, MetricValue]:
    """Tüm eğitim verisinde modeli eğitir ve bağımsız test ölçümlerini döndürür."""
    start = perf_counter()
    model.fit(x_train, y_train)
    training_seconds = perf_counter() - start
    predictions = model.predict(x_test)
    return {
        "random_state": random_state,
        "test_size": test_size,
        "train_sample_count": len(y_train),
        "test_sample_count": len(y_test),
        "positive_label": 1,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions)),
        "f1_score": float(f1_score(y_test, predictions)),
        "specificity": float(recall_score(y_test, predictions, pos_label=0)),
        "confusion_matrix_labels": [0, 1],
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "training_seconds": training_seconds,
        "optimization_seconds": optimization_seconds,
        "cv_f1_mean": float(cv_scores.mean()),
        "cv_f1_std": float(cv_scores.std(ddof=0)),
    }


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
    model = make_pipeline(SVC())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1", error_score="raise")
    parameters, history, dea_summary = optimize_svm(x_train, y_train, cv)
    optimized_model = make_pipeline(SVC(**parameters))
    optimized_scores = cross_val_score(
        optimized_model, x_train, y_train, cv=cv, scoring="f1", error_score="raise"
    )
    baseline = evaluate_model(
        model, x_train, x_test, y_train, y_test, cv_scores,
        random_state=random_state, test_size=test_size, optimization_seconds=0.0,
    )
    optimized = evaluate_model(
        optimized_model, x_train, x_test, y_train, y_test, optimized_scores,
        random_state=random_state, test_size=test_size,
        optimization_seconds=dea_summary["optimization_seconds"],
    )

    output_dir = Path(__file__).resolve().parent / "results" / "breast_cancer"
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
