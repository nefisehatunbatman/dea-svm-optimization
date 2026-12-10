"""İki veri setinde örnek adayı ve DEA başlangıç popülasyonunu değerlendirir."""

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
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.svm import SVC

from breast_cancer_test import SVCParameters, decode_individual, make_pipeline
from dea import DiferansiyelEvrim


BOUNDS = [(-2.0, 3.0), (-4.0, 1.0), (0.0, 4.0), (0.5, 5.0)]
CANDIDATE = np.array([-1.0, -2.0, 1.5, 2.5])
VECTOR_COLUMNS = ("log10_C", "log10_gamma", "kernel_code", "positive_class_weight")
DISTANCE_NOTE = (
    "Gower tipi uzaklık çözüm temsilindeki farklılığı ölçer ve popülasyon "
    "çeşitliliğini incelemek için kullanılır. Linear kernel için gamma SVM "
    "davranışını etkilemez, ancak temsil uzaklığına katkı verir. "
    "Uzaklık matrisi amaç fonksiyonuna girmez."
)


def distance_matrix(
    population: NDArray[np.float64], kernels: list[str]
) -> NDArray[np.float64]:
    """Üç ölçeklenmiş sayısal değişkeni ve kernel kategorisini karşılaştırır."""
    numerical_indices = [0, 1, 3]
    lower, upper = np.asarray(BOUNDS)[numerical_indices].T
    normalized = (population[:, numerical_indices] - lower) / (upper - lower)
    numerical = np.abs(normalized[:, None, :] - normalized[None, :, :]).sum(axis=2)
    categories = np.asarray(kernels)
    matrix = (numerical + (categories[:, None] != categories[None, :])) / 4
    if (
        matrix.shape != (30, 30)
        or not np.array_equal(matrix, matrix.T)
        or np.any(matrix.diagonal() != 0)
        or not np.all((0 <= matrix) & (matrix <= 1))
    ):
        raise ValueError("Uzaklık matrisi boyut, simetri, köşegen veya aralık denetimini geçemedi.")
    return matrix


def save_plots(
    output_dir: Path,
    dataset_name: str,
    matrix: NDArray[np.float64],
    fitness: NDArray[np.float64],
    fold_scores: NDArray[np.float64],
) -> None:
    """Uzaklık, popülasyon fitness ve kat skorlarını 300 DPI ile kaydeder."""
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        font = "Times New Roman"
    except ValueError:
        font = "DejaVu Serif"

    with rc_context({"font.family": font}):
        figure = Figure(figsize=(7, 6), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        ticks = np.arange(0, len(matrix), 3)
        heatmap = axes.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
        axes.set_xticks(ticks, ticks + 1)
        axes.set_yticks(ticks, ticks + 1)
        axes.set(title=f"{dataset_name} — Uzaklık Matrisi",
                 xlabel="Birey numarası", ylabel="Birey numarası")
        figure.colorbar(heatmap, ax=axes, label="Gower tipi uzaklık")
        figure.savefig(output_dir / "distance_matrix.png", dpi=300)

        for filename, title, xlabel, ylabel, values in (
            ("population_fitness.png", "Başlangıç Popülasyonu", "Birey numarası",
             "Fitness (1 − ortalama F1)", fitness),
            ("candidate_cv_scores.png", "Adayın Çapraz Doğrulama Skorları", "Kat",
             "F1 skoru", fold_scores),
        ):
            figure = Figure(figsize=(8, 4.5), layout="constrained")
            FigureCanvasAgg(figure)
            axes = figure.subplots()
            positions = np.arange(1, len(values) + 1)
            bars = axes.bar(positions, values)
            axes.set_xticks(positions)
            axes.set(title=f"{dataset_name} — {title}", xlabel=xlabel, ylabel=ylabel)
            axes.set_ylim(0, 1.1)
            if len(values) == 5:
                axes.bar_label(bars, fmt="%.4f", padding=3)
            figure.savefig(output_dir / filename, dpi=300)


def run_experiment(
    name: str, features: NDArray[np.float64], target: NDArray[np.int_], output_dir: Path
) -> None:
    """Adayı beş kez ölçer ve başlangıç popülasyonunu bir kez değerlendirir."""
    x_train, _, y_train, _ = train_test_split(
        features, target, test_size=0.2, stratify=target, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    parameters: SVCParameters
    scores: NDArray[np.float64]
    mean_f1: float

    def objective(individual: NDArray[np.float64]) -> float:
        """SVC parametrelerini çözümler ve eğitim katlarından fitness döndürür."""
        nonlocal parameters, scores, mean_f1
        parameters = decode_individual(individual)
        model = make_pipeline(SVC(**parameters))
        scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1", error_score="raise")
        mean_f1 = float(scores.mean())
        return 1.0 - mean_f1

    timings = []
    for _ in range(5):
        start = perf_counter()
        candidate_fitness = objective(CANDIDATE)
        timings.append(perf_counter() - start)

    fold_scores = scores
    timing_statistics = {
        "first": timings[0],
        "each_run": timings,
        "mean": float(np.mean(timings)),
        "min": min(timings),
        "max": max(timings),
        "std": float(np.std(timings)),
    }
    candidate_summary = {
        "dataset": name,
        "train_sample_count": len(y_train),
        "test_sample_count": len(target) - len(y_train),
        "raw_vector": CANDIDATE.tolist(),
        "vector_columns": VECTOR_COLUMNS,
        "bounds": BOUNDS,
        "hyperparameters": parameters,
        "cv_f1_scores": fold_scores.tolist(),
        "cv_f1_mean": mean_f1,
        "cv_f1_std": float(fold_scores.std()),
        "fitness": candidate_fitness,
        "timing_seconds": timing_statistics,
        "timing_milliseconds": {
            key: [value * 1000 for value in data] if isinstance(data, list) else data * 1000
            for key, data in timing_statistics.items()
        },
    }

    population_records = []
    kernels = []

    def population_objective(individual: NDArray[np.float64]) -> float:
        """Amaç fonksiyonunu ölçer ve bireyin değerlendirmesini kaydeder."""
        start = perf_counter()
        fitness = objective(individual)
        elapsed = perf_counter() - start
        kernels.append(parameters["kernel"])
        population_records.append((
            len(population_records) + 1, *individual.tolist(), parameters["C"],
            parameters["gamma"], parameters["kernel"], parameters["class_weight"][0],
            parameters["class_weight"][1], mean_f1, fitness, elapsed, elapsed * 1000,
        ))
        return fitness

    dea = DiferansiyelEvrim(population_objective, BOUNDS, population_size=30, random_seed=42)
    population = dea.initialize_population()
    fitness = dea.evaluate_population()
    matrix = distance_matrix(population, kernels)
    pairwise = matrix[np.triu_indices(len(population), k=1)]
    best = int(np.argmin(fitness))
    worst = int(np.argmax(fitness))
    population_summary = {
        "population_size": len(population),
        "random_seed": dea.random_seed,
        "function_evaluations": dea.function_evaluations,
        "best": {"individual": best + 1, "fitness": float(fitness[best]),
                 "cv_f1_mean": population_records[best][-4]},
        "worst": {"individual": worst + 1, "fitness": float(fitness[worst]),
                  "cv_f1_mean": population_records[worst][-4]},
        "mean_fitness": float(fitness.mean()),
        "mean_cv_f1": float(np.mean([record[-4] for record in population_records])),
        "distance_matrix": {
            "shape": list(matrix.shape),
            "symmetric": True,
            "zero_diagonal": True,
            "within_unit_interval": True,
            "pair_count": len(pairwise),
            "pairwise_min": float(pairwise.min()),
            "pairwise_max": float(pairwise.max()),
            "pairwise_mean": float(pairwise.mean()),
            "note": DISTANCE_NOTE,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in (
        ("candidate_summary.json", candidate_summary),
        ("population_summary.json", population_summary),
    ):
        with (output_dir / filename).open("w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")

    individual_ids = range(1, len(population) + 1)
    for filename, header, rows in (
        ("candidate_cv_results.csv", ("fold", "f1_score"), enumerate(fold_scores.tolist(), 1)),
        ("candidate_evaluation_times.csv", ("run", "seconds", "milliseconds"),
         ((i, value, value * 1000) for i, value in enumerate(timings, 1))),
        ("initial_population.csv",
         ("individual", *VECTOR_COLUMNS, "C", "gamma", "kernel", "class_weight_0",
          "class_weight_1", "cv_f1_mean", "fitness", "seconds", "milliseconds"),
         population_records),
        ("distance_matrix.csv", ("individual", *individual_ids),
         zip(individual_ids, *matrix.T, strict=True)),
    ):
        with (output_dir / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    save_plots(output_dir, name, matrix, fitness, fold_scores)
    print(f"\n{name}")
    print(json.dumps(candidate_summary, ensure_ascii=False, indent=2))
    print(json.dumps(population_summary, ensure_ascii=False, indent=2))


def main() -> None:
    """Mevcut iki veri setini yükler ve aday deneylerini çalıştırır."""
    root = Path(__file__).resolve().parent
    output_dir = root / "results" / "candidate_test"
    cancer = load_breast_cancer()
    banknotes = np.loadtxt(
        root / "datasets" / "banknote" / "data_banknote_authentication.txt", delimiter=","
    )
    run_experiment("Breast Cancer Wisconsin", cancer.data, (cancer.target == 0).astype(int),
                   output_dir / "breast_cancer")
    run_experiment("Banknote Authentication", banknotes[:, :-1], banknotes[:, -1].astype(int),
                   output_dir / "banknote")


if __name__ == "__main__":
    main()
