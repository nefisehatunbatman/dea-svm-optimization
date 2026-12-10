"""Üç SVM adayını iki veri setinde haftalık ara değerlendirme için inceler."""

import csv
import json
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.svm import SVC

from breast_cancer_test import SVCParameters, decode_individual, make_pipeline
from candidate_test import BOUNDS, VECTOR_COLUMNS


CANDIDATES = {
    "A": np.array([-1.0, -2.0, 1.5, 2.5]),
    "B": np.array([0.0, -2.0, 1.5, 1.0]),
    "C": np.array([-1.0, -1.0, 2.5, 2.5]),
}


class Evaluation(NamedTuple):
    """Bir amaç fonksiyonu çağrısındaki hiperparametreler ve ölçülen skorlar."""

    parameters: SVCParameters
    fold_scores: list[float]
    mean_f1: float
    fitness: float


def objective(
    vector: NDArray[np.float64],
    x_train: NDArray[np.float64],
    y_train: NDArray[np.int_],
    cv: StratifiedKFold,
) -> Evaluation:
    """Adayı çözümler ve eğitim katlarından fitness değerini hesaplar."""
    parameters = decode_individual(vector)
    model = make_pipeline(SVC(**parameters))
    scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1", error_score="raise")
    mean_f1 = float(scores.mean())
    return Evaluation(parameters, scores.tolist(), mean_f1, 1.0 - mean_f1)


def evaluate_dataset(
    features: NDArray[np.float64], target: NDArray[np.int_]
) -> list[dict[str, object]]:
    """Her aday için beş bağımsız amaç fonksiyonu çağrısının süresini ölçer."""
    x_train, _, y_train, _ = train_test_split(
        features, target, test_size=0.2, stratify=target, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, vector in CANDIDATES.items():
        times = []
        for _ in range(5):
            start = perf_counter()
            evaluation = objective(vector, x_train, y_train, cv)
            times.append(perf_counter() - start)

        parameters = evaluation.parameters
        mean_seconds = float(np.mean(times))
        rows.append({
            "candidate": name,
            **dict(zip(VECTOR_COLUMNS, vector.tolist(), strict=True)),
            "C": parameters["C"],
            "gamma": parameters["gamma"],
            "kernel": parameters["kernel"],
            "class_weight_0": parameters["class_weight"][0],
            "class_weight_1": parameters["class_weight"][1],
            "degree": parameters["degree"],
            "coef0": parameters["coef0"],
            **{f"fold_{i}_f1": score for i, score in enumerate(evaluation.fold_scores, 1)},
            "mean_f1": evaluation.mean_f1,
            "fitness": evaluation.fitness,
            **{f"run_{i}_seconds": elapsed for i, elapsed in enumerate(times, 1)},
            "mean_seconds": mean_seconds,
            "mean_milliseconds": mean_seconds * 1000,
        })
    return rows


def gower_distances() -> tuple[NDArray[np.float64], dict[str, object]]:
    """Üç sayısal farkla kernel uyuşmazlığının ortalamasını alır."""
    vectors = np.stack(list(CANDIDATES.values()))
    indices = [0, 1, 3]
    lower, upper = np.asarray(BOUNDS)[indices].T
    normalized = (vectors[:, indices] - lower) / (upper - lower)
    differences = np.abs(normalized[:, None, :] - normalized[None, :, :])
    kernels = np.array([decode_individual(vector)["kernel"] for vector in vectors])
    mismatch = kernels[:, None] != kernels[None, :]
    matrix = (differences.sum(axis=2) + mismatch) / 4

    example = {
        "candidates": ["A", "C"],
        "numeric_columns": [VECTOR_COLUMNS[index] for index in indices],
        "normalized_A": normalized[0].tolist(),
        "normalized_C": normalized[2].tolist(),
        "absolute_differences": differences[0, 2].tolist(),
        "kernels": kernels[[0, 2]].tolist(),
        "kernel_difference": int(mismatch[0, 2]),
        "divisor": 4,
        "distance": float(matrix[0, 2]),
    }
    return matrix, example


def save_distance_plot(matrix: NDArray[np.float64], path: Path) -> None:
    """Adaylar arasındaki uzaklıkları Türkçe etiketli bir grafikte gösterir."""
    with rc_context({"font.family": ["Times New Roman", "DejaVu Serif"]}):
        figure = Figure(figsize=(5.5, 4.5), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        heatmap = axes.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        axes.set_xticks(range(len(CANDIDATES)), list(CANDIDATES))
        axes.set_yticks(range(len(CANDIDATES)), list(CANDIDATES))
        axes.set(title="Adaylar Arası Uzaklık Matrisi", xlabel="Aday", ylabel="Aday")
        for (i, j), value in np.ndenumerate(matrix):
            axes.text(j, i, f"{value:.4f}", ha="center", va="center")
        figure.colorbar(heatmap, ax=axes, label="Gower tipi uzaklık")
        figure.savefig(path, dpi=300)


def main() -> None:
    """İki veri setinin sonuçlarını ve ortak uzaklık matrisini kaydeder."""
    root = Path(__file__).resolve().parent
    cancer = load_breast_cancer()
    banknotes = np.loadtxt(
        root / "datasets" / "banknote" / "data_banknote_authentication.txt", delimiter=","
    )
    rows = []
    for dataset, features, labels in (
        ("Breast Cancer Wisconsin", cancer.data, (cancer.target == 0).astype(int)),
        ("Banknote Authentication", banknotes[:, :-1], banknotes[:, -1].astype(int)),
    ):
        rows.extend({"dataset": dataset, **row} for row in evaluate_dataset(features, labels))

    matrix, example = gower_distances()
    output = root / "results" / "weekly_candidate_test"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "candidate_results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "distance_matrix.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("candidate", *CANDIDATES))
        writer.writerows((name, *row) for name, row in zip(CANDIDATES, matrix, strict=True))

    summary = {
        "vector_columns": VECTOR_COLUMNS,
        "bounds": BOUNDS,
        "random_state": 42,
        "test_size": 0.2,
        "cv_folds": 5,
        "evaluations_per_candidate": 5,
        "candidate_results": rows,
        "distance_matrix": {"candidates": list(CANDIDATES), "values": matrix.tolist()},
        "distance_example": example,
    }
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2)
    (output / "summary.json").write_text(summary_text + "\n", encoding="utf-8")
    save_distance_plot(matrix, output / "distance_matrix.png")
    print(summary_text)


if __name__ == "__main__":
    main()
