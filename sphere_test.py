"""Diferansiyel Evrim algoritmasını dört boyutlu Sphere fonksiyonunda dener."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from dea import DiferansiyelEvrim


def sphere(individual: NDArray[np.float64]) -> float:
    """Bireyin değişkenlerinin kareleri toplamını döndürür."""
    return float(np.sum(np.square(individual)))


def save_plots(
    output_dir: Path, best_fitness: list[float], mean_fitness: list[float]
) -> None:
    """Yakınsamayı doğrusal ve logaritmik ölçeklerde 300 DPI ile kaydeder."""
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        font_family = "Times New Roman"
    except ValueError:
        font_family = "DejaVu Serif"

    iterations = range(len(best_fitness))
    with rc_context({"font.family": font_family}):
        for scale, filename, title in (
            ("linear", "convergence.png", "Sphere Fonksiyonunda Yakınsama"),
            ("log", "convergence_log.png", "Sphere Fonksiyonunda Logaritmik Yakınsama"),
        ):
            figure = Figure(figsize=(8, 5), layout="constrained")
            FigureCanvasAgg(figure)
            axes = figure.subplots()
            axes.plot(iterations, best_fitness, label="En iyi fitness")
            axes.plot(iterations, mean_fitness, label="Ortalama fitness", linestyle="--")
            axes.set_yscale(scale, **({"nonpositive": "mask"} if scale == "log" else {}))
            axes.set(title=title, xlabel="İterasyon", ylabel="Fitness değeri")
            axes.grid(True, alpha=0.3)
            axes.legend()
            figure.savefig(output_dir / filename, dpi=300)


def main() -> None:
    """Sphere deneyini çalıştırır, ölçümleri raporlar ve çıktıları kaydeder."""
    optimizer = DiferansiyelEvrim(
        objective_function=sphere,
        bounds=[(-5.12, 5.12)] * 4,
        population_size=30,
        mutation_factor=0.8,
        crossover_rate=0.9,
        max_iterations=100,
        random_seed=42,
    )
    start = perf_counter()
    best_individual, final_fitness, history, evaluations = optimizer.optimize()
    elapsed_seconds = perf_counter() - start

    best_fitness = history["best_fitness"]
    mean_fitness = history["mean_fitness"]
    initial_fitness = best_fitness[0]
    theoretical_minimum = 0.0
    improvement_percent = (
        100 * (initial_fitness - final_fitness) / initial_fitness
        if initial_fitness > 0
        else 0.0
    )
    iterations = len(best_fitness) - 1
    individual = best_individual.tolist()

    output_dir = Path(__file__).resolve().parent / "results" / "sphere"
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "convergence.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("iteration", "best_fitness", "mean_fitness"))
        writer.writerows(
            (iteration, best, mean)
            for iteration, (best, mean) in enumerate(zip(best_fitness, mean_fitness, strict=True))
        )

    summary = {
        "objective_function": "Sphere",
        "dimension": optimizer.dimension,
        "bounds": optimizer.bounds.tolist(),
        "population_size": optimizer.population_size,
        "mutation_factor": optimizer.mutation_factor,
        "crossover_rate": optimizer.crossover_rate,
        "random_seed": optimizer.random_seed,
        "iterations": iterations,
        "initial_fitness": initial_fitness,
        "final_fitness": final_fitness,
        "best_individual": individual,
        "theoretical_minimum": theoretical_minimum,
        "improvement_percent": improvement_percent,
        "function_evaluations": evaluations,
        "elapsed_seconds": elapsed_seconds,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
        file.write("\n")

    save_plots(output_dir, best_fitness, mean_fitness)

    print(f"Başlangıç fitness: {initial_fitness}")
    print(f"Son fitness: {final_fitness}")
    print(f"En iyi birey: {individual}")
    print(f"Teorik minimum: {theoretical_minimum}")
    print(f"İyileşme: %{improvement_percent:.10f}")
    print(f"Fonksiyon değerlendirme sayısı: {evaluations}")
    print(f"İterasyon sayısı: {iterations}")
    print(f"Optimizasyon süresi: {elapsed_seconds:.6f} saniye")
    print(f"Çıktı dizini: {output_dir}")


if __name__ == "__main__":
    main()
