"""NumPy ile sıfırdan geliştirilmiş DE/rand/1/bin minimizasyon algoritması."""

from collections.abc import Callable, Sequence
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray


class DiferansiyelEvrim:
    """Minimizasyon için genel amaçlı Diferansiyel Evrim sınıfı.

    Küçük fitness değerleri daha iyi çözümleri temsil eder. Her nesilde
    mutasyonlar neslin başlangıç popülasyonundan üretilir; popülasyon ancak
    tüm deneme bireyleri değerlendirildikten sonra güncellenir.
    """

    def __init__(
        self,
        objective_function: Callable[[NDArray[np.float64]], float],
        bounds: Sequence[tuple[float, float]] | NDArray[np.float64],
        population_size: int = 30,
        mutation_factor: float = 0.8,
        crossover_rate: float = 0.9,
        max_iterations: int = 100,
        random_seed: int = 42,
    ) -> None:
        """Parametreleri doğrular ve yerel rastgele sayı üretecini hazırlar.

        Args:
            objective_function: Bir bireyi alıp amaç değerini döndüren fonksiyon.
            bounds: Her değişken için sonlu (alt sınır, üst sınır) çifti.
                Alt sınır üst sınırdan küçük olmalıdır.
            population_size: En az 4 olan birey sayısı. DE/rand/1 için hedef
                birey dışında üç farklı birey gereklidir.
            mutation_factor: (0, 2] aralığındaki mutasyon ölçek faktörü F.
            crossover_rate: [0, 1] aralığındaki çaprazlama oranı CR.
            max_iterations: Pozitif tamsayı maksimum iterasyon sayısı.
            random_seed: Negatif olmayan tamsayı rastgelelik tohumu.

        Raises:
            TypeError: Amaç fonksiyonu çağrılabilir değilse veya bir skaler
                parametrenin türü uygun değilse.
            ValueError: Sınırlar geçersizse veya parametre aralık dışındaysa.
        """
        if not callable(objective_function):
            raise TypeError("objective_function çağrılabilir olmalıdır.")

        for name, value, minimum in (
            ("population_size", population_size, 4),
            ("max_iterations", max_iterations, 1),
            ("random_seed", random_seed, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} bir tamsayı olmalıdır.")
            if value < minimum:
                raise ValueError(f"{name} en az {minimum} olmalıdır.")

        for name, value in (
            ("mutation_factor", mutation_factor),
            ("crossover_rate", crossover_rate),
        ):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} gerçek sayı olmalıdır.")
            if not np.isfinite(value):
                raise ValueError(f"{name} sonlu olmalıdır.")

        if not 0 < mutation_factor <= 2:
            raise ValueError("mutation_factor (0, 2] aralığında olmalıdır.")
        if not 0 <= crossover_rate <= 1:
            raise ValueError("crossover_rate [0, 1] aralığında olmalıdır.")

        try:
            bounds_array = np.array(bounds, dtype=np.float64, copy=True)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("bounds sayısal alt ve üst sınır çiftleri içermelidir.") from error
        if (
            bounds_array.ndim != 2
            or bounds_array.shape[0] == 0
            or bounds_array.shape[1] != 2
        ):
            raise ValueError("bounds boş olmayan (dimension, 2) boyutunda olmalıdır.")
        if not np.all(np.isfinite(bounds_array)):
            raise ValueError("Tüm sınırlar sonlu olmalıdır.")
        if np.any(bounds_array[:, 0] >= bounds_array[:, 1]):
            raise ValueError("Her alt sınır ilgili üst sınırdan küçük olmalıdır.")

        self.objective_function = objective_function
        self.bounds = bounds_array
        self.dimension = bounds_array.shape[0]
        self.population_size = int(population_size)
        self.mutation_factor = float(mutation_factor)
        self.crossover_rate = float(crossover_rate)
        self.max_iterations = int(max_iterations)
        self.random_seed = int(random_seed)
        self.rng = np.random.default_rng(self.random_seed)
        self.population: NDArray[np.float64] | None = None
        self.function_evaluations: int = 0

    def initialize_population(self) -> NDArray[np.float64]:
        """Uniform dağılımla başlangıç popülasyonunu üretir, saklar ve döndürür.

        Her değişken kendi alt ve üst sınırları arasında örneklenir. Dönen
        NumPy dizisinin boyutu (population_size, dimension) olur. Aynı tohumla
        oluşturulan ayrı nesneler aynı çağrı sırasıyla aynı sonuçları üretir.
        Tekrar çağrıldığında üretecin mevcut durumundan yeni popülasyon üretilir.
        """
        self.population = self.rng.uniform(
            low=self.bounds[:, 0],
            high=self.bounds[:, 1],
            size=(self.population_size, self.dimension),
        )
        return self.population

    def _evaluate_individual(self, individual: NDArray[np.float64]) -> float:
        """Amaç fonksiyonunu çağırır, çağrıyı sayar ve sonlu fitness döndürür.

        Amaç fonksiyonuna bir kopya verilir. Başarısız değerlendirme girişimleri
        de sayılır. Gerçek sayı olmayan sonuçlarda TypeError, NaN veya sonsuz
        sonuçlarda ValueError oluşur.
        """
        self.function_evaluations += 1
        fitness = self.objective_function(individual.copy())
        if isinstance(fitness, (bool, np.bool_)) or not isinstance(fitness, Real):
            raise TypeError("Fitness değeri tek bir gerçek sayı olmalıdır.")
        fitness = float(fitness)
        if not np.isfinite(fitness):
            raise ValueError("Fitness değeri sonlu olmalıdır.")
        return fitness

    def evaluate_population(self) -> NDArray[np.float64]:
        """Her bireyin amaç değerini hesaplayıp tek boyutlu dizi döndürür.

        Minimizasyon kullanılır: değerler işaretleri değiştirilmeden döndürülür
        ve daha küçük değer daha iyidir. Bireyler amaç fonksiyonuna kopyalanarak
        verilir; fonksiyonun popülasyonu yanlışlıkla değiştirmesi önlenir.

        Returns:
            (population_size,) boyutunda, sonlu fitness değerleri dizisi.

        Raises:
            RuntimeError: Başlangıç popülasyonu henüz oluşturulmamışsa.
            TypeError: Amaç fonksiyonu tek bir gerçek sayı döndürmezse.
            ValueError: Bir fitness değeri NaN veya sonsuzsa.
        """
        if self.population is None:
            raise RuntimeError("Önce initialize_population çağrılmalıdır.")

        fitness_values = np.empty(self.population_size, dtype=np.float64)
        for index, individual in enumerate(self.population):
            fitness_values[index] = self._evaluate_individual(individual)

        return fitness_values

    def mutate(self, target_index: int) -> NDArray[np.float64]:
        """Hedef dışındaki üç farklı bireyle DE/rand/1 mutant vektörü üretir.

        mutant = x_r1 + F * (x_r2 - x_r3) formülü uygulanır. Sonuç np.clip
        ile değişken sınırlarına çekilir; mevcut popülasyon değiştirilmez.
        Rastgele seçimler sınıfın self.rng üreteci ile yapılır.

        Args:
            target_index: Hedef bireyin sıfır tabanlı popülasyon indeksi.

        Returns:
            (dimension,) boyutunda, sınırlar içindeki mutant vektör.

        Raises:
            RuntimeError: Başlangıç popülasyonu henüz oluşturulmamışsa.
            TypeError: Hedef indeksi tamsayı değilse.
            ValueError: Hedef indeksi popülasyon aralığı dışındaysa.
        """
        if self.population is None:
            raise RuntimeError("Önce initialize_population çağrılmalıdır.")
        if isinstance(target_index, bool) or not isinstance(target_index, Integral):
            raise TypeError("target_index bir tamsayı olmalıdır.")
        if not 0 <= target_index < self.population_size:
            raise ValueError("target_index popülasyon aralığı içinde olmalıdır.")

        candidate_indices = np.delete(np.arange(self.population_size), target_index)
        r1, r2, r3 = self.rng.choice(candidate_indices, size=3, replace=False)
        mutant = self.population[r1] + self.mutation_factor * (
            self.population[r2] - self.population[r3]
        )
        return np.clip(mutant, self.bounds[:, 0], self.bounds[:, 1])

    def crossover(
        self,
        target: NDArray[np.float64],
        mutant: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Binomial çaprazlama ile hedef ve mutanttan deneme vektörü oluşturur.

        Her boyutta CR olasılığıyla mutantın değeri alınır. Rastgele seçilen
        j_rand boyutu, CR sıfır olsa bile mutlaka mutanttan alınır. Girdiler
        değiştirilmez. Vektörler (dimension,) boyutunda ve sonlu olmalıdır.
        """
        if target.shape != (self.dimension,) or mutant.shape != (self.dimension,):
            raise ValueError("Vektörler (dimension,) boyutunda olmalıdır.")
        if not np.all(np.isfinite(target)) or not np.all(np.isfinite(mutant)):
            raise ValueError("Vektörlerin tüm değerleri sonlu olmalıdır.")

        j_rand = self.rng.integers(self.dimension)
        crossover_mask = self.rng.random(self.dimension) < self.crossover_rate
        crossover_mask[j_rand] = True
        return np.where(crossover_mask, mutant, target)

    def select(
        self,
        target: NDArray[np.float64],
        trial: NDArray[np.float64],
        target_fitness: float,
        trial_fitness: float,
    ) -> tuple[NDArray[np.float64], float]:
        """Minimizasyona göre birey seçer; kopyasını ve fitness değerini döndürür.

        Önceden hesaplanmış sonlu fitness değerleri kullanılır; amaç fonksiyonu
        çağrılmaz. Deneme bireyi daha düşük veya eşit fitness değerine sahipse
        seçilir. Aksi durumda hedef birey korunur. Girdiler değiştirilmez.
        """
        if not np.isfinite(target_fitness) or not np.isfinite(trial_fitness):
            raise ValueError("Seçimde kullanılan fitness değerleri sonlu olmalıdır.")
        if trial_fitness <= target_fitness:
            return trial.copy(), float(trial_fitness)
        return target.copy(), float(target_fitness)

    def optimize(
        self,
    ) -> tuple[NDArray[np.float64], float, dict[str, list[float]], int]:
        """DE/rand/1/bin ile max_iterations nesil boyunca minimizasyon yapar.

        Her çağrıda yeni popülasyon oluşturulur; değerlendirme sayacı ve geçmiş
        sıfırdan başlar. Rastgele sayı üreteci mevcut durumundan devam eder.
        Aynı tohumla oluşturulan ayrı nesneler aynı çağrı sırasıyla aynı sonucu
        üretir.

        Tüm mutasyonlar neslin başlangıç popülasyonunu kullanır. Yeni bireyler
        ayrı bir dizide tutulur ve nesil sonunda birlikte uygulanır. Hedeflerin
        fitness değerleri saklanır; yalnızca deneme bireyleri değerlendirilir.

        Returns:
            Sırasıyla en iyi bireyin kopyası, en iyi fitness, iterasyon geçmişi
            ve bu optimizasyonun amaç fonksiyonu değerlendirme sayısı.
            Geçmişte best_fitness ve mean_fitness listeleri bulunur. İndeks 0
            başlangıç popülasyonunu, indeks k tamamlanan k. iterasyonu gösterir.
            Her liste max_iterations + 1 eleman içerir. Başarıyla tamamlanan
            koşuda değerlendirme sayısı population_size * (max_iterations + 1)
            olur.
        """
        self.function_evaluations = 0
        population = self.initialize_population()
        fitness_values = self.evaluate_population()
        history: dict[str, list[float]] = {
            "best_fitness": [float(np.min(fitness_values))],
            "mean_fitness": [float(np.mean(fitness_values))],
        }

        for _ in range(self.max_iterations):
            next_population = np.empty_like(population)
            next_fitness = np.empty_like(fitness_values)

            for target_index in range(self.population_size):
                target = population[target_index]
                mutant = self.mutate(target_index)
                trial = self.crossover(target, mutant)
                trial_fitness = self._evaluate_individual(trial)
                selected, selected_fitness = self.select(
                    target, trial, float(fitness_values[target_index]), trial_fitness
                )
                next_population[target_index] = selected
                next_fitness[target_index] = selected_fitness

            self.population = next_population
            population = next_population
            fitness_values = next_fitness
            history["best_fitness"].append(float(np.min(fitness_values)))
            history["mean_fitness"].append(float(np.mean(fitness_values)))

        best_index = int(np.argmin(fitness_values))
        return (
            population[best_index].copy(),
            float(fitness_values[best_index]),
            history,
            self.function_evaluations,
        )
