"""DE/rand/1/bin için yapılandırma, popülasyon, fitness ve mutasyon işlemleri."""

from collections.abc import Callable, Sequence
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray


class DiferansiyelEvrim:
    """Minimizasyon için genel amaçlı Diferansiyel Evrim sınıfı.

    Küçük fitness değerleri daha iyi çözümleri temsil eder. Bu aşamada
    popülasyon oluşturma, fitness hesaplama ve DE/rand/1 mutasyonu desteklenir.
    Çaprazlama, seçim ve ana optimizasyon döngüsü henüz uygulanmamıştır.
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
            fitness = self.objective_function(individual.copy())
            if isinstance(fitness, (bool, np.bool_)) or not isinstance(fitness, Real):
                raise TypeError(
                    f"{index}. bireyin fitness değeri tek bir gerçek sayı olmalıdır."
                )
            fitness_values[index] = fitness
            if not np.isfinite(fitness_values[index]):
                raise ValueError(f"{index}. bireyin fitness değeri sonlu olmalıdır.")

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
