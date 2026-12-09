# DEA ile SVM Hiperparametre Optimizasyonu

Bu yüksek lisans final projesinin amacı, Diferansiyel Evrim Algoritmasını
(DEA) sıfırdan geliştirerek SVM algoritmasının dört hiperparametresini
optimize etmektir: **C**, **Gamma** (`gamma`), **Kernel** (`kernel`) ve
**Class Weight** (`class_weight`). Hazır DEA optimizasyon kütüphanesi kullanılmayacaktır.

DEA öncelikle dört boyutlu Sphere test fonksiyonunda doğrulanacak, ardından
Breast Cancer Wisconsin Diagnostic ve Banknote Authentication veri setlerinde
ayrı ayrı SVM hiperparametre optimizasyonu için kullanılacaktır.

## Teknik gereksinimler

- Python 3.11 veya üzeri.
- NumPy, pandas, scikit-learn, Matplotlib ve seaborn; bağımlılıklar
  `requirements.txt` dosyasında listelenmiştir.

## Klasör yapısı

Mevcut `final_proje/` çalışma dizini, aşağıdaki `DEA-SVM/` proje kökünü temsil eder.
Ek bir iç proje klasörü oluşturulmamıştır.

```text
DEA-SVM/
├── dea.py
├── sphere_test.py
├── breast_cancer_test.py
├── banknote_test.py
├── requirements.txt
├── README.md
├── .gitignore
├── datasets/
└── results/
    ├── sphere/
    ├── breast_cancer/
    └── banknote/
```

- `dea.py`: Yeniden kullanılabilir Diferansiyel Evrim Algoritması.
- `sphere_test.py`: DEA algoritmasının dört boyutlu Sphere fonksiyonunda doğrulanması.
- `breast_cancer_test.py`: Meme kanseri veri setinde SVM hiperparametre optimizasyonu.
- `banknote_test.py`: Sahte banknot veri setinde SVM hiperparametre optimizasyonu.
- `requirements.txt`: Projenin Python kütüphane bağımlılıkları.
- `.gitignore`: Sanal ortam, önbellek ve geçici dosyalar için Git dışlama kuralları.
- `datasets/`: Kullanılacak veri setleri.
- `results/`: Deney sonuçları, tablolar ve grafikler; her deney için ayrı alt klasör bulunur.

## Mevcut durum

Bu aşamada yalnızca proje iskeleti oluşturulmuştur. Python dosyaları yalnızca
görevlerini açıklayan Türkçe docstring içerir. Algoritma henüz kodlanmamış,
veri setleri indirilmemiş, model eğitilmemiş ve deney çalıştırılmamıştır.
Veri ve sonuç klasörleri boştur. Geliştirme adımları daha sonra ayrı ayrı uygulanacaktır.
