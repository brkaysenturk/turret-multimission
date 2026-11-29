# Turret FCS — Analiz ve Doğrulama Araçları (`analysis/turret_fcs/`)

Bu dizin; Turret FCS projesinin kontrol dinamiklerini, sistem tanıma modellerini, Kalman filtresi kestirim doğruluğunu, Webots simülasyon ve gerçek donanım telemetri loglarını incelemek için geliştirilen akademik analiz ve doğrulama araçlarını modüler bir hiyerarşide içerir.

Tüm Python ve MATLAB betikleri işlevsel kategorilerine göre organize edilmiştir. Çıktı grafikleri 300 DPI çözünürlükte, akademik makale formatında (beyaz arka plan, koyu gri yüksek kontrastlı eksen ve etiketler) kaydedilir.

---

## Dizin Hiyerarşisi

```text
analysis/turret_fcs/
├── system/                    # Sistem tanılama, transfer fonksiyonları ve dijital ikiz
│   ├── matlab/                # MATLAB & Simulink sistem modelleri ve HIL testleri
│   │   ├── system_id_turret.m          # FOPDT/SOPDT transfer fonksiyonu ve gecikme kestirimi
│   │   ├── control_stability_analysis.m # Root Locus, Bode, Nyquist kararlılık payları analizi
│   │   ├── build_turret_mil_stateflow.m # Stateflow MIL hibrit Simulink modeli oluşturucu
│   │   ├── run_turret_mil_verification.m # Stateflow güvenlik MIL ve kontrolcü doğrulama betiği
│   │   ├── turret_hil_runner.m         # Donanım döngüde (HIL) gerçek zamanlı STM32 aracı
│   │   ├── turret_mil_stateflow.slx    # Stateflow MIL Simulink blok diyagramı
│   │   └── README.md                   # MATLAB & Simulink modül kılavuzu
│   └── python/                # Python analitik transfer fonksiyonu ve gecikme kestirimleri
│       ├── run_tau_identification.py   # Gerçek donanım saf basamak ve Bode tau/gecikme tanılama
│       └── tau_comparison_results.json # 81.5 ms gecikme ve 22 ms tau doğrulama raporu
├── logs/                      # Telemetri ve saha test logu inceleme motorları
│   ├── inspect_logs.py                 # Kilit süresi, açısal hata, salınım ve rezonans dedektörü
│   └── consolidate_telemetry_logs.py   # Parçalı telemetrileri birleştirme ve KPI özeti
├── controllers/               # FCS kontrolcü optimizasyon ve tarama araçları
│   ├── p/                     # Tip-1 P ve Kalman VFF kontrolcü optimizasyon ve tarama araçları
│   │   ├── optimize_p_controller.py       # Aşama 1: Hızlı Python Optuna TPE (fcs_p_python_presweep.json)
│   │   ├── optimize_p_controller_webots.py # Aşama 2: Webots Optuna TPE (P & RL warm-start)
│   │   ├── optimize_kalman_vff.py         # Aşama 1: Hızlı Python Optuna TPE (fcs_vff_python_presweep.json)
│   │   ├── optimize_kalman_vff_webots.py  # Aşama 2: Webots Optuna TPE (Kalman VFF)
│   │   ├── p_controller_benchmark.py      # Farklı hedef profillerinde P adım yanıtı benchmark'ı
│   │   ├── p_controller_validation.py     # Webots telemetrisinden balon yer gerçeği nişan analizi
│   │   └── p_profile_sweep.py             # 6 farklı hedef uçuş profiline karşı kazanç matrisi
│   └── rl/                    # PPO Pekiştirmeli Öğrenme kontrolcü araçları
│       ├── optimize_rl_wrapper.py         # Aşama 1: RL sarmalayıcı hızlı Python ön taraması
│       ├── export_rl_policy.py            # PyTorch politikasını hafif 15-64-64-2 NumPy MLP'ye aktarır
│       └── rl_diagnose.py                 # PPO politikasının eylem sürekliliği ve başarım teşhisi
├── kalman/                    # CV Kalman filtresi optimizasyon ve kestirim doğrulaması
│   ├── optimize_kalman.py                 # Aşama 1: Süreç/ölçüm kovaryansı ve ego tau ön taraması
│   ├── optimize_kalman_webots.py          # Aşama 2: Webots CV Kalman + ego Optuna TPE
│   └── generate_kalman_plots.py           # CV Kalman hız kestirimi vs yer gerçeği karşılaştırması
├── patrol/                    # Otonom devriye ve alan tarama analiz araçları
│   └── plot_patrol_log.py              # Lissajous devriye tarama yörüngesi ve servo adımları
├── comparison/                # Çoklu kontrolcü kıyaslama ve genel sistem analizleri
│   ├── generate_benchmark_plots.py     # Saf PPO RL vs Tip-1 P TurretEnv karşılaştırması (python_fig7)
│   ├── generate_readme_diagrams.py     # Güncel CONFIG SVG mimari şemaları üreticisi
│   ├── plot_controller_evolution.py    # Eski vs yeni kontrolcü evrimi ve P/P+VFF/RL kıyaslaması (python_fig10-11)
│   ├── plot_robustness_monte_carlo.py  # Gecikme ve gürültü Monte Carlo dayanıklılık analizi (python_fig9)
│   ├── plot_tuned_system.py            # Analitik basamak, faz portresi, Lissajous, balistik ve kilit (python_fig1-5)
│   ├── run_all_profiles_benchmark.py   # Webots çoklu profil tam kıyaslama koşucusu
│   ├── run_webots_benchmark.py         # Webots simülasyon benchmark yürütücüsü
│   ├── optimize_ballistics_roc.py      # Atış kapılama ve Precision-Capture Pareto optimizasyonu (python_fig8)
│   ├── optimize_selector_evt.py        # Hedef seçici EVT eşik optimizasyonu
│   ├── optimal_lock_params.json
│   └── optimal_selector_params.json
└── figures/                   # Tüm akademik analiz ve doğrulama grafikleri
    ├── python/                # Python analiz figürleri (python_fig1-11)
    └── matlab/                # MATLAB & Simulink figürleri (matlab_fig1-10)
```

---

## Hızlı Başlangıç Komutları

### 1. Sistem Tanılama ve Kararlılık Analizleri
```bash
# MATLAB Sistem Tanılama (FOPDT/SOPDT, 90.0 ms Gecikme, 1.61 deg Dişli Boşluğu)
matlab -batch "addpath('analysis/turret_fcs/system/matlab'); system_id_turret; exit"

# MATLAB Klasik Kontrol Kararlılık Analizi (Bode, Root Locus, Nyquist)
matlab -batch "addpath('analysis/turret_fcs/system/matlab'); control_stability_analysis; exit"

# Stateflow MIL Simulink Doğrulaması (4 Güvenlik Testi + Figure-8 Kıyaslama)
matlab -batch "addpath('analysis/turret_fcs/system/matlab'); run_turret_mil_verification; exit"

# Donanım Döngüde (HIL) Canlı Test (Port: COM1 veya Otomatik Mock Fallback)
matlab -batch "addpath('analysis/turret_fcs/system/matlab'); turret_hil_runner; exit"

# Python Sistem Tanılama Grafiği
python analysis/turret_fcs/system/python/system_identification.py
```

### 2. Kontrolcü Benchmark ve Optimizasyon
```bash
# Tip-1 P Kontrolcü Optuna TPE Optimizasyonu
python analysis/turret_fcs/controllers/p/optimize_p_controller.py

# P Kontrolcü Farklı Hedef Profili Doğrulaması
python analysis/turret_fcs/controllers/p/p_controller_benchmark.py

# P vs P+VFF vs RL Nihai TurretEnv Benchmark Karşılaştırması (python_fig7 & python_fig10-11)
python analysis/turret_fcs/comparison/generate_benchmark_plots.py
python analysis/turret_fcs/comparison/plot_controller_evolution.py

# Analitik Taret Dinamik Davranış Figürleri (python_fig1 - python_fig5)
python analysis/turret_fcs/comparison/plot_tuned_system.py
```

### 3. Kalman ve Telemetri İnceleme
```bash
# Kalman Filtresi Hız Kestirim Başarımı (python_fig6)
python analysis/turret_fcs/kalman/generate_kalman_plots.py

# En Son Telemetri Kütüğünün Hızlı İncelenmesi
python analysis/turret_fcs/logs/inspect_logs.py

# Otonom Devriye (Patrol) Kütüğü Analizi
python analysis/turret_fcs/patrol/plot_patrol_log.py
```
