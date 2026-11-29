# Analiz ve Doğrulama Araçları (`analysis/`)

Bu dizin; `turret-multimission` platformundaki üç otonom görevin sistem tanımlama, kontrol teorisi, Kalman kestirimi, balistik doğrulama ve 300 DPI akademik grafik üretim betiklerini barındırır.

## Görev Alt Dizinleri

- [thesis_style.py](thesis_style.py): Tüm görevler için ortak 300 DPI IEEE / tez Matplotlib stil modülü.
- [optuna_registry.py](optuna_registry.py): 6 Optuna çalışması (`fcs_p`, `fcs_rl`, `fcs_kalman`, `fcs_vff`, `basket_cup`, `dart_tracker`) için ortak arama uzayı (SSOT) ve 2 aşamalı handoff sözleşmesi.
- [run_optuna_pipeline.py](run_optuna_pipeline.py): Her çalışmayı önce hızlı Python Optuna TPE (`--stage presweep`) ile tarayıp izole `*_python_presweep.json` üreten, ardından Webots Optuna TPE (`--stage webots`) aşamasına warm-start baseline adayı olarak aktaran tek orkestratör.
- [turret_fcs/](turret_fcs/README.md): Hava Savunma FCS kontrolcü, Kalman, devriye, MATLAB/Simulink ve 20+6 figür araçları.
- [turret_basket/](turret_basket/README.md): Kupa Bardağı Basketi RK4 balistik, Optuna ve 7 figür araçları.
- [turret_dart/](turret_dart/generate_dart_plots.py): Dart Tahtası 20-dilim, 2B ILC rüzgar telafisi ve FFT darbe tespiti 4 figür üreticisi.

## Örnek Çalıştırma

```bash
venv\Scripts\python.exe -B analysis\run_optuna_pipeline.py --dry-run
venv\Scripts\python.exe -B analysis\run_optuna_pipeline.py --stage all --study fcs_p,fcs_vff --workers 3
venv\Scripts\python.exe -B analysis\turret_fcs\comparison\plot_tuned_system.py
venv\Scripts\python.exe -B analysis\turret_basket\run_all_basket_analyses.py
venv\Scripts\python.exe -B analysis\turret_dart\generate_dart_plots.py
```

