# Turret Dart — Dart Tahtası Hedefleme Görevi (`docs/turret_dart/`)

Bu doküman; 38.0 cm standart BDO/WDF dart tahtası üzerinde **Bullseye (50 puan)** veya operatörün seçtiği **20 dilimden (T20, D16, BULL vb.)** herhangi birini otonom olarak hedefleyen, statik ve dönen tahtaları `21-D` sıfır sarmalayıcılı FiLM PPO takipçileriyle izleyen, bağımsız `27-D` sıfır-oracle Fire Policy ile atış anını tetikleyen ve atış sonrası `post_frame` FFT alt-piksel hizalamalı dart tespitiyle sonraki atışları **`8-D` Saf RL Balistik & Rüzgar Adaptasyonu** üzerinden iyileştiren `turret_dart` görev paketini açıklar.

---

## 1. Saf-RL Çok Aşamalı Sistem Mimarisi

![Turret Dart Sistem Mimarisi](assets/turret_dart_architecture.svg)

1. **1. Model (21-D Görsel Kilitlenme & 27-D Bağımsız Ateşleme Politikası):**
   * Dosyalar: [rl_tracker.py](file:///c:/YTU/turret-multimission/turret_dart/rl_tracker.py), [rl_fire.py](file:///c:/YTU/turret-multimission/turret_dart/rl_fire.py), [dartboard_targets.py](file:///c:/YTU/turret-multimission/turret_dart/dartboard_targets.py)
   * Modeller: [dart_tracker_policy.npz](file:///c:/YTU/turret-multimission/turret_dart/rl/models/dart_tracker_policy.npz) (statik), [dart_rotating_tracker_policy.npz](file:///c:/YTU/turret-multimission/turret_dart/rl/models/dart_rotating_tracker_policy.npz) (dönen, ~0.16 s görsel hareket algılamayla otomatik geçiş) ve [dart_fire_policy.npz](file:///c:/YTU/turret-multimission/turret_dart/rl/models/dart_fire_policy.npz) (`27-96-96-2` Klein-4 değişmez `StandaloneFirePolicy`, `thr = 0.45`).
   * Seçilen hedef diliminin (`BULL`, `OBULL`, `T20`, `T19`, `D20`, `D16` veya özel dilim) kutupsal ofsetini (`r_norm`, `theta_rad`) piksel uzayına dönüştürür; dönen hedeflerde yalnızca gerçek çalışma zamanı görsel/eylemsizlik/atış belirsizliği gözlemlerini kullanan 27-D Fire Policy en uygun tetik penceresinde ateşlemeyi başlatır.

2. **2. Aşama (8-D Saf RL Balistik Çıkarım Motoru — Sıfır RK4 / Sıfır Analitik ILC):**
   * Dosyalar: [rl_ballistics.py](file:///c:/YTU/turret-multimission/turret_dart/rl_ballistics.py), [dart_env.py](file:///c:/YTU/turret-multimission/turret_dart/rl/dart_env.py) ve [dart_ballistic_policy.npz](file:///c:/YTU/turret-multimission/turret_dart/rl/models/dart_ballistic_policy.npz)
   * Çalışma zamanında hiçbir RK4 integrasyonu ve hiçbir analitik ILC formülü çalıştırmaz; ToF LiDAR menzili, CAD v10 3B dikey kot farkı ve önceki atışın 2B FFT darbe hatası (`dx_m`, `dz_m`) ile son eylemden oluşan `8-D` girdiyi `8-128-128-3` Direct PPO ağına vererek `tilt_offset_deg`, `speed_mps` ve `pan_trim_deg` değerlerini doğrudan üretir.

3. **FFT Alt-Piksel Hizalamalı Vuruş Tespiti (`DartDetector`):**
   * Dosya: [dart_detector.py](file:///c:/YTU/turret-multimission/turret_dart/yolo/dart_detector.py)
   * Atış öncesi referans kare (`pre_frame`) ile atış sonrası taretin geri döndüğü kare (`post_frame`) arasındaki MG996R dişli boşluğu (backlash) kaymasını `cv2.phaseCorrelate` ile alt-piksel hassasiyetinde hizalar ve dartın saplandığı ucu tespit eder.

---

## 2. Kademeli Angajman Durum Makinesi (`DartEngagement`)

![Turret Dart Çalışma Akış Şeması](assets/turret_dart_flowchart.svg)

Dosya: [engagement.py](file:///c:/YTU/turret-multimission/turret_dart/engagement.py)

```text
Optik Kilit ──> PRE_AIM -> READY (volan KAPALI / STATE_TRACKING)
                   │  pre_frame alınır; taret pan_trim ve süper-elevasyon açısına yönelir
                   v
[Y] / [F]   ──> ARMED (SPINUP 0.50 s + SETTLE 0.25 s, STATE_LOCKED)
                   │  volanlar devirlenir; dönen hedefte 27-D predict_fire() tetik anını bekler
                   v
                FIRING (80 ms / 0.08 s)
                   │  STM32 kenar tetiklemeli 12 V darbe ile solenoidi iter, dart fırlatılır
                   v
                RECOVER (0.50 s, STATE_TRACKING)
                     taret optik merkeze döner; post_frame FFT hatası 8-D RL balistiğe beslenir
```

---

## 3. Çalıştırma ve Klavye Kontrolleri

### Gerçek Donanım (STM32F401RE + C270 Kamera + TF-Luna LiDAR)

```powershell
python -m turret_dart.main
```

veya:

```bat
turret_dart\main.bat
```

### Webots R2025a Dijital İkizi

Webots üzerinden [webots/worlds/turret_dart.wbt](file:///c:/YTU/turret-multimission/webots/worlds/turret_dart.wbt) dünyasını açın ([webots_turret_dart.py](file:///c:/YTU/turret-multimission/webots/controllers/webots_turret_dart/webots_turret_dart.py)).

### Operatör Tuş Takımı ([keymap.py](file:///c:/YTU/turret-multimission/turret_dart/keymap.py))

* **`Y` (`F` Webots):** `READY` konumunda bekleyen atışı yetkilendirir (`ARMED -> FIRING -> RECOVER`).
* **`SPACE` veya `E`:** Mandallı E-Stop Acil Durum Freni (aktif atışı anında keser, volanları durdurur).
* **`N`:** Başlatılan atışı iptal eder.
* **`1` - `6`:** Hızlı hedef dilimi seçimi (`1: BULL`, `2: OBULL`, `3: T20`, `4: T19`, `5: D20`, `6: D16`).
* **`T`:** Özel dart dilimi girişi (ör. `T20`, `D16`, `S5`, `BULL`).
* **`R`:** Takipçiyi ve 2B rüzgar/elevasyon trim belleğini sıfırlar (Webots'ta tahtayı yeni mesafeye taşır).
* **`W` / `X` / `Z` (Webots):** Yan rüzgar hızını azaltır (`-0.5 m/s`), sıfırlar (`0.0 m/s`) veya artırır (`+0.5 m/s`).
* **`Q` / `ESC`:** Güvenli çıkış.

---

## 4. Doğrulama Grafikleri ve Basılabilir Şablonlar

1:1 basılabilir dart tahtası şablonları (`dartboard_38cm_a2_print.pdf`, `dartboard_29cm_a3_print.pdf`, `dartboard_38cm_300dpi.png`) [printables/](printables/) dizini altındadır.

Doğrulama ve eğitim ortamı (`DartEnv`) için 300 DPI akademik figürleri ([generate_dart_plots.py](../../analysis/turret_dart/generate_dart_plots.py)) ve 27-D Fire Policy eğitimini çalıştırmak için:

```powershell
python -B turret_dart/rl/train_rl.py --timesteps 120000
python -B turret_dart/rl/train_fire_policy.py
python -B analysis/turret_dart/generate_dart_plots.py
```
