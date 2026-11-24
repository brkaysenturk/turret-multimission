# Dart Challenge: Otonom Dart Tahtası Hedefleme, Balistik ve 2B Rüzgar Telafisi

Bu doküman; 38.0 cm standart BDO/WDF dart tahtası üzerinde **Bullseye (50 puan)** veya operatörün seçtiği **20 dilimden (T20, D16, BULL vb.)** herhangi birini otonom olarak vuran, atış sonrası kameradan dartın saplandığı noktayı (`post_frame` FFT alt-piksel hizalamalı fark tespiti) ölçerek sonraki atışlarda **2B Online Rüzgar ve Dikey İnce Ayar (ILC Windage & Elevation Trim)** öğrenen `turret_dart` görev paketini açıklar.

---

## 1. Hiyerarşik Sistem Mimarisi

![Turret Dart Sistem Mimarisi](assets/turret_dart_architecture.svg)

1. **1. Model (Görsel Kilitlenme ve 20-Dilim Nişan - DartTracker):**
   * Dosyalar: [rl_tracker.py](file:///c:/YTU/turret-multimission/turret_dart/rl_tracker.py), [dartboard_targets.py](file:///c:/YTU/turret-multimission/turret_dart/dartboard_targets.py) ve [dart_tracker_policy.npz](file:///c:/YTU/turret-multimission/turret_dart/rl/models/dart_tracker_policy.npz)
   * 15-64-64-2 Simetrik NumPy PPO mimarisini kullanır.
   * Seçilen hedef diliminin (`BULL`, `OBULL`, `T20`, `T19`, `D20`, `D16` veya özel dilim) kutupsal ofsetini (`r_norm`, `theta_rad`) piksel uzayına dönüştürerek kamerayı doğrudan o dilimin merkezine kilitler (`err_x -> 0`, `err_y -> 0`).

2. **2. Model (Karesel RK4 Balistik MLP ve 2B ILC Rüzgar Telafisi):**
   * Dosyalar: [rl_ballistics.py](file:///c:/YTU/turret-multimission/turret_dart/rl_ballistics.py), [dart_env.py](file:///c:/YTU/turret-multimission/turret_dart/rl/dart_env.py), [train_rl.py](file:///c:/YTU/turret-multimission/turret_dart/rl/train_rl.py) ve [dart_ballistic_policy.npz](file:///c:/YTU/turret-multimission/turret_dart/rl/models/dart_ballistic_policy.npz)
   * ToF LiDAR eğik menzilini (`dist_m`) ve taretin mevcut tilt açısını kullanarak yatay menzili (`horiz_dist_m = dist_m * cos(tilt)`) ve kot farkını (`delta_z_m = dist_m * sin(tilt) - 0.0570`) ayrıştırır.
   * 1.25 g sünger dartın karesel hava direnci (`k_drag = 0.03878 1/m`) ve 5.7 cm CAD v10 dikey paralaksı altında hızlı/düz uçuş (`~10.0 m/s`) için gereken süper-elevasyon açısını ve volan PWM hızını (`speed_pwm`) hesaplar (%100 Bullseye doğrulama başarısı, maksimum sapma 0.82 cm).
   * **2B Online Geri Besleme (ILC):** Önceki atışın yatay (`dx_m`) ve dikey (`dz_m`) vuruş hatasından etkin yan rüzgarı (`effective_wind_mps`) ve dikey trim açısını (`feedback_tilt_trim_deg`) öğrenerek sıradaki atışta otomatik `pan_trim` ve `tilt_trim` uygular.

3. **FFT Alt-Piksel Hizalamalı Vuruş Tespiti (`DartDetector`):**
   * Dosya: [dart_detector.py](file:///c:/YTU/turret-multimission/turret_dart/yolo/dart_detector.py)
   * Atış öncesi referans kare (`pre_frame`) ile atış sonrası taretin geri döndüğü kare (`post_frame`) arasındaki MG996R dişli boşluğu (backlash) kaymasını `cv2.phaseCorrelate` ile alt-piksel hassasiyetinde hizalar ve dartın saplandığı ucu tespit eder.

---

## 2. Kademeli Angajman Durum Makinesi (`DartEngagement`)

![Turret Dart Çalışma Akış Şeması](assets/turret_dart_flowchart.svg)

Dosya: [engagement.py](file:///c:/YTU/turret-multimission/turret_dart/engagement.py)

```text
[Y] ──> SPINUP_ELEVATE (0.50 s)
          │  pre_frame referans karesi alınır; taret pan_trim ve süper-elevasyon açısına yönelir, volanlar devirlenir
          v
        SETTLE (0.25 s)
          │  nişan açısı sabit tutulur, servo mekanik salınımı sönümlenir
          v
        FIRING (80 ms / 0.08 s)
          │  STM32 kenar tetiklemeli 12 V darbe ile solenoidi iter, dart fırlatılır
          v
        RECOVER (0.50 s)
          │  taret optik merkeze döner; bitişte post_frame alınarak FFT hizalamalı vuruş puanı ve 2B ILC trim hesaplanır
          v
        COMPLETED (toplam 1.33 s)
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

* **`Y` (`F` Webots):** Atış sekansını başlatır (`SPINUP_ELEVATE -> SETTLE -> FIRING -> RECOVER`).
* **`SPACE` veya `E`:** Mandallı E-Stop Acil Durum Freni (aktif atışı anında keser, volanları durdurur).
* **`N`:** Başlatılan atışı iptal eder.
* **`1` - `6`:** Hızlı hedef dilimi seçimi (`1: BULL`, `2: OBULL`, `3: T20`, `4: T19`, `5: D20`, `6: D16`).
* **`T`:** Özel dart dilimi girişi (ör. `T20`, `D16`, `S5`, `BULL`).
* **`R`:** Takipçiyi ve 2B rüzgar/elevasyon trim belleğini sıfırlar (Webots'ta tahtayı yeni mesafeye taşır).
* **`W` / `X` / `Z` (Webots):** Yan rüzgar hızını azaltır (`-0.5 m/s`), sıfırlar (`0.0 m/s`) veya artırır (`+0.5 m/s`).
* **`Q` / `ESC`:** Güvenli çıkış.

---

## 4. Model Eğitimi ve Doğrulama Grafikleri

Donanım ve Webots 3B balistik modellerini sıfırdan eğitmek için:

```powershell
python turret_dart/rl/train_rl.py
```

300 DPI akademik doğrulama figürlerini ([generate_dart_plots.py](file:///c:/YTU/turret-multimission/turret_dart/analysis/generate_dart_plots.py)) üretmek için:

```powershell
python turret_dart/analysis/generate_dart_plots.py
```
