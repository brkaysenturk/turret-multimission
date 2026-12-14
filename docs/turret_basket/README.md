# Turret Basket — Kulplu Kupaya Basket Görevi (`docs/turret_basket/`)

Bu proje; otonom pan-tilt tareti kullanarak masada duran kulplu bir kupaya (mug) dart ile basket atma görevini gerçekleştiren 2 aşamalı saf RL sistemidir.

---

## 1. Hiyerarşik Saf-RL Sistem Mimarisi

![Turret Basket Sistem Mimarisi](assets/turret_basket_architecture.svg)

1. **1. Model (Görsel Kilitlenme - CupTracker):**
   * Dosya: [rl_tracker.py](file:///c:/YTU/turret-multimission/turret_basket/rl_tracker.py) & [cup_tracker_policy.npz](file:///c:/YTU/turret-multimission/turret_basket/rl/models/cup_tracker_policy.npz)
   * `21-D` sıfır sarmalayıcılı Equivariant FiLM CAPSPPO (`96-96` NumPy MLP) politikasını kullanır (`30-D` privileged critic ile eğitilmiştir).
   * Kameradan kupayı yakaladığı anda tareti kupa ağzı elipsinin merkezine (`aim_mouth_ratio = 0.10`) optik olarak kilitler (`err_x -> 0`, `err_y -> 0`).
2. **2. Model (Saf RL Balistik Açı ve Volan Hızı Karar Ajanı — Sıfır Runtime RK4):**
   * Dosya: [rl_ballistics.py](file:///c:/YTU/turret-multimission/turret_basket/rl_ballistics.py) & [cup_ballistic_policy.npz](file:///c:/YTU/turret-multimission/turret_basket/rl/models/cup_ballistic_policy.npz)
   * Ortam: [cup_env.py](file:///c:/YTU/turret-multimission/turret_basket/rl/cup_env.py) (`BallisticBasketEnv`)
   * Eğitim Betiği: [train_rl.py](file:///c:/YTU/turret-multimission/turret_basket/rl/train_rl.py)
   * Çalışma zamanında hiçbir RK4 veya analitik çözücü çalıştırmadan, CAD v10 3B LiDAR menzili ve kot farkından doğrudan `2-128-128-2` Direct PPO MLP üzerinden:
     * **Ekstra Tilt Atış Açısını (Süper-elevasyon: +5.0° ile +40.0° arası)**
     * **Dinamik Volan Sürücü Hızını (3.0 m/s ile 12.0 m/s arası)**
     tek ileri geçişte hesaplar.

---

## 2. Çalışma Akışı ve Angajman Durum Makinesi

![Turret Basket Çalışma Akış Şeması](assets/turret_basket_flowchart.svg)

### Otomatik Ön-Konumlandırmalı Fırlatma Akışı (BasketEngagement)

```text
Optik Kilit ──> PRE_AIM -> READY (volan KAPALI / STATE_TRACKING)
                   │  taret otomatik olarak balistik yükselme açısına döner
                   v
[Y] / [F]   ──> ARMED (SPINUP 0.50 s + SETTLE 0.25 s, STATE_LOCKED)
                   │  volanlar hedef PWM devrine çıkar, servo lag ve dişli boşluğu oturur
                   v
                FIRING (80 ms / 0.08 s)
                   │  STM32 kenar tetiklemeli 12 V darbe ile solenoidi iter, dart fırlatılır
                   v
                RECOVER (0.50 s, STATE_TRACKING)
                     taret optik kilit açısına yumuşak adımlarla geri döner
```

---

## 3. Webots Dünyası ve Kontrolcüsü

* **Dünya Dosyası:** [webots/worlds/turret_basket.wbt](file:///c:/YTU/turret-multimission/webots/worlds/turret_basket.wbt)
  * Aynı taret (MG996R servo torkları, C270 kamera, TF-Luna LiDAR, fırçasız çift volan motorları ve solenoid).
  * Masanın karşısında içi boş kulplu seramik kupa (`DEF CUP`).
  * Kupanın dibinde temas algılayıcı (`cup_basket_sensor TouchSensor`).
* **Kontrolcü:** [webots_turret_basket.py](file:///c:/YTU/turret-multimission/webots/controllers/webots_turret_basket/webots_turret_basket.py)
  * 1. Model ile kupaya kilitlenir.
  * 2. Modelden gelen süper-elevasyon açısı ve dinamik volan hızıyla basket atışını icra eder.
  * Ekrana modern bilgilendirici [basket_hud.py](file:///c:/YTU/turret-multimission/turret_basket/basket_hud.py) arayüzünü canlı basar.

---

## 4. Nasıl Çalıştırılır?

### Adım 1: Webots'ta Test Etme
Webots R2025a üzerinden `webots/worlds/turret_basket.wbt` dosyasını açıp simülasyonu başlatın.
* **F veya Y:** Dart fırlatır.
* **SPACE veya E:** Mandallı E-Stop Acil Durum Freni (aktif atışı anında keser).
* **N:** Başlatılan atışı iptal eder.
* **R:** Kupayı masada rastgele yeni bir mesafeye taşır (1.3m - 2.7m).

### Adım 2: 2. Modeli Eğitme
LiDAR mesafesine göre Tilt açısı ve volan sürücü devrini öğrenen 2. Modeli eğitmek için:
```powershell
python turret_basket/rl/train_rl.py 50000
```

### Adım 3: Gerçek Donanımı Çalıştırma (Real Hardware Main)
Gerçek STM32 taretini ve C270 kamerayı bağlayıp masadaki kupaya basket atmak için ana giriş noktası:
```powershell
python turret_basket/main.py
```
* **Y:** 4 Aşamalı Atışı Başlatır (500 ms Spin-up/Yükselme -> 250 ms Settle -> 80 ms Solenoid -> 500 ms Geri Dönüş).
* **N:** Atışı İptal Eder.
* **SPACE veya E:** Mandallı E-Stop Acil Fren.
* **R:** Hedef Takipçisini Sıfırlar.
* **Q / ESC:** Güvenli Çıkış.
