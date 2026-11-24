# Turret Basket — Kulplu Kupaya Basket Görevi (`docs/turret_basket/`)

Bu proje; otonom pan-tilt tareti kullanarak masada duran kulplu bir kupaya (mug) dart ile basket atma gorevini gerceklestiren 2 asamali hiyerarsik RL sistemidir.

---

## 1. Hiyerarşik Sistem Mimarisi

![Turret Basket Sistem Mimarisi](assets/turret_basket_architecture.svg)

1. **1. Model (Görsel Kilitlenme - CupTracker):**
   * Dosya: [rl_tracker.py](file:///c:/YTU/turret-multimission/turret_basket/rl_tracker.py) & [cup_tracker_policy.npz](file:///c:/YTU/turret-multimission/turret_basket/rl/models/cup_tracker_policy.npz)
   * `turret_fcs` projesinde eğitilen 15-64-64-2 Simetrik NumPy PPO modelini kullanır.
   * Kameradan kupayı yakaladığı anda tareti kupa ağzı elipsinin merkezine (`aim_mouth_ratio = 0.10`) optik olarak kilitler (`err_x -> 0`, `err_y -> 0`).
2. **2. Model (Balistik Açı ve Volan Hızı Karar Ajanı):**
   * Dosya: [rl_ballistics.py](file:///c:/YTU/turret-multimission/turret_basket/rl_ballistics.py) & [cup_ballistic_policy.npz](file:///c:/YTU/turret-multimission/turret_basket/rl/models/cup_ballistic_policy.npz)
   * Ortam: [cup_env.py](file:///c:/YTU/turret-multimission/turret_basket/rl/cup_env.py) (`BallisticBasketEnv`)
   * Eğitim Betiği: [train_rl.py](file:///c:/YTU/turret-multimission/turret_basket/rl/train_rl.py)
   * Hedef kilitlendiğinde LiDAR mesafesini (0.50 m - 3.50 m) alır; dartın kupanın ağzından içeriye basket olması için gereken:
     * **Ekstra Tilt Atış Açısını (Süper-elevasyon: +5.0° ile +40.0° arası)**
     * **Dinamik Volan Sürücü Hızını (3.0 m/s ile 12.0 m/s arası dinamik lob hızı)**
     birlikte optimize eder.

---

## 2. Çalışma Akışı ve Angajman Durum Makinesi

![Turret Basket Çalışma Akış Şeması](assets/turret_basket_flowchart.svg)

### Kademeli Fırlatma Zaman Çizelgesi (BasketEngagement)

```text
[Y] ──> SPINUP_ELEVATE (0.50 s)
          │  taret kestirilen süper-elevasyon açısına yükselir, volanlar hedef PWM devrine çıkar
          v
        SETTLE (0.25 s)
          │  nişan açısı sabitlenir, servo mekanik salınımı ve dişli boşluğu sönümlenir
          v
        FIRING (80 ms / 0.08 s)
          │  STM32 kenar tetiklemeli 12 V darbe ile solenoidi iter, dart volanlara beslenir
          v
        RECOVER (0.50 s)
          │  solenoid yayla geri çekilir, taret optik kilit açısına yumuşak adımlarla iner
          v
        COMPLETED (toplam 1.33 s)
             yeni kupa aranır ve sistem anında sıradaki basket atışına hazır hale gelir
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
