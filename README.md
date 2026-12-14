# Modüler Otonom Taret Platformu (Turret Multi-Mission)

## Yıldız Teknik Üniversitesi — Kontrol ve Otomasyon Mühendisliği Bölümü

Bitirme Çalışması ve Tasarım Projesi (Senior Capstone & Design Project)

[![Release: v5.0](https://img.shields.io/badge/Release-v5.0%20Production-success.svg)](https://github.com/brkaysenturk/turret-multimission/releases/tag/v5.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10--3.12-blue.svg)](https://www.python.org/)
[![CI](https://github.com/brkaysenturk/turret-multimission/actions/workflows/ci.yml/badge.svg)](https://github.com/brkaysenturk/turret-multimission/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Tests-165%20passed-brightgreen.svg)](tests/)
[![Hardware](https://img.shields.io/badge/Hardware-STM32F401RE-002B49.svg)](https://www.st.com/)
[![Simulation](https://img.shields.io/badge/Simulation-Webots%20R2025a-red.svg)](https://cyberbotics.com/)
[![MATLAB](https://img.shields.io/badge/MATLAB%20%26%20Simulink-R2025b-0076A8.svg)](analysis/turret_fcs/system/matlab/)
[![LiDAR](https://img.shields.io/badge/LiDAR-TF--Luna%20ToF-blueviolet.svg)](https://en.benewake.com/)
[![Detection](https://img.shields.io/badge/Detection-YOLOv8n%20%2B%20ByteTrack-00AEEF.svg)](https://ultralytics.com/)
[![Control](https://img.shields.io/badge/Control-Type--1%20P%20%2B%20Kalman%20VFF%20%2B%2021--D%20FiLM%20PPO-orange.svg)](turret_fcs/p_controller.py)
[![Ballistics](https://img.shields.io/badge/Ballistics-Pure%20Direct%20PPO%20(Zero%20RK4)-teal.svg)](turret_basket/rl_ballistics.py)
[![Fire Policy](https://img.shields.io/badge/Fire%20Policy-27--D%20Zero--Oracle%20MLP-9333ea.svg)](turret_dart/rl_fire.py)

**Turret Multi-Mission Platform**, modüler bir 2-eksenli elektro-optik taret üzerinde çalışan üç bağımsız ve uzmanlaşmış otonom görevi bünyesinde barındıran monorepo mimarisidir:
1. **Hava Savunma Atış Kontrol Sistemi (`turret_fcs`):** Dinamik hava tehditlerine (balon/İHA) karşı yalnızca özel `best.pt` modeliyle optik tespit, sabit hızlı Kalman kestirimi, Kalman VFF (`[F]`) destekli Tip-1 P veya sıfır sarmalayıcılı 21-D Equivariant FiLM CAPSPPO (`r6_t039_s561`) RL takip, STM32 100 Hz devriye mikro-interpolasyonu ve kapalı form vuruş olasılığı ile önleme.
2. **Kupa Bardağı Basketi Görevi (`turret_basket`):** Dar ağızlı bardağa kavisli dart basketi atan 2-aşamalı saf yapay zeka (`21-D` Equivariant FiLM PPO Cup Mouth Tracker `cup_tracker_policy.npz` + çalışma zamanında sıfır RK4 çalışan `2-128-128-2` Saf RL Balistik `cup_ballistic_policy.npz`) ve otomatik `PRE_AIM -> READY -> ARMED` angajman akışı.
3. **Dart Tahtası Bullseye & 20-Dilim Görevi (`turret_dart`):** 38 cm dart tahtasında seçilebilir 20-dilim hedefleme (`1–6 / T`: `BULL`, `T20`, `D16` vb.), hibrit CV + YOLO tespitçi (insan sınıfı yasaklı), `21-D` statik/dönen hedef FiLM PPO takipçileri (`dart_tracker_policy.npz` + ~0.16 s görsel hareket algılamalı `dart_rotating_tracker_policy.npz`), bağımsız sıfır-oracle **`27-D` Klein-4 Ateşleme Politikası** (`dart_fire_policy.npz`), çalışma zamanında sıfır RK4 / sıfır analitik ILC kullanan **`8-D` Saf RL Balistik & Rüzgar/Elevasyon Adaptasyonu** (`dart_ballistic_policy.npz`) ve FFT alt-piksel hizalamalı `post_frame` otomatik puan okuma.

Üç görev de aynı fiziksel donanım omurgasını (STM32F401RE Nucleo, MG996R servolar, TF-Luna ToF LiDAR, çift FF-180 volan, JF-0530B solenoid ve C270 kamera) ve Webots R2025a dijital ikiz altyapısını paylaşır.

> **English Overview:** Modular Autonomous Turret Platform developed as a senior capstone project at Yildiz Technical University. Built as an extensible monorepo, it houses three specialized mission pipelines sharing the same physical and simulated hardware:
> - **Mission 1 (`turret_fcs`):** Autonomous Air Defense Fire Control System with custom `best.pt` YOLOv8n + ByteTrack, CV Kalman filter with outlier rejection, Type-1 P (+Kalman VFF) & zero-wrapper 21-D Equivariant FiLM CAPSPPO (`r6_t039_s561`) tracking, 100 Hz STM32 patrol micro-interpolation, lead compensation, and closed-form Gaussian hit probability.
> - **Mission 2 (`turret_basket`):** Cup Basket Challenge featuring a 2-stage pure RL pipeline (`21-D` FiLM PPO Cup Mouth Tracker + zero-runtime-RK4 `2-128-128-2` Direct PPO Ballistics) with automatic `PRE_AIM -> READY` engagement.
> - **Mission 3 (`turret_dart`):** Dartboard Challenge with 20-sector geometric targeting (`1–6 / T`), hybrid CV/YOLO localization, `21-D` static/rotating FiLM PPO trackers, an independent zero-oracle `27-D` Klein-4 Fire Policy (`dart_fire_policy.npz`, `88.2%` Webots hit rate), zero-RK4 / zero-ILC `8-D` Direct PPO Ballistics adapting to crosswind via `post_frame` FFT sub-pixel impact feedback.

---

## Üç Görev Bir Bakışta

| Yetenek / Özellik | Görev 1: Hava Savunma FCS (`turret_fcs`) | Görev 2: Bardak Basketi (`turret_basket`) | Görev 3: Dart Tahtası (`turret_dart`) |
| :--- | :--- | :--- | :--- |
| **Ana Amaç** | Hareketli asimetrik hava hedeflerini havada önleme | Dar ağızlı kupa bardağı içine kavisli dart basketi atma | 38 cm 20-dilim dart tahtasında seçili puanı/bullseye'ı vurma & skor okuma |
| **Hedef Tipi** | Dinamik uçan balonlar ve mikro İHA'lar (`best.pt` zorunlu) | Statik / yarı-statik kupa bardağı ağız elipsi | Statik 38 cm dart tahtası (`BULL`, `T20`, `D16` vb.; insan sınıfı yasaklı) |
| **Görsel Model** | YOLOv8n (`best.pt`) + ByteTrack (uzamsal kapılama & histerezis) | YOLO CupDetector + Geometrik elips tepe oranı (%10) | Hibrit CV + YOLO DartDetector + FFT hizalamalı `post_frame` darbe tespiti |
| **Kestirim Modeli** | CV Kalman Filtresi (100 px inovasyon kapısı & aday geri oynatma) | Kutu EMA + Eğik menzil `sin/cos` + 0.0570 m paralaks | Kutu EMA + Eğik menzil `sin/cos` + 0.0570 m paralaks |
| **Kontrol Mimarisi** | A/B Modu: Tip-1 P (+Kalman VFF) veya 21-D 0-Wrapper FiLM CAPSPPO | Aşama 1: 21-D 0-Wrapper FiLM PPO (`cup_tracker_policy.npz`) | Aşama 1: 21-D Statik/Dönen FiLM PPO + 27-D Fire Policy (`dart_fire_policy.npz`) |
| **Balistik Çözücü** | 1.2 g karesel sürüklemeli RK4 + Kinematik lead | Aşama 2: `2-128-128-2` Saf RL Direct PPO (`cup_ballistic_policy.npz`, sıfır runtime RK4) | Aşama 2: `8-128-128-3` Saf RL Direct PPO (`dart_ballistic_policy.npz`, sıfır RK4 / sıfır analitik ILC) |
| **Volan Kontrolü** | 217/255 (~%85 sabit nominal devir) | 80..255 mesafeye duyarlı dinamik PWM devri | 80..255 dinamik PWM (`~8.5–12.0 m/s`, nominal `10.0 m/s` bandı) |
| **Webots Dünyası** | `webots/worlds/turret_fcs.wbt` (Balon hareketlendirici) | `webots/worlds/turret_basket.wbt` (Bardak & dart temas fiziği) | `webots/worlds/turret_dart.wbt` (1:1 dokulu 38 cm tahta, rüzgar & 3B CCD) |
| **Tek Tıkla Başlatma** | `turret_fcs\main.bat` *(veya kök `main.bat` -> `F1`)* | `turret_basket\main.bat` *(veya kök `main.bat` -> `F2`)* | `turret_dart\main.bat` *(veya kök `main.bat` -> `F3`)* |
| **Modül Komutu** | `python -m turret_fcs.main` | `python -m turret_basket.main` | `python -m turret_dart.main` |

## İçindekiler

1. [Sistem Ne Yapar?](#1-sistem-ne-yapar)
2. [Sistem Bir Bakışta](#2-sistem-bir-bakışta)
3. [Güncel Sistem Mimarisi](#3-güncel-sistem-mimarisi)
4. [Çalışma Akışı ve Durum Makinesi](#4-çalışma-akışı-ve-durum-makinesi)
5. [Donanım ve Elektriksel Mimari](#5-donanım-ve-elektriksel-mimari)
6. [Yazılım Modülleri](#6-yazılım-modülleri)
7. [Kontrol ve Kestirim Teorisi](#7-kontrol-ve-kestirim-teorisi)
8. [Güvenlik ve Fail-Safe Mimarisi](#8-güvenlik-ve-fail-safe-mimarisi)
9. [Performans ve Doğrulama](#9-performans-ve-doğrulama)
10. [Hızlı Başlangıç](#10-hızlı-başlangıç)
11. [Operatör Kullanımı](#11-operatör-kullanımı)
12. [Telemetri ve Analiz](#12-telemetri-ve-analiz)
13. [Dizin Yapısı](#13-dizin-yapısı)
14. [Dokümantasyon ve Proje Hafızası](#14-dokümantasyon-ve-proje-hafızası)
15. [Lisans ve Telif Hakkı](#15-lisans-ve-telif-hakkı)

---

## 1. Sistem Ne Yapar?

Sistem, tek bir operatörün hava sahasını izlemesine ve yalnızca güvenli kilit koşulları sağlandığında atış yapmasına yardımcı olur:

1. **Arar:** Hedef yokken taret, 1.5 saniyelik bekleme ve merkeze dönüşün ardından 12 saniyelik C1 smoothstep Lissajous (figure-8) taraması yapar.
2. **Algılar:** Her karede YOLOv8n hedef adaylarını üretir; ByteTrack kimlikleri ve güven ağırlıklı hedef seçici sahte tespitleri eler.
3. **Kestirir:** Sabit hızlı Kalman filtresi hedefin konumunu ve dünya referanslı hızını kestirir; taretin kendi dönüşünden kaynaklanan optik kayma ego-hareket gözlemcisiyle çıkarılır.
4. **Köprüler:** Hedef 1-5 kare boyunca kaybolursa, ego-telafili `predict_only` tahminiyle yörünge kısa süreliğine sürdürülür.
5. **Önler:** LiDAR menzili, mermi hızı ve sistem gecikmesi kullanılarak uçuş süresi, kinematik lead ve yerçekimi süper-elevasyonu hesaplanır.
6. **Yönlendirir:** Operatörün seçtiği P (hassas kilit) veya RL (çevik takip) modu, pan/tilt için artımlı açı komutu üretir.
7. **Kilitler:** Mesafe ve hedef çekirdeğine duyarlı dinamik eşik (`1.50°..2.75°`), 7 karelik kararlılık ve histerezis ile kilit doğrulanır; 2B Gauss modeliyle anlık vuruş olasılığı hesaplanır.
8. **Ateşler:** Operatör `[Y]` tuşuna bastığında SPINUP, SETTLE, FIRING, RECOVER ve EVAL aşamaları sırayla çalışır.
9. **Korur:** 300 ms heartbeat, 800 ms bağımsız watchdog, mandallı E-stop, zaman tabanlı hız sınırı ve donanımsal pull-down ile güvenli duruma geçer.

### Öne çıkan özellikler

- **30 FPS optik algılama + 100 Hz LiDAR:** Görüntü ve menzil farklı hızlarda akar; FCS ikisini aynı karar döngüsünde birleştirir.
- **Aday yörünge geri oynatmalı Kalman:** 100 px tekil sıçrama ve %99.9 Ki-kare inovasyon kapısı; 3 kare süren tutarlı sıçramada aday yörünge geri oynatımıyla yeni hedefe gecikmesiz geçer.
- **Kısa kayıp köprüsü:** 1. derece servo ego modeli ve `predict_only` ile 1-5 karelik tespit boşlukları kapatılır.
- **Çift kontrolcü:** P modu düşük titreşimli hassas kilit için, RL modu hızlı manevralarda gecikmeye dayanıklı takip için kullanılır.
- **Kapalı form vuruş olasılığı:** Ölümcül hedef çekirdeği, hedef hızı, uçuş süresi, gecikme ve silah saçılımı tek bir olasılığa dönüştürülür.
- **Katmanlı güvenlik:** Python, STM32 firmware ve elektriksel katman birbirinden bağımsız koruma sağlar.
- **Operatör yetkisi:** Otomatik atış yoktur; her atış `[Y]` onayı, kilit, menzil ve minimum vuruş olasılığı kapılarından geçer.

---

## 2. Sistem Bir Bakışta

| Alt Sistem | Uygulama | Görevi |
| :--- | :--- | :--- |
| **Görsel algılama** | Logitech C270, 1280x720 @ 30 FPS, yatay FOV 48.8°, dikey FOV 28.6° | Hedef görüntüsünü sıfır kuyruk gecikmesiyle sağlar |
| **Derin öğrenme** | Ultralytics YOLOv8n + ByteTrack (FCS) / CupDetector (Basket) | Hava hedefi ve kupa bardağı tespiti |
| **Menzil** | Benewake TF-Luna ToF LiDAR, 850 nm, 0.2 - 8.0 m, 100 Hz UART | Uçuş süresi ve balistik düşüş için gerçek mesafe |
| **Kestirim** | Sabit hızlı (CV) Kalman, Joseph formu, 100 px sıçrama ve %99.9 Ki-kare kapısı, aday geri oynatma | Hedef konumu ve dünya referanslı hız |
| **Kontrol** | Tip-1 P ve saf PPO RL (`turret_fcs`); Cup Mouth Tracker + Sinir Ağı Balistiği (`turret_basket`) | Pan/tilt açı ve süper-elevasyon komutu |
| **Kilit** | Mesafe duyarlı dinamik eşik, 7 kare kararlılık, 2B Gauss vuruş olasılığı | Atış izni ve kilit kalitesi |
| **Gömülü denetleyici** | STM32F401RE Nucleo, ARM Cortex-M4 @ 84 MHz | 100 Hz servo/LiDAR döngüsü, güvenlik bekçileri |
| **Eyleyiciler** | MG996R servolar, çift FF-180 volan, JF-0530B solenoid | Taret yönlendirme ve dart fırlatma |
| **Arayüz** | MIL-STD taktik HUD + Telemetri şeması 2.1 | Operatör kararı ve mühendislik kaydı |
| **Dijital ikiz** | Webots R2025a, 96.0 ms taşıma gecikmesi (3 x 32 ms adım; nominal 30 FPS donanım 90.0 ms), 30.0 ms servo tau, 1.61° backlash (`turret_fcs.wbt`, `turret_basket.wbt`) | Donanıma zarar vermeden doğrulama |

---

## 3. Güncel Sistem Mimarisi

Sistem dört katmandan oluşur. Üst katmanlar karar üretir, alt katmanlar bu kararı fiziksel eyleme dönüştürür.

![Turret FCS Sistem Mimarisi](docs/turret_fcs/assets/turret_fcs_architecture.svg)

*Şema, katmanların ve veri akışının görsel özetidir; sayısal parametrelerde tek kaynak `turret_fcs/config.py` içindeki `CONFIG`'dir.*

### Katmanların görevleri

1. **Algılama ve sensör füzyonu:** Kamera kareleri, YOLOv8n/ByteTrack tespitleri ve TF-Luna menzil ölçümleri toplanır. Kamera thread'i her zaman en güncel kareyi verir; LiDAR verisi STM32 üzerinden 100 Hz akar.
2. **FCS çekirdeği:** Hedef seçici, Kalman filtresi, balistik/lead hesabı, kilit yöneticisi, kısa kayıp köprüsü ve devriye üreteci bu katmanda çalışır. Kararın tek kaynağı `turret_fcs/config.py` içindeki `CONFIG` nesnesidir.
3. **Kontrol katmanı:** Operatörün seçtiği P veya RL kontrolcüsü, hedef hatasından pan/tilt adımı üretir. İki mod aynı anda çalışmaz; `[M]` tuşuyla geçiş yapılır.
4. **Gömülü denetleyici, eyleme ve arayüz:** STM32 komutu servo PWM'ine, volan enable hattına ve solenoid darbesine çevirir; HUD ve telemetri aynı anda operatöre ve kayda sunulur.

---

## 4. Çalışma Akışı ve Durum Makinesi

![Turret FCS Algoritmik Akış Şeması](docs/turret_fcs/assets/turret_fcs_flowchart.svg)

### Durumlar ve geçişler

| Durum | Ne zaman? | Sistem ne yapar? | Çıkış |
| :--- | :--- | :--- | :--- |
| **ARAMA / DEVRİYE** | Güvenilir hedef yok | 1.5 s son konumu korur, merkeze döner, 12 s figure-8 taraması yapar (STM32 100 Hz mikro-interpolasyon) | Yeni hedef adayı |
| **TESPİT** | YOLO güven eşiğini geçen aday var | Track ID, alan, en-boy oranı, uzamsal kapı ve güven ağırlığı denetimi | Takip edilecek hedef kutusu |
| **TAKİP** | Hedef seçildi | Kalman kestirimi, ego telafisi, LiDAR kapılama, lead ve süper-elevasyon | Pan/tilt açı komutu |
| **KISA KAYIP** | Tespit 1-5 kare kaçtı | Ego-telafili `predict_only` ile yörünge ilerletilir | Tahmini takip komutu |
| **KİLİT** | 7 kare kararlılık + mesafe duyarlı dinamik eşik | Vuruş olasılığı, histerezis ve HUD kilit göstergesi | Atış izni beklenir |
| **ANGAJMAN** | Operatör `[Y]` onayı | SPINUP, SETTLE, FIRING, RECOVER, EVAL | Dart fırlatma ve değerlendirme |
| **E-STOP** | `[Space]`, B1 butonu veya kritik hata | Mandallı durdurma; motorlar merkeze hız sınırlı iner | Tüm komutlar kilitli |

### Kademeli atış zaman çizelgesi

```text
[Y] ──> SPINUP + SLEW (0.25 s)
          │  volan nominal devre çıkar, taret lead + süper-elevasyon açısına yönelir
          v
        SETTLE (0.15 s)
          │  nişan açısı sabit tutulur, servo lag ve dişli boşluğu oturur
          v
        FIRING (80 ms)
          │  STM32 solenoidi kenar tetiklemeli olarak sürer
          v
        RECOVER (0.25 s)
          │  solenoid yayla geri çekilir, taret optik eksene döner
          v
        EVAL (1.50 s)
             atış sonucu gösterilir; ilk 0.75 s kilit muafiyeti uygulanır
```

> Atış yalnızca dört koşul birlikte sağlandığında başlar: hedef kilitli, vuruş olasılığı en az %25, LiDAR menzili geçerli/kararlı ve angajman sekansı boşta. Bu kapılar `engagement.py` içinde tek bir yerde tutulur.

---

## 5. Donanım ve Elektriksel Mimari

![Turret FCS Donanım ve Güç Dağıtım Şeması](docs/turret_fcs/assets/turret_fcs_hardware.svg)

*Şema bağlantı topolojisini özetler; pin ve güç katı ayrıntılarında [firmware kılavuzu](docs/turret_fcs/firmware.md) ve aşağıdaki tablolar esastır.*

### Temel bileşenler

| Bileşen | Model / Arayüz | Görevi |
| :--- | :--- | :--- |
| **İşlemci** | PC (Windows 10/11) | Görüntü işleme, YOLO, Kalman, kontrol ve HUD |
| **Gömülü denetleyici** | STM32F401RE Nucleo-64, 84 MHz | Gerçek zamanlı servo/LiDAR döngüsü ve güvenlik |
| **Kamera** | Logitech C270, USB UVC | 1280x720 @ 30 FPS görüntü |
| **LiDAR** | Benewake TF-Luna, UART 115200 | 100 Hz ToF mesafe ve sinyal gücü |
| **Pan servo** | MG996R, 50 Hz PWM | Yatay eksen, ±75° |
| **Tilt servo** | MG996R, 50 Hz PWM | Dikey eksen, ±25° |
| **Volan** | Çift FF-180, MOSFET enable | 23.500 RPM nominal atış devri |
| **Solenoid** | JF-0530B, 12 V | 80 ms dart itici darbe |
| **Güç** | 12 V adaptör + XL4015 6 V buck | Servo/volan ve solenoid hatları |

### STM32 pin bağlantıları

| Fonksiyon | Pin | Arayüz | Not |
| :--- | :--- | :--- | :--- |
| Pan servo | `PB4` | TIM3_CH1, 50 Hz PWM | 570 - 2470 µs, 15° - 165° |
| Tilt servo | `PB5` | TIM3_CH2, 50 Hz PWM | 570 - 2470 µs, 65° - 135° |
| Volan PWM | `PB0` | TIM1_CH2N, 20 kHz PWM | TB6612FNG PWMA+PWMB (150 ms soft-start) |
| Solenoid tetik | `PB1` | GPIO output | Optokuplör / MOSFET |
| TF-Luna RX/TX | `PA10` / `PA9` | USART1, 115200 | 100 Hz ToF |
| PC RX/TX | `PA3` / `PA2` | USART2, 115200 | ST-Link VCP |
| Durum LED | `PA5` | GPIO output | 500 ms kalp atışı |
| Kullanıcı butonu | `PC13` | EXTI, dahili pull-up | Mandallı yazılım E-stop (250 ms debounce) |

### Elektriksel koruma notları

- 12 V ana hat, XL4015 ile 6 V'a düşürülür; servo ve volan motorları 6 V hattından beslenir.
- 6 V hattında 1000 µF düşük ESR filtre kondansatörü bulunur.
- Solenoid, IRLZ44N logic-level N-MOSFET ve 1N4007 ters EMK diyodu ile sürülür; tetik optokuplörle izole edilir.
- Tüm modüller tek bir yıldız noktasında topraklanır; motor dönüş akımları sinyal toprağına taşınmaz.
- STM32 açılışta volan ve solenoid pinlerini donanımsal pull-down ile 0 V'ta tutar.

### Mekanik tasarım

Taret; 3D baskı açık beşik, doğrudan tahrikli pan/tilt servolar ve minimum optik paralaks yerleşimiyle kurulmuştur. Kamera ve LiDAR aynı yönelimde monte edilir; CAD v10 tasarımında namlu ucu Z ekseninde kameradan 57 mm yukarıdadır (`camera_to_muzzle_z_m = 0.0570 m`, 5.7 cm dikey paralaks). FCS balistik motoru bu geometrik dikey paralaksı süper-elevasyon hesabında otomatik olarak telafi eder.

---

## 6. Yazılım Modülleri

Bu bölüm, her modülün **ne olduğunu ve sistem içinde hangi işi yaptığını** açıklar. Modüllerin tamamı `turret_fcs/` paketi altında yer alır; ortak parametreler `CONFIG` üzerinden okunur.

### 6.1 Modül haritası

| Katman | Modül | Ne işe yarar? | Ana çıktı |
| :--- | :--- | :--- | :--- |
| **Orkestrasyon** | `main.py` | Kamera, YOLO, FCS, STM32, HUD ve telemetriyi tek döngüde birleştirir | 30 FPS çalışma döngüsü |
| **Orkestrasyon** | `mission_launcher.py` | Ortak kamera ve STM32 üzerinde `F1/F2/F3` canlı görev geçişini yönetir | Tek pencerede 3 görev |
| **Orkestrasyon** | `fcs_manager.py` | Hedef seçimi, Kalman, balistik, kilit, mod, kayıp köprüsü ve devriye koordinasyonu | Pan/tilt açı komutu |
| **Orkestrasyon** | `engagement.py` | Atış güvenlik kapıları ve 5 aşamalı angajman zaman çizelgesi | FCS durum baytı |
| **Orkestrasyon** | `keymap.py` | Operatör tuşlarını FCS, angajman ve E-stop eylemlerine çevirir | Mod/atış/E-stop olayı |
| **Algılama** | `camera_thread.py` | Kamerayı ayrı thread'de okur, en güncel kareyi sunar | Kare + kare kimliği |
| **Algılama** | `target_selector.py` | YOLO kutuları arasından güvenilir, kararlı hedefi seçer | Hedef kutusu |
| **Algılama** | `weights.py` | YOLO ağırlıklarını indirir ve SHA256 ile doğrular | `best.pt`, `yolov8n.pt` |
| **Kestirim** | `kalman_filter.py` | Hedef konumu/hızını kestirir, ego hareketini çıkarır, sıçramayı geri oynatır | `[x, y, vx, vy]` |
| **Balistik** | `ballistics.py` | 1.2 g karesel sürüklemeli RK4 süper-elevasyon, uçuş süresi ve düşüşü hesaplar | `t_flight`, `z_drop`, `theta_elev` |
| **Kilit** | `lock_manager.py` | Dinamik kilit eşiği, histerezis ve vuruş olasılığı | `is_locked`, `hit_probability` |
| **Kontrol** | `p_controller.py` | Tip-1 P ile hassas, düşük titreşimli takip | Pan/tilt adımı |
| **Kontrol** | `velocity_ff.py` | `[F]` tuşuyla darbesiz açılan Kalman Velocity Feedforward (VFF) | İleri besleme hız adımı |
| **Kontrol** | `rl_controller.py` | PPO politikasıyla çevik takip | Pan/tilt adımı |
| **Kontrol** | `config.py` | Tüm alt sistemlerin tek doğruluk kaynağı | `CONFIG` |
| **İletişim** | `protocol.py` | PC-STM32 çerçeve uzunluğu, başlık, ölçek ve durum kodları | Ortak protokol sözleşmesi |
| **İletişim** | `fcs_comm.py` | STM32 ile 115200 Baud ikili protokol | TX/RX paketleri |
| **Arayüz** | `fcs_hud.py` | Nişangah, kilit bari, LEAD, vuruş olasılığı çizer | HUD katmanı |
| **Arayüz** | `presenter.py` | HUD çizim sırasını ve durum metinlerini yönetir | Tam kare |
| **Arayüz** | `telemetry.py` | 35 kolonlu CSV, meta.json ve olay günlüğü yazar | Oturum kaydı |
| **Davranış** | `patrol_generator.py` | Hedef yokken bekleme, kesintisiz merkeze dönüş ve figure-8 tarama | Devriye adımı |
| **RL eğitimi** | `rl/turret_env.py` | Gerçek plant kısıtlarıyla Gymnasium ortamı | 15-D simetrik gözlem |
| **RL eğitimi** | `rl/train_rl.py` | PPO politikasını eğitir | `.zip` + `.npz` model |
| **Webots** | `webots/controllers/webots_turret_fcs/` | Üretim kodunu dijital ikizde çalıştırır | Simülasyon oturumu |
| **Gömülü** | `stm32/` | Üç görev için tek ortak STM32F401RE firmware'i (`turret_multimission.bin`) | PWM / UART / GPIO |
| **Basket (Orkestrasyon)** | `turret_basket/basket_manager.py` | Bardağa kilitlenme, ToF menzil kapılama ve 2-aşamalı yapay zeka | Basket atış komutu |
| **Basket (Takip & Balistik)** | `turret_basket/rl_tracker.py`, `rl_ballistics.py` | 21-D FiLM Cup Tracker ve 2-D Saf RL balistik | Açı + volan hızı |
| **Basket (Webots)** | `webots/controllers/webots_turret_basket/` | Dart-bardak temas fiziği ve kupa dünyası simülasyonu | Simülasyon oturumu |
| **Dart (Orkestrasyon)** | `turret_dart/dart_manager.py`, `dartboard_targets.py` | 20-dilim hedef geometrisi, rüzgar geri bildirimi ve puanlama | Dart atış komutu |
| **Dart (Takip, Fire & Balistik)** | `turret_dart/rl_tracker.py`, `rl_fire.py`, `rl_ballistics.py` | 21-D statik/dönen FiLM takipçi, 27-D bağımsız fire policy ve 8-D saf RL balistik | Açı, hız & tetik |
| **Dart (Webots)** | `webots/controllers/webots_turret_dart/` | 38 cm tahta, yan rüzgar (`W/X/Z`) ve 3B CCD puanlama simülasyonu | Simülasyon oturumu |

### 6.2 Çalışma zamanı ve orkestrasyon

#### `main.py` — Ana çalışma döngüsü

Sistemin giriş noktasıdır. Kamerayı ve STM32 portunu otomatik bulur, YOLOv8 modelini yükler, her karede hedef tespiti ve FCS güncellemesi yapar, motor komutlarını STM32'ye gönderir, HUD'u çizer ve telemetriyi kaydeder. STM32 bulunamazsa sistem çevrimdışı modda çalışmaya devam eder; kamera bulunamazsa HUD uyarısı verilir ve görüntü döngüsü başlamaz. Çıkışta telemetri dosyalarını, seri portu ve kamerayı güvenli biçimde kapatır.

**Ne sağlar:** Tüm alt sistemlerin aynı zaman tabanında ve aynı kare üzerinde çalışmasını sağlar. Kamera, YOLO, kontrol ve UART gecikmeleri aynı döngüde ölçülür.

#### `fcs_manager.py` — FCS çekirdeği

Sistemin karar beynidir. Sırasıyla:

- hedef kutusunu seçer ve açısal hatayı hesaplar,
- LiDAR menzilini kapılar (sıçrama reddi, 3 kare kararlılık, geometri denetimi),
- ego-hareketi çıkararak Kalman filtresini günceller,
- hedef 1-5 kare kaybolursa ego-telafili `predict_only` köprüsünü çalıştırır,
- uçuş süresi, lead ve yerçekimi telafisini hesaplar,
- kilit durumunu ve vuruş olasılığını günceller,
- seçili kontrolcüden (P veya RL) pan/tilt adımı alır,
- hedef kaybında devriye üretecini çalıştırır.

**Ne sağlar:** Algılama ile eyleme arasındaki tüm karar zincirini tek bir yerde toplar; alt modüller birbirinden bağımsız test edilebilir.

#### `engagement.py` — Angajman durum makinesi

Atışın güvenlik kapılarını ve zaman çizelgesini yönetir. `trigger()` yalnızca hedef kilitli, vuruş olasılığı en az %25, menzil geçerli ve sekans boştaysa `True` döner. `update()` simülasyon zamanına göre SPINUP, SETTLE, FIRING, RECOVER ve EVAL aşamalarını üretir; her aşamada FCS durum baytı ve slew faktörü hesaplanır.

**Ne sağlar:** Atışın tek bir yerden, deterministik ve tekrarlanabilir biçimde yönetilmesini sağlar. HUD ve STM32 aynı durum bilgisini kullanır.

#### `keymap.py` — Operatör girişi

`ESC/Q`, `Space`, `M`, `F` (gerçek donanımda ve Webots'ta `P` modunda Kalman Velocity Feedforward aç/kapat; varsayılan `vff_enabled = False`), `P`, `R`, `Y` ve `N` tuşlarını işler. E-stop mandallıdır: ilk basışta devriye kapanır, FCS sıfırlanır, angajman iptal edilir; ikinci basışta sistem yeniden devreye alınır. `M` tuşu P/RL modunu değiştirir (aktif atış sekansı sırasında `M` ve `F` tuşları kilitlidir); `Y` yalnızca kilit, menzil ve vuruş olasılığı kapıları açıksa angajman başlatır.

**Ne sağlar:** Operatörün sistem üzerindeki tüm yetkisini tek bir denetlenebilir giriş noktasında toplar.

### 6.3 Algılama ve hedef seçimi

#### `camera_thread.py` — Sıfır gecikmeli kamera

OpenCV `VideoCapture` nesnesini ayrı bir daemon thread içinde çalıştırır. MSMF, gerekirse DirectShow arka ucuyla 1280x720 MJPG akışı açar; tamponu 1'e düşürür ve ana döngüye her zaman en güncel kareyi verir. `wait_for_new` (100 ms senkronizasyon penceresi) ile düşük ışık oto-pozlama düşüşlerinde dahi aynı karenin tekrar işlenmesi ve `dt` dalgalanması engellenir; 350 ms'den uzun kare gelmezse okuma başarısız sayılır.

**Ne sağlar:** USB kamera tamponundan kaynaklanan bayat kare gecikmesini ve kare tekrarını önler.

#### `target_selector.py` — Hedef önceliklendirme

YOLO kutularını güven, alan, en-boy oranı ve nisangah mesafesine göre filtreler; float kutu merkezi `(x1 + x2) / 2.0` kullanır. Yeni adaylarda tek karelik sahte tespitleri elemek için `acquisition_frames = 2` (ByteTrack kimlik ısınması destekli) uygular, kilitli hedefin kimliğini korur ve kimlik atlaması şüpheliyse 173 px'lik uzamsal kapı açar. Hedef kaybolduğunda `max_lost_frames` (5 kare) boyunca histerezisi korur. Arama modunda `conf >= 0.30`, kilitli takipte `conf >= 0.16` eşiği kullanılır. Son konuma yakınlık ve ekran merkezine yakınlık, güven skoruyla ağırlıklandırılır (`dist_sq / max(conf, 0.1)`).

**Ne sağlar:** Sahte tespitleri ve hedef kimliği sıçramalarını eler; kısa kayıplarda takibi düşürmez.

#### `weights.py` — Model ağırlığı yöneticisi

`best.pt` ve `yolov8n.pt` dosyalarının varlığını ve SHA256 özetini denetler. Dosya yoksa GitHub Releases üzerinden indirir, geçici dosyada doğrular ve atomik olarak yerine taşır.

**Ne sağlar:** Ağırlıkların elle kurulum gerektirmeden, bütünlük doğrulamasıyla hazır olmasını sağlar.

### 6.4 Kestirim, balistik ve kilit

#### `kalman_filter.py` — CV Kalman filtresi

Durum vektörü `[x, y, vx, vy]`, ölçüm `[x, y]` şeklindedir. Sabit hızlı model, Webots Optuna `Trial #143` ile kalibre edilmiş tek süreç gürültüsü `sigma_a = 596.41 px/s^2` ve tek ölçüm gürültüsü `r_var = 5.1912 px^2` ile çalışır. Kovaryans güncellemesi Joseph formundadır. Taretin son motor komutundan üretilen ego kayması `ServoMotionEstimator` içinde kamera taşıma gecikmesine 3 kare (`ego_delay_frames = 3`) faz hizalı, `ego_tau_s = 0.0693 s` birinci derece servo modeli ve merkezli `+/- 0.805°` dişli boşluğu histerezisi ile hesaplanıp kestirim adımına eklenir; böylece hız durumu dünya referanslı kalır.

Tek karelik 100 px üstü sahte kutu sıçramasında veya %99.9 Ki-kare istatistiksel inovasyon kapısında ölçüm durumu bozmaz; filtre yalnızca tahminle (`predict-only`) ilerletilir. Aynı yeni bölgede 3 tutarlı ölçüm görülürse ilk sıçrama karesinden itibaren aday ölçümler geri oynatılır (`replay`) ve hız vektörü sıfırlanmadan yeni hedefe geçilir. Çıkışta `37.06–55.52 px/s` yumuşak hız ölü bölgesi vardır.

**Ne sağlar:** YOLO kutu gürültüsünü ve taret dönüşünün yarattığı sahte hızı bastırır; kısa kayıplarda ve hedef sıçramalarında kararlı hız üretir.

#### `lock_manager.py` — Kilit ve vuruş olasılığı

Mesafe ve hedef çekirdeğine duyarlı fiziksel dinamik kilit eşiği uygular: `0.85 * theta_core` değeri `[1.50°, 2.75°]` aralığına sıkıştırılır ve hedef açısal hızına bağlı `<= +0.40°` dinamik marj eklenir. Çıkış eşiği `+0.60°` histerezislidir; kararlılık sayacı 7 karedir ve 1 karelik YOLO zıplamalarına karşı yumuşak sönüm (`decay = 2`, `> exit + 1.5°` sapmada anında bırakma) uygular. Atış sonrası 22 karelik (0.75 s) kilit muafiyeti tanır.

Vuruş olasılığında hedefin yalnızca %60'lık ölümcül çekirdeği kullanılır; bu çekirdek fiziksel hedef yarıçapıyla üstten sınırlanır. Toplam belirsizlik, silah saçılımı (1.25°) ve `0.35 * omega * (t_flight + 0.0900 s)` hareket teriminin geometrik toplamıdır. Sonuç, takip kararlılık sayacı (`s_track`) ve dinamik kapı aşımı (`s_gate`) ile modüle edilir; böylece taret hedefe yönelirken sahte %99 vuruş olasılığı oluşmaz.

**Ne sağlar:** Titreşimli kilit açılıp kapanmasını önler ve operatöre anlık, fiziksel temelli bir vuruş kalitesi gösterir.

#### `p_controller.py` — Hassas kilit kontrolcüsü

Tek EMA (`alpha = 0.9751`) ile ölçüm gürültüsünü yumuşatır (Webots 160-trial Optuna `Trial #145`). Yumuşak ölü bölge (`pan 0.3092°`, `tilt 0.2696°`) içinde motoru sıfırlar; dışında `Kp * (|e| - db)` ile oransal komut üretir. `Pan Kp = 0.2792`, `tilt Kp = 0.1707` değerindedir. Komut, `pan 665.69 deg/s^2` ve `tilt 316.54 deg/s^2` ivme sınırına ve kare başına `1.50° / 0.75°` adım sınırına tabidir. Ki ve Kd yoktur; sıfır geçişli ters yön frenlemesi dahil asimetrik frenleme (`asymmetric_braking`) ve 3-kare Smith Predictor (`in_flight_damping = 0.8942`) ile aşım ve salınım engellenir.

**Ne sağlar:** Statik hedefte oturma sonrası sıfır osilasyon (`%0.00`), hızlı hedeflerde düşük takip gecikmesi ve öngörülebilir tepki sağlar.

#### `velocity_ff.py` — Kalman Velocity Feedforward (VFF)

Ego-kompanzasyonlu CV Kalman filtresinden gelen hedef hızını (`target_velocity`) açısal hız ileri beslemesine dönüştürür ve `P` kontrolcüsüne rampa gecikmesini azaltan ileri besleme ekler. Varsayılan olarak Saf P düzeninde kapalıdır (`vff_enabled = False`); Webots Optuna `Trial #12` parametreleriyle (`vff_gain = 0.8099`, `max_vff_speed_deg_s = 22.5600 deg/s`, yumuşak hız ölü bölgesi `0.5427–3.4620 deg/s`) hem gerçek donanımda hem Webots ortamında `P` modundayken `[F]` tuşuyla `set_enabled()` üzerinden darbesiz açılıp kapatılabilir.

**Ne sağlar:** Statik hedefte `%0.00` ek yön değişimi ile hareketli hedeflerde rampa gecikmesini ve jerk'i düşük tutarak takip kilidini artırır.

#### `rl_controller.py` — Çevik takip kontrolcüsü

`r6_t039_s561` **21-D 0-Wrapper Equivariant FiLM CAPSPPO** politikasını (`turret_core/models/fcs_tracker_policy.npz`; çalışma zamanı 4-kadran Klein simetri projeksiyonu `Z_2 x Z_2`) Stable-Baselines3 veya PyTorch gerektirmeyen NumPy MLP ile çalıştırır (eski `9/15-D` gözlem mimarilerini de destekler). 21-D gözlem vektörü şunlardan oluşur: normalize hata `(x, y)`, EMA ile filtrelenmiş hata türevi `(x, y)`, normalize mesafe, son 4 adımın ham eylem geçmişi (8), gecikmiş eylem geçmişi (2) ve dişli yönü (`gear_dir`, 2). Eğitimde `30-D` asimetrik privileged critic kullanılmıştır.

Üretimde sıfır sarmalayıcı (`zero_wrapper`, tüm sarmalayıcılar `deadband/taper/damping` kapalı) düzeni aktiftir; Webots 10-senaryo benchmarkında `-73.6826` toplam maliyet, `2.0703°` ortalama RMS, `%81.13` ortalama kilit ve `%0.00` statik `P0` yön değişimi sağlar (`model_metrics.json`). (Basket ve Dart görevleri de kendi 21-D Equivariant FiLM CAPSPPO 0-wrapper politikalarını — `cup_tracker_policy.npz`, `dart_tracker_policy.npz`, `dart_rotating_tracker_policy.npz` — çalıştırır; Dart ek olarak bağımsız 27-D `dart_fire_policy.npz` ile ateşleme kararı verir.)

**Ne sağlar:** Hızlı manevralarda taşıma gecikmesini eylem geçmişiyle telafi ederek kilidi korur; merkezde mikro titreşimi sönümler.

### 6.5 İletişim, telemetri ve arayüz

#### `protocol.py` — Ortak protokol sözleşmesi

PC tarafındaki `protocol.py` ile STM32 tarafındaki `protocol.h`, çerçeve uzunluğunu, başlık baytlarını, açı ölçeğini (0.1°) ve durum kodlarını tek bir sözleşmede tutar. Böylece bir taraftaki alan kayması checksum tutsa bile sessizce kabul edilmez.

**Ne sağlar:** Python ve C firmware arasındaki ikili protokolün tek kaynaktan üretilmesini ve tutarlı kalmasını sağlar.

#### `fcs_comm.py` — STM32 haberleşmesi

PC ile STM32 arasında 115200 Baud, tam çift yönlü, ikili paket protokolü kurar:

- **TX (PC → STM32), 8 bayt:** `0xAA`, pan ×10 (int16), tilt ×10 (int16), volan hız PWM (uint8), durum (uint8), checksum (uint8).
- **RX (STM32 → PC), 10 bayt:** `0x55`, mesafe (uint16), sinyal gücü (uint16), pan ×10 (int16), tilt ×10 (int16), checksum (uint8).

Port seçimi sırasıyla açıkça verilen port, ST-Link/USB VID `0483` ve tek USB seri port olarak yapılır. `send()` çevrimdışı durumda ana kontrol döngüsünü kilitlemez (yeniden bağlanma yalnızca arka plan okuma thread'inde çalışır ve bağlantı yenilendiğinde/koptuğunda artıklar sıfırlanır). RX tarafında kalıcı tampon, `0x55` başlığına yeniden senkronizasyon ve checksum döngüsü vardır. `0.1°` altı komutlar eksen bazlı artık biriktiriciyle korunur.

**Ne sağlar:** Gürültülü seri hatta paket bölünmesi veya bayt kaybı olsa bile komut ve telemetrinin güvenilir biçimde akmasını sağlar.

#### `telemetry.py` — Telemetri şeması 2.1

Her kare için 35 kolonlu CSV yazar: kare kimliği, zaman, dt, işlem gecikmesi, FPS, hedef güveni/kutusu, açısal hatalar, motor komutları, ham ve filtrelenmiş hız, Kalman inovasyonu, LiDAR verisi, FCS durumu, kilit sayacı, vuruş olasılığı, taret pozu, servo geri bildirimi ve devriye durumu. Oturum başında `meta.json` (donanım, `CONFIG`, sütun şeması, git commit), oturum sonunda özet (süre, FPS, tespit/kilit oranı); ayrıca `_events.csv` olay günlüğü üretir. Dosya tanıtıcıları açık tutulur, yazım 30 karelik tamponla yapılır.

**Ne sağlar:** Sahadaki her kararın ve sensör değerinin sonradan analizle incelenebilmesini sağlar.

#### `fcs_hud.py` ve `presenter.py` — Taktik arayüz

`fcs_hud.py` düşük seviyeli çizim ilkellerini (köşe kutusu, nişangah, kilit bari, LEAD oku, vuruş olasılığı, olay günlüğü, mod bannerı) sağlar. `presenter.py` bu ilkelleri doğru sırayla çağırır: hedef kutusu → takip çizgisi → LEAD → nişangah → telemetri → kilit göstergesi → banner/footer. E-stop, angajman ve arama durumlarında renk ve metinler değişir.

**Ne sağlar:** Operatörün tek bakışta hedef, kilit, menzil, mod ve atış iznini görmesini sağlar.

#### `patrol_generator.py` — Otonom arama

Hedef kaybolduğunda 1.5 saniye son konumu korur, ardından 20°/s hızla kesintisiz merkeze döner; ayrıca atış sonrası (`FIRING` / `RECOVER`) balon patlayıp hedef kaybolduğunda da (`RTB CENTER`) STM32 `FLAG_SMOOTH` üzerinden yumuşakça tam `(0°, 0°)` merkezine geri döner. Merkeze yaklaşınca 12 saniyelik C1 smoothstep başlangıçlı, pan +/-45° ve tilt +/-16° genliğinde 1:2 frekanslı Lissajous figure-8 taramasına geçer (STM32 üzerinde 100 Hz mikro-interpolasyon ile pürüzsüz sürülür). Her karedeki adım tavanı STM32 hız sınırı ile uyumlu ölçeklenir; aktif tarama sırasında 1-2 karelik hareket bulanıklığı sahte tespitleri (`confirm_frames = 3`) tarama zamanını ve durumunu sıfırlamaz.

**Ne sağlar:** Hedef yokken hava sahasını sürekli, duraksamasız ve mekanik olarak güvenli biçimde tarar.

#### `config.py` — Tek doğruluk kaynağı

Optik, kontrol, aktüatör, Kalman, balistik, RL, LiDAR, volan, montaj, kilit, hedef seçici, devriye ve HUD parametrelerini donmuş dataclass'lar halinde tutar. `FCSState` numaralandırması STM32 durum baytıyla birebir eşleşir.

**Ne sağlar:** Kod, test, Webots ve dokümantasyonun aynı sayısal değerleri kullanmasını sağlar; parametre sürüklenmesini önler.

### 6.6 RL eğitimi ve analiz araçları

#### `turret_fcs/rl/turret_env.py` — Gymnasium ortamı

Gerçek plant kısıtlarını modeller: 1.61° ölçülmüş merkezli dişli boşluğu (`+/-0.805°`), 0.10° servo ölü bölgesi, pan 1.50° / tilt 0.75° adım sınırları, 25-35 ms servo zaman sabiti (`ode_tau_s` + `sysid_profile` desteği), 1-3 kare taşıma gecikmesi (`fractional_delay_dr`), `33.3–55.5 ms` (`18–30 FPS`) dalgalanması, C270 optik modeli, YOLO kutu gürültüsü, `correlated_jitter` ve `scenario_mix` rastgeleleştirmesi. Varsayılan 15-D simetrik gözlemin (`err(2), d_err(2), dist(1), act_t-1..t-4(8), gear_dir(2)`) yanında `9/21-D` (`raw_history_21`) ve `30-D privileged_critic` modlarını destekler.

**Ne sağlar:** Politikayı gerçek donanıma yakın bir plant üzerinde, gecikme ve gürültüye dayanıklı olarak eğitir.

#### `turret_fcs/rl/train_rl.py` — PPO eğitimi

350.000 adımlık (CLI varsayılanı; üretimdeki `cand1_t0_seed42` `450.000` adımdır) Simetrik PPO / `equivariant_film_v1` eğitimini çalıştırır; `turret_fcs/rl/models/` altına SB3 `.zip` modelini ve bağımsız NumPy `.npz` politika dosyasını üretir. `best_params.json` varsa `lambda_u`, `mu_du`, `d_err_ema_alpha`, `progress_gain`, `error_gain`, `ent_coef` ve öğrenme oranı oradan okunur; `zero_wrapper_reward=True` moduyla doğrudan sıfır sarmalayıcılı `L1 + hinge` eğitimi de desteklenir.

**Ne sağlar:** RL modunun dağıtılan politikasını yeniden üretilebilir biçimde eğitir.

#### `analysis/turret_fcs/` ve `analysis/turret_basket/` — Doğrulama ve görselleştirme

| Kategori | Betik | Ne üretir? |
| :--- | :--- | :--- |
| **Optuna Orkestratörü** | `analysis/optuna_registry.py` / `analysis/run_optuna_pipeline.py` | 6 çalışma için 2 aşamalı (Python TPE -> Webots TPE warm-start) orkestrasyon, `static_tracker_scoring.py` ve `plot_webots_optuna_before_after.py` |
| **Karşılaştırma** | `analysis/turret_fcs/comparison/plot_tuned_system.py` | 20° basamak, faz portresi, Lissajous, balistik ve kapalı çevrim kilit figürleri (`python_fig1-5`) |
| **Karşılaştırma** | `analysis/turret_fcs/comparison/generate_benchmark_plots.py` | TurretEnv üzerinde P, P+VFF ve PPO RL karşılaştırma paneli (`python_fig7`) |
| **Karşılaştırma** | `analysis/turret_fcs/comparison/plot_controller_evolution.py` | Güncel `P`, `P+VFF` ve `RL` 5-senaryo + Webots 2m kıyaslaması (`python_fig10`) |
| **Karşılaştırma** | `analysis/generate_diagrams.py` | Mimari, akış ve donanım SVG şemalarını üretir |
| **Karşılaştırma** | `analysis/turret_fcs/comparison/optimize_selector_evt.py` | EVT ile hedef seçici güven eşiği optimizasyonu |
| **Karşılaştırma** | `analysis/turret_fcs/comparison/optimize_ballistics_roc.py` | Vuruş olasılığı ROC / Youden J eşik optimizasyonu (`python_fig8`) |
| **Sistem** | `analysis/turret_fcs/system/python/system_identification.py` / `fit_turret_env_sysid.py` | Sentetik FOPDT/SOPDT analizi ve Webots verisinden `TurretEnv` sysid profili uydurma |
| **Sistem** | `analysis/turret_fcs/system/python/run_tau_identification.py` | Gerçek servo zaman sabiti step & Bode analizi |
| **P / VFF kontrol** | `analysis/turret_fcs/controllers/p/optimize_p_controller.py` / `optimize_kalman_vff.py` | Aşama 1: Tip-1 P ve Kalman VFF Python Optuna TPE ön taraması (+ `*_webots.py`) |
| **P kontrol** | `analysis/turret_fcs/controllers/p/p_profile_sweep.py` | 6 hedef profili × 8 P kazancı Webots taraması |
| **RL** | `analysis/turret_fcs/controllers/rl/optimize_rl_wrapper.py` / `run_zero_wrapper_overnight.py` | RL sarmalayıcı Optuna optimizasyonu ve gece boyu çok-tohumlu `320k/450k` taraması |
| **RL** | `analysis/turret_fcs/controllers/rl/export_rl_policy.py` | SB3 `.zip` modelini bağımsız `.npz` NumPy MLP'ye aktarır |
| **RL** | `analysis/turret_fcs/controllers/rl/rl_diagnose.py` | Üretim RL yolu ile ham politikayı aynı tohumlarda karşılaştırır |
| **Kalman** | `analysis/turret_fcs/kalman/optimize_kalman.py` / `optimize_kalman_webots.py` | Aşama 1 CSV & Aşama 2 Webots yer-gerçeği CV Kalman ve `ego_tau_s` optimizasyonu |
| **Kalman** | `analysis/turret_fcs/kalman/generate_kalman_plots.py` | Kalman konum/hız kestirimi, inovasyon dağılımı ve doğrulama tablosu (`python_fig6`) |
| **Telemetri** | `analysis/turret_fcs/logs/inspect_logs.py` | Son telemetri CSV'sinde kilit, hata, salınım ve kesintisiz kilit serisi raporu |
| **Telemetri** | `analysis/turret_fcs/logs/consolidate_telemetry_logs.py` | Parçalı logları birleştirme ve KPI özeti |
| **Devriye** | `analysis/turret_fcs/patrol/plot_patrol_log.py` | Lissajous devriye yörüngesi ve servo adımları |
| **Basket / Dart Analiz** | `analysis/turret_basket/run_all_basket_analyses.py` / `analysis/turret_dart/generate_dart_plots.py` | 7 adet Basket (`fig1..7`) ve 4 adet Dart (`python_fig1..4`) 300 DPI doğrulama figürünü üretir |

### 6.7 Webots dijital ikizi

| Modül | Ne işe yarar? |
| :--- | :--- |
| `webots_turret_fcs.py` | Üretim `FCSManager`, `EngagementManager`, HUD ve telemetri kodunu Webots'ta çalıştırır |
| `webots_hardware_interface.py` | Motor, enkoder, kamera ve LiDAR cihazlarını üretim arayüzüne bağlar; 96.0 ms (`3 x 32 ms`) taşıma gecikmesi, 30.0 ms servo tau, 1.61° backlash ve 0.1° kuantalama uygular |
| `webots_flywheel_launcher.py` | Volan spin-up, boşta dönüş ve solenoid tetiklemesini simüle eder |
| `webots_virtual_ballistics.py` | Sanal mermi uçuşu ve namlu ofsetli isabet değerlendirmesi üretir |
| `webots_telemetry_logger.py` | Webots oturumunu CSV olarak kaydeder |
| `webots_tuning.py` | Yalnızca Webots için Kp ve maksimum çıkış aşırı yüklemesi yapar; üretim `CONFIG` değerini değiştirmez |

### 6.8 STM32 gömülü yazılımı

| Dosya | Ne işe yarar? |
| :--- | :--- |
| `Core/Inc/protocol.h` | PC-STM32 çerçeve uzunluğu, başlık, ölçek ve durum kodlarının C tarafındaki tek kaynağı |
| `Core/Src/main.c` | 100 Hz ana döngü, IWDG beslemesi, heartbeat, B1 mandallı E-stop, servo park ve durum yönlendirmesi |
| `Core/Src/fcs_comm.c` | 8 bayt komut ayrıştırma (hız dahil), 10 bayt telemetri, checksum, E-stop çift paket doğrulaması, kayan pencere yeniden senkronizasyonu |
| `Core/Src/servo_driver.c` | 50 Hz PWM üretimi, açı sınırları, zaman tabanlı 60°/s hız tavanı (45°/s PC hız sınırı + 11 ms döngü jitter payı), yumuşak merkez dönüşü |
| `Core/Src/luna_read.c` | TF-Luna UART çerçeve ayrıştırma ve mesafe/sinyal güncellemesi |
| `Core/Src/flywheel_solenoid.c` | Volan enable ve 80 ms / 150 ms non-blocking solenoid durum makinesi |

---

## 7. Kontrol ve Kestirim Teorisi

### 7.1 Tip-1 P ve ayrık integratör

STM32 servo sürücüsü her komutu mevcut açıya ekler:

```text
theta(k) = theta(k-1) + delta_theta(k)
```

Bu, z-düzleminde `H(z) = z / (z - 1)` transfer fonksiyonuna sahip bir integratördür. Oransal kontrol `delta_theta(k) = Kp * e(k)` ile birleştiğinde sistem Tip-1 olur; basamak hedefte kalıcı durum hatası ölü bölge bandı içinde kalır. Bu nedenle harici Ki integrali kullanılmaz. Hareketli hedefte kalan rampa hatası, Kalman lead'i ve atış anındaki slew ileri beslemesiyle karşılanır.

### 7.2 Yumuşak ölü bölge ve ivme sınırı

```text
u = 0,                               |e| <= db
u = sign(e) * Kp * (|e| - db),       |e| > db
```

Ölü bölgeden çıkışta komut sıfırdan başlar; basamak darbesi oluşmaz. Komut ayrıca ivme sınırına tabidir:

```text
u(k) = clip(u_desired, u(k-1) - a * dt^2, u(k-1) + a * dt^2)
```

Pan için `a = 665.69°/s²`, tilt için `a = 316.54°/s²` kullanılır (`Trial #145`). Bu, sabit bir hız tavanı koymadan kalkış ve yön değişimlerini yumuşatır; asimetrik frenleme (`asymmetric_braking`) ile hedefe yaklaşırken sıfır aşım sağlar.

### 7.3 CV Kalman ve ego-hareket telafisi

Durum `X = [x, y, vx, vy]^T`, ölçüm `Z = [x, y]^T` şeklindedir. Kestirim adımı:

```text
X_pred = F * X + ego_delta
P_pred = F * P * F^T + Q
```

Ego kayması, son motor komutunun birinci derece servo yanıtından üretilir:

```text
alpha_m = dt / (tau + dt)
ego_step = (1 - alpha_m) * ego_step + alpha_m * last_cmd
```

`tau = 0.0300 s` değerindedir. Böylece taretin kendi dönüşü hedef hızına karışmaz. Ölçüm güncellemesi Joseph formuyla yapılır.

100 px üstü inovasyon normunda veya %99.9 Ki-kare inovasyon kapısında (`chi2 > 13.8155`) ölçüm reddedilir; durum yalnızca `F` ile ilerletilir. Aynı yeni bölgede 3 tutarlı ölçüm oluşursa ilk aday kareden başlanarak tüm adaylar ileri sarılır (`predict + correct`), böylece yeni hedefin hızı sıfırdan öğrenilmez.

### 7.4 Lead ve balistik süper-elevasyon

```text
t_flight = clip(d / v0 + t_offset, 0.03 s, 0.40 s)
lead_x = vx * t_flight
lead_y = vy * t_flight
theta_gravity = arctan((z_drop + camera_to_muzzle_z) / d)
```

`v0 = 10.0 m/s`, `t_offset = 0.090 s`, `g = 9.80665 m/s²`, `camera_to_muzzle_z = 0.0570 m` (CAD v10 namlu paralaksı) değerlerindedir. Aerodinamik sürükleme (`drag_enabled: bool = True`, m = 1.2 g dart, Cd = 0.60) modeliyle düşüş (`z_drop`) hesaplanır. Hedefin ölçülen güncel noktası lead kadar ileri taşınır; filtrenin konum gecikmesi ikinci kez eklenmez.

### 7.5 Vuruş olasılığı

Hedefin ölümcül açısal yarıçapı `theta_target_lethal`, toplam belirsizlik `sigma_total` olmak üzere:

```text
theta_target_lethal = 0.60 * theta_target
sigma_total^2 = sigma_weapon^2 + (0.35 * omega * t_total)^2
nc = (angular_error / sigma_total)^2
x_cutoff = (theta_target_lethal / sigma_total)^2
p_ballistic = ncx2.cdf(x_cutoff, df=2, nc=nc)
p_hit = 100 * p_ballistic * s_tracking * s_gate
```

`sigma_weapon = 1.25°`, `t_total = t_flight + 0.0900 s` sistem gecikmesidir. `s_tracking`, kilit oturana kadar 0.15-1.0 arasında ilerler; `s_gate`, hata dinamik kapı dışına çıktığında üstel olarak söner. Atış için minimum vuruş olasılığı %25'tir.

### 7.6 PPO RL formülasyonu

Gözlem (Varsayılan 15-D Simetrik; `9/21-D` `raw_history_21` ve `30-D privileged_critic` + `equivariant_film_v1` destekli):

```text
[err_x, err_y, d_err_x, d_err_y, dist,
 act_t-1..t-4 (8), gear_dir_pan, gear_dir_tilt]
```

Ödül (gürültüsüz ödül + `near_lock_scale = 1.8` @ `dist < 0.08`, `r_overshoot` ve `-0.50` kadraj dışı cezası):

```text
r = 2.1711 * (e_prev^2 - e^2)
    - 0.0199 * e^2
    - 0.0103 * |u|^2
    - 0.7101 * |du|^2
    - reversal_penalty - r_overshoot
    + bullseye + alive_bonus
```

Hata azalışı pozitif (`progress_gain = 2.1711`); hata karesi (`0.0199`), kontrol eforu (`0.0103`), eylem değişimi (`0.7101`), aşım (`r_overshoot`) ve yön değişimi negatif ağırlıklıdır; hedef kadrajdan çıkınca `-0.50` uygulanır. `zero_wrapper_reward=True` eğitiminde ise `L1 + hinge` biçimi ve `near_lock_scale = 2.2` kullanılır. `bullseye`, hata 0.05 normalize birimin altına indiğinde `0.50` olarak verilir; `alive_bonus` merkeze yakın sakin duruşu ödüllendirir. Eğitimde merkezli 1.61° backlash (`+/-0.805°`), 0.10° servo ölü bölgesi, pan 1.50° / tilt 0.75° adım sınırı, 1-3 kare kesirli taşıma gecikmesi ve 2-5 px korelasyonlu YOLO gürültüsü kullanılır; çalışma zamanı çıkarımı 4-kadran Klein simetri projeksiyonu (`Z_2 x Z_2`) ile eksenler arası sıfır sızma ve tam simetri sağlar.

---

## 8. Güvenlik ve Fail-Safe Mimarisi

| Katman | Koruma | Davranış |
| :--- | :--- | :--- |
| **STM32 donanım** | Bağımsız IWDG, nom. 800 ms | Firmware kilitlenirse MCU reset atar; pinler tekrar 0 V'a çekilir |
| **STM32 yazılım** | 300 ms heartbeat | PC komutu kesilirse volan ve solenoid anında kapatılır |
| **STM32 yazılım** | 2000 ms servo park | PC kalıcı olarak yoksa servolar 60°/s ile merkeze indirilir |
| **STM32 protokol** | E-stop çift paket | E-stop yalnızca üst üste iki geçerli pakette kabul edilir |
| **STM32 UART** | Kayan pencere | Checksum hatasında tampon bir sonraki `0xAA` başlığına kaydırılır; geçerli paket kaybı önlenir |
| **STM32 buton** | B1 mandallı E-stop | Butona basınca PC komutları yok sayılır, launcher kesilir, servolar parka alınır; tekrar basınca açılır |
| **STM32 servo** | Zaman tabanlı 60°/s tavan | PC 45°/s hız sınırını korur; 11 ms döngü jitter payı ile FPS artsa bile taret hızı güvenli kalır |
| **STM32 servo** | Açı limitleri | Pan 15° - 165°, tilt 65° - 135° yazılımsal olarak sınırlanır |
| **STM32 ateşleme** | Volan hazır kapısı | Volan enerjili değilse `Launcher_TriggerFire()` atışı reddeder |
| **STM32 ateşleme** | 80 ms / 150 ms zamanlayıcı | Çift dart ve solenoid aşırı ısınması engellenir |
| **Elektriksel** | Pull-down + izolasyon | Açılış/reset anında fırlatıcı hatları 0 V; solenoid optokuplörle izole |
| **PC** | Mandallı E-stop | `[Space]` motorları merkeze indirir ve tüm komutları kilitler |
| **PC** | Vuruş olasılığı kapısı | Vuruş olasılığı %25 altındaysa `[Y]` atışı reddeder |
| **PC** | Kamera bayat kare | 350 ms yeni kare gelmezse döngü güvenli biçimde durur |
| **PC** | Fiziksel ateşleme anahtarı | Firmware'de `ENABLE_PHYSICAL_FIRE` ile kontrol edilir (saha atış testlerinde `1`, kuru tezgâh testinde `0` yapılabilir) |

### Çok katmanlı durdurma felsefesi

1. **Yazılımsal kapı:** Kilit, vuruş olasılığı, menzil ve sekans uygun değilse atış başlamaz.
2. **Gömülü kapı:** STM32, volan hazır değilse veya heartbeat yoksa atışı reddeder.
3. **Elektriksel kapı:** Pull-down ve optokuplör, MCU hatasında bile fırlatıcıyı pasif tutar.
4. **Operatör ve derleme kapısı:** Fiziksel ateşleme firmware'de `ENABLE_PHYSICAL_FIRE` derleme anahtarıyla (`stm32/Core/Src/main.c` içinde laboratuvar atış testleri için `1`, kuru tezgâh testlerinde `0` yapılabilir) kontrol edilir ve çalışma anında her atış açık `[Y]` operatör onayını gerektirir.

---

## 9. Performans ve Doğrulama

### 9.1 Donanım Karakterizasyonu ve Sistem Tanılama

Fiziksel taret üzerinde kontrolcüden bağımsız donanım karakterizasyonu tamamlanmıştır:

| Bileşen / Özellik | Ölçülen Değer | Kaynak / Analiz |
| :--- | :---: | :--- |
| MG996R servo FOPDT/SOPDT uyumu | `K = 0.9353`, `tau = 17.2 ms` (nominal `30.0 ms`), `R² = 0.9931` | `system_id_turret.m` (`40.06 s`, `30.0 Hz`) |
| Mekanik dişli boşluğu (backlash) | `0.88°` (tekil) / `1.61°` (±0.805° muhafazakâr sınır) | `config.py`, saha telemetrisi |
| Uçtan uca taşıma gecikmesi | `9.1 ms` medyan PC döngüsü / `90.0 ms` toplam hat | `run_tau_identification.py`, saha telemetrisi |
| YOLOv8n EVT güven eşikleri | Arama `0.30`, kilitli takip histerezisi `0.16` | `optimize_selector_evt.py` |

### 9.2 v4.3 Kontrollü Kontrolcü ve Kestirim Karşılaştırması (2-Aşamalı Optuna & Webots)

Güncel **v4.3** (FAZ 22) parametrelerinin (`Saf Tip-1 P Trial #145`, `450k cand1_t0_seed42 deadband_only` + arşiv `Trial #129`, `CV Kalman Trial #143`, `P + Kalman VFF Trial #12`, `Basket Trial #4` ve `Dart 8D Trial #208`) 2 aşamalı Python-to-Webots Optuna hattı (`analysis/run_optuna_pipeline.py`) ile doğrulanmış dijital ikiz sonuçları:

| Doğrulama Paketi | Karşılaştırılan Kontrolcüler / Çalışma | Temel Bulgular |
| :--- | :--- | :--- |
| Webots Saf P (`fcs_p`, 240 deneme) | `v4.2/v4.3 Prod (#145)` korundu | `robstab mu = 1.186` ve `Z Ms = 1.844` güvenlik marjını korumak için `kp = (0.2792, 0.1707)`, `deadband = (0.3092, 0.2696°)`, `in_flight_damping = 0.8942` korundu (`Trial #145` adayı `mu = 1.004` sınırına indiğinden yükseltilmedi) |
| Webots 450k PPO RL (`fcs_rl`, 180 deneme) | `cand1_t0_seed42` (`deadband_only` vs `Trial #129`) | Üretimde `deadband_only` (`-64.724`, `lock = %83.0`, `flip = %2.33`, `P0 flip = %0.00`) kullanılıyor; tam sarmalayıcı `Trial #129` (`-67.531`, `RMS = 1.996°`, `lock = %82.22`, `flip = %1.74`) arşivde |
| Webots CV Kalman (`fcs_kalman`, 150 deneme) | `v4.2 (#58)` -> `v4.3 (#143)` | Maliyet `7.858 -> 4.241`; `r_var = 5.1912 px^2`, `sigma_a = 596.41 px/s^2`, `deadband = 37.06–55.52 px/s`, `ego_tau_s = 0.0693 s`, `P0` statik hız sızıntısı `0.068 -> 0.000°/s`, işaret hatası `%0.57 -> %0.41` |
| Webots P + Kalman VFF (`fcs_vff`, 120 deneme) | `v4.2 (#65)` -> `v4.3 (#12)` | Maliyet `-69.777 -> -70.940`; `vff_gain = 0.8099`, `deadband = 0.5427–3.4620°/s`, `max_vff_speed_deg_s = 22.5600°/s` (sıfır statik sızıntılı Kalman `Trial #143` ile eşleştirildi) |
| 6-mesafe Webots (`Basket` / `Dart` Tracker) | `Cup (#4, 240 den.)` / `Dart (#208, 240 den.)` | Ortak `static_tracker_scoring.py` ile Basket `4.8099 -> 1.1499` (`RMS = 0.0515°`, `over = 0.0037°`, `lock = %100.0`, `flip = %0.00`); Dart `8.7549 -> 1.1337` (`RMS = 0.0562°`, `over = 0.0000°`, `lock = %100.0`, `flip = %0.00`) |
| Stateflow MIL Simulink (`turret_mil_stateflow.slx`) | `Tip-1 P`, `P+VFF`, `15-D PPO RL` (`run_turret_mil_verification.m`) | `4/4` Stateflow güvenlik MIL testi geçti; 2-eksen Figure-8 bileşik RMS: `Tip-1 P` `3.979°`, `15-D PPO RL` `3.512°`, **`P + Kalman VFF` `2.141°` (`Lock %35.2`)** |

![2-Aşamalı Optuna Before-After Karşılaştırması](analysis/webots_optuna_before_after_comparison.png)

![6-Çalışma Webots Optuna Yakınsaması](analysis/webots_optuna_convergence_all6.png)

> Güncel kontrolcülerin nihai kapalı çevrim fiziksel saha doğrulaması bitirme projesi final test fazında gerçekleştirilecektir; kontrollü simülasyon kıyaslaması için `analysis/turret_fcs/comparison/generate_benchmark_plots.py` kullanılır.

### 9.3 P, P+VFF ve PPO RL benzetim karşılaştırması

![P Kontrolcü vs PPO RL Benchmark](analysis/turret_fcs/figures/python/python_fig7_p_vs_rl_final_benchmark.png)

Benzetim, 1-3 kare arasında rastgeleleştirilmiş taşıma gecikmesi ve dinamik eyleyici gecikmesi altında dört deterministik tohumla çalıştırılır. Güncel `v4.2` figüründe FCS kilit kapısı (`<= 1.50°`) altında Pure P `%82.4`, **P+Kalman VFF `%94.6`**, PPO RL `%77.6` kilit oranı üretir. Geniş takip kapısında (`<= 2.95°`) başarı Pure P ve P+VFF için `%97.0`, PPO RL için `%96.4`tür. Pan RMS hatası P için `2.13°`, P+VFF için `2.04°`, RL için `2.31°`; tilt RMS hatası ise üç kontrolcüde de `0.74°`dir.

### 9.4 Kontrol ve kararlılık figürleri (Python & MATLAB)

Tüm analiz grafikleri `analysis/turret_*/figures/` altında `python/` ve `matlab/` olarak gruplanmıştır.

#### Python doğrulama figürleri (`analysis/turret_fcs/figures/python/`)

| Figür | Gösterdiği |
| :--- | :--- |
| `python_fig1_tuned_step_and_control_effort.png` | 20 deg basamak yaniti; 0.51 s kilit girisi (±1.50°), 0.55 s %2 yerlesme, %0.1 asim, ivme sinirli kalkis ve asimetrik frenleme |
| `python_fig2_tuned_phase_plane_portrait.png` | Faz düzlemi; yumuşak ölü bölgeye asimptotik yakınlaşma |
| `python_fig3_tuned_lissajous_coverage.png` | Figure-8 devriye yörüngesi ve 3B tarama hacmi |
| `python_fig4_tuned_ballistic_characteristics.png` | Mesafeye göre uçuş süresi ve süper-elevasyon |
| `python_fig5_sim_still_lock.png` | Sabit hedefte kapalı çevrim kilit ve motor sessizliği |
| `python_fig6_kalman_tracking_performance.png` | Kalman konum/hız doğruluğu (`r = 0.989`), ego-telafili korelasyon (`0.989`), `NIS = 2.54` ve KPI tablosu |
| `python_fig7_p_vs_rl_final_benchmark.png` | Kapalı çevrim TurretEnv üzerinde P (`%82.4`), P+VFF (`%94.6`) ve PPO RL (`%77.6`) karşılaştırması |
| `python_fig8_ballistics_roc_optimization.png` | Hız-planlı kilit kapısı Precision-Capture Pareto ödünleşimi |
| `python_fig9_robustness_monte_carlo.png` | Monte Carlo gecikme ve ölçüm gürültüsü dayanıklılık analizi |
| `python_fig10_current_p_pvff_rl_comparison.png` | Güncel `P vs P+VFF vs RL` 5-senaryo donanım plantı + Webots (`P3/P7/P8`) karşılaştırması |

#### Dart Görevi doğrulama figürleri (`analysis/turret_dart/figures/python/`)

| Figür | Gösterdiği |
| :--- | :--- |
| `python_fig1_dart_windage_ilc_convergence.png` | 20-dilim hedefleme (`BULL`, `T20`, `D16`) ve yan rüzgarda Monte Carlo ±1σ bantlı 2B ILC yakınsaması |
| `python_fig2_dart_ballistics_policy_and_speed.png` | Direkt karesel RK4 balistik eğim karar eğrisi ve sabit ~10 m/s hızın rüzgar/düşüş avantajı |
| `python_fig3_post_frame_alignment_backlash.png` | MG996R servo kayması altında hizalamasız vs FFT alt-piksel hizalamalı `post_frame` tespiti |
| `python_fig4_dart_tracker_optuna.png` | Webots 240-deneme (8D) Dart takipçi Optuna TPE (`Trial #208`) yakınsaması ve 1.0–3.0 m menzil bazlı kilit performansı *(son tam figür paketi v4.2'de üretildi; yeni parametreler `webots_dart_tracker_trials.json` içinde)* |

#### MATLAB & Simulink figürleri (`analysis/turret_fcs/figures/matlab/`)

| Figür | Gösterdiği |
| :--- | :--- |
| `matlab_fig1_stability_root_locus.png` | S-düzlemi kök-yer eğrisi (`kp_crit = 0.415`, Pan `0.2792` ile `1.49x` marj) vs PI çift kutup çöküşü |
| `matlab_fig2_stability_bode_nyquist.png` | Üretim `Pan+Smith` (`GM = 8.46 dB`, `PM = 57.04°`), Saf P (`3.45 dB / 27.45°`) ve Tilt (`7.72 dB / 51.00°`) Bode/Nyquist analizi |
| `matlab_fig3_stability_step_response.png` | Kapalı çevrim adım tepkisi (`P+Smith` vs `Pure P` vs `PI`) ve yumuşak ölü bölge (`±0.31°`) davranışı |
| `matlab_fig4_robust_zdomain_sensitivity.png` | Çift-eksen tam Z-düzlemi `S(z)`/`T(z)` (`Pan+Smith Ms = 1.84`, `Tilt+Smith Ms = 1.55`), `27/27` köşe `+Smith` Disk/mu marjı (`mu = 1.19 / 1.93 > 1.0`) ve Z-kutupları |
| `matlab_fig5_describing_function_limit_cycle.png` | Çift-eksen (Pan `±0.31°` / Tilt `±0.27°`) `1.61°` dişli boşluğu `+Smith` Describing Function (`0.00 flips/s`, `SS RMS = 0.000°`) |
| `matlab_fig6_simulink_mil_stateflow.png` | 2-eksen Simulink (`Tip-1 P 3.979°`, `P+VFF 2.141°`, `15-D RL 3.512°`) Figure-8 takibi ve 4/4 Stateflow güvenlik MIL doğrulaması |
| `matlab_fig7_mpc_benchmark.png` | Kısıtlı Doğrusal MPC & Smith Predictor vs `Tip-1 P`, `P+VFF` (`P7 %39.3`, `P5 %78.6` kilit) ve `15-D PPO RL` |
| `matlab_fig8_simscape_torque_inertia.png` | Simscape Multibody 2-DOF CAD v10 tork/atalet analizi (`< 0.45 mN·m` Euler-Lagrange uyumu, `Pan 32.6x / Tilt 11.0x` tork marjı) |
| `matlab_fig9_kalman_dare_and_ilc_stability.png` | Kalman `dare()` Riccati (`ssot_params.json` v4.3'te `r_var = 5.1912`, `sigma_a = 596.41`; grafik son tam MATLAB koşumundan `sigma_a = 587.01`), Dart 2B ILC ve Basket 3B duyarlılık |
| `matlab_fig10_hil_test_result.png` | Hardware-in-the-Loop (Sanal Donanım / Mock HIL; gerçek STM32 testi bekleniyor) |

> **Not:** Gerçek donanım telemetri loglarından (`turret_fcs/logs/*.csv`) üretilen saha tanımlama figürleri depoda tutulmaz; güncel donanım logları toplandığında ilgili analiz betikleriyle yerelde yeniden üretilir.

![20 Derece Basamak Yanıtı](analysis/turret_fcs/figures/python/python_fig1_tuned_step_and_control_effort.png)

![Faz Düzlemi Portresi](analysis/turret_fcs/figures/python/python_fig2_tuned_phase_plane_portrait.png)

![Lissajous Devriye](analysis/turret_fcs/figures/python/python_fig3_tuned_lissajous_coverage.png)

![Balistik Karakteristik](analysis/turret_fcs/figures/python/python_fig4_tuned_ballistic_characteristics.png)

![Sabit Hedef Kilit Kararlılığı](analysis/turret_fcs/figures/python/python_fig5_sim_still_lock.png)

![Kalman Doğrulama](analysis/turret_fcs/figures/python/python_fig6_kalman_tracking_performance.png)

![P vs RL Final Benchmark](analysis/turret_fcs/figures/python/python_fig7_p_vs_rl_final_benchmark.png)

![Balistik ROC Eğrisi](analysis/turret_fcs/figures/python/python_fig8_ballistics_roc_optimization.png)

![Monte Carlo Dayanıklılık Analizi](analysis/turret_fcs/figures/python/python_fig9_robustness_monte_carlo.png)

![Güncel P vs P+VFF vs RL Karşılaştırması](analysis/turret_fcs/figures/python/python_fig10_current_p_pvff_rl_comparison.png)

![MATLAB Kök-Yer Eğrisi](analysis/turret_fcs/figures/matlab/matlab_fig1_stability_root_locus.png)

![MATLAB Bode ve Nyquist Analizi](analysis/turret_fcs/figures/matlab/matlab_fig2_stability_bode_nyquist.png)

![MATLAB Adım Tepkisi](analysis/turret_fcs/figures/matlab/matlab_fig3_stability_step_response.png)

![MATLAB Gürbüz Kontrol ve Z-Düzlemi Duyarlılık](analysis/turret_fcs/figures/matlab/matlab_fig4_robust_zdomain_sensitivity.png)

![MATLAB Describing Function Limit-Cycle Kanıtı](analysis/turret_fcs/figures/matlab/matlab_fig5_describing_function_limit_cycle.png)

![MATLAB Simulink ve Stateflow MIL Doğrulaması](analysis/turret_fcs/figures/matlab/matlab_fig6_simulink_mil_stateflow.png)

![MATLAB MPC ve Kontrolcü Benchmarkı](analysis/turret_fcs/figures/matlab/matlab_fig7_mpc_benchmark.png)

![MATLAB Simscape Multibody Tork ve Eylemsizlik Analizi](analysis/turret_fcs/figures/matlab/matlab_fig8_simscape_torque_inertia.png)

![MATLAB Kalman DARE, Dart ILC ve Basket 3B Duyarlılık](analysis/turret_fcs/figures/matlab/matlab_fig9_kalman_dare_and_ilc_stability.png)

![MATLAB HIL Testi](analysis/turret_fcs/figures/matlab/matlab_fig10_hil_test_result.png)

---

## 10. Hızlı Başlangıç

### 10.1 Gereksinimler

- Windows 10/11 x64
- Python 3.10, 3.11 veya 3.12
- STM32F401RE Nucleo-64 ve ST-Link
- Logitech C270 (veya uyumlu UVC kamera)
- Benewake TF-Luna ToF LiDAR
- 12 V adaptör, XL4015 6 V buck, servo/volan/solenoid güç katı

### 10.2 Otomatik kurulum

**Windows:**

```bash
git clone https://github.com/brkaysenturk/turret-multimission.git
cd turret-multimission
setup_env.bat
```

**Linux / macOS:**

```bash
git clone https://github.com/brkaysenturk/turret-multimission.git
cd turret-multimission
chmod +x setup_env.sh && ./setup_env.sh
```

`setup_env.bat` / `setup_env.sh` sırasıyla uygun Python'u seçer, gerekirse `venv` ortamını yeniden kurar, bağımlılıkları CPU-only PyTorch indeksiyle `pip install -e ".[all]"` (yalnızca çalışma zamanı için `pip install -e .`, eğitim/analiz/test için `.[train]`, `.[analysis]`, `.[test]`) şeklinde yükler, temel importları doğrular ve `python -B -m turret_fcs.webots_env` ile Webots kontrolcüleri için yerel `runtime.ini` dosyalarını oluşturur. Webots `runtime.ini` dosyalarını daha sonra tek başına yenilemek için `python -B -m turret_fcs.webots_env` komutunu çalıştırabilirsiniz.

### 10.3 Testler

```bash
venv\Scripts\python.exe -B -m pytest -q
```

165 otomatik test (`tests/platform/test_portability.py`, `tests/platform/test_stm32_c_firmware.py` host C firmware derleme/birim doğrulaması, `tests/platform/test_rl_ballistics_nan_guard.py` ve donanım kalibrasyon testleri dahil); P kontrolcü, Kalman aday geri oynatma, Kalman Velocity Feedforward (`VelocityFeedforward`), kilit/vuruş olasılığı, LiDAR kapılama ve duvar reddi, atış öncesi hedef kaybı iptali, 21-D 0-wrapper Equivariant FiLM PPO, kesintisiz devriye, `F` tuşu Kalman VFF geçişi, Webots tuning, 2 aşamalı Optuna kayıt defteri sözleşmesi, ağırlık yöneticisi (SHA256 bütünlük denetimi), Python/C ikili protokol başlığı ve `CONFIG` tutarlılığı, `turret_basket` (21-D FiLM RLTracker, 2-D saf RL balistik, `PRE_AIM -> READY -> ARMED` FSM, 3B kupa CCD, BasketManager eğik menzil trigonometrisi, telemetri, UART TX/RX, HUD) ve `turret_dart` (20-dilim hedefleme, 21-D statik/dönen FiLM tracker, 27-D sıfır-oracle Fire Policy, 8-D saf RL balistik ve sıfır-RK4/sıfır-ILC AST doğrulaması, 3B tahta CCD, FFT alt-piksel hizalamalı `post_frame` darbe tespiti, DartManager, telemetri, UART, HUD) sözleşmelerini donanım olmadan doğrular.

### 10.4 Sistemi başlatma

**Hava Savunma Tareti (Turret FCS):**

```bash
turret_fcs\main.bat
```

veya:

```bash
venv\Scripts\python.exe -m turret_fcs.main
```

**Bardak Basketi Görevi (Cup Basket Challenge):**

```bash
turret_basket\main.bat
```

veya:

```bash
venv\Scripts\python.exe -m turret_basket.main
```

**Dart Tahtası Görevi (Dartboard Bullseye Challenge):**

```bash
turret_dart\main.bat
```

veya:

```bash
venv\Scripts\python.exe -m turret_dart.main
```

İlk çalıştırmada `weights/best.pt` ve `weights/yolov8n.pt` yoksa GitHub Releases üzerinden otomatik indirilir. STM32 bulunamazsa sistem çevrimdışı devam eder; kamera bulunamazsa HUD uyarısı verilir ve görüntü döngüsü başlamaz.

### 10.5 Webots dijital ikizi

1. Webots 3B taret, bardak, kamera ve LiDAR varlıklarını tek komutla indirip `webots/worlds/` altına açın (veya GitHub Releases sayfasından `webots_assets.zip` dosyasını elle indirin):

   ```bash
   venv\Scripts\python.exe -m turret_fcs.weights --webots-only
   ```
2. Webots R2025a ile `webots/worlds/turret_fcs.wbt` (Hava Savunma), `webots/worlds/turret_basket.wbt` (Bardak Basketi) veya `webots/worlds/turret_dart.wbt` (Dart Tahtası) dosyasını açın.
3. Başlangıç modunu seçin:

   ```text
   WEBOTS_CONTROL_MODE=P     # hassas kilit
   WEBOTS_CONTROL_MODE=RL    # çevik takip
   ```

4. Hedef profilini `webots/balloon_profile.json` içindeki `active_profile` ile veya `WEBOTS_BALLOON_PROFILE` ortam değişkeniyle seçin (0-8).
5. Gözlem gecikmesini `WEBOTS_OBS_DELAY_S` (varsayılan 0.096 s / 3 kare), kutu titremesini `WEBOTS_BBOX_JITTER` (varsayılan 3.0 px) ile ayarlayabilirsiniz.
6. P kazancı için `webots/tuning_params.json` kullanılır; bu dosya üretim `CONFIG` değerini değiştirmez.
7. Webots `turret_fcs` oturumunda `P` modundayken `[F]` tuşuna basarak Kalman Velocity Feedforward'ı (VFF) anlık açıp kapatabilirsiniz.
8. Normal Webots açılışında hiçbir görev diske log yazmaz; yalnızca benchmark/Optuna ortam değişkenleri verildiğinde (`WEBOTS_TELEMETRY_ENABLED=1` veya `WEBOTS_TELEMETRY_PATH`, `CUP_TELEMETRY_CSV`, `DART_TELEMETRY_CSV`) telemetri kaydedilir.

### 10.6 Model ağırlıkları

```bash
venv\Scripts\python.exe -m turret_fcs.weights
```

Komut `best.pt` ve `yolov8n.pt` dosyalarını SHA256 doğrulamasıyla `weights/` altına indirir.

---

## 11. Operatör Kullanımı

### 11.1 Tuşlar

| Tuş | İşlev | Davranış |
| :---: | :--- | :--- |
| `ESC` / `Q` | Güvenli çıkış | Telemetriyi kapatır, dosyaları yazar, portları serbest bırakır |
| `SPACE` | Mandallı E-stop | Devriyeyi kapatır, FCS'yi sıfırlar, motorları merkeze indirir; tekrar basılınca devre dışı kalır |
| `M` | Mod değişimi | P (hassas kilit) ↔ RL (çevik takip) |
| `F` | Kalman VFF aç/kapat *(P modu)* | `P` modundayken Kalman Velocity Feedforward'ı darbesiz açar/kapatır |
| `P` | Devriye | Figure-8 arama modunu açar/kapatır |
| `R` | Filtre sıfırla | Takipçi, Kalman ve kontrolcü belleklerini temizler |
| `Y` | Atış onayı | Kilit, menzil ve minimum %25 vuruş olasılığı sağlanınca angajman başlatır |
| `N` | Kilidi bırak | FCS'yi sıfırlar, angajmanı iptal eder, aramaya döner |

**`turret_dart` ek operatör tuşları:** `1–6` hızlı hedef dilimi (`BULL`, `T20`, `D20`, `T19`, `T18`, `D16`), `T` konsoldan özel dilim/puan girişi (`T17`, `D12`, `60`, `32` vb.), `W` / `X` / `Z` yan rüzgar bozucusu (`+0.5` / `-0.5` / `0.0 m/s`), `R` filtre ve geri besleme sıfırlama (Webots'ta tahtayı yeniden konumlandırma).

**`turret_basket` & `mission_launcher.py` ek tuşları:** Basket Webots sahnesinde `R` kupayı yeni rastgele konuma taşır; çoklu görev başlatıcı `mission_launcher.py` içinde `F1` (`turret_fcs`), `F2` (`turret_basket`) ve `F3` (`turret_dart`) ile ortak kamera ve STM32 bağlantısı üzerinden canlı görev değiştirilir.

### 11.2 Tipik oturum

1. `turret_fcs\main.bat` ile sistemi açın; HUD'de kamera, STM32, LiDAR ve telemetri durumunu kontrol edin.
2. `P` ile devriye taramasını açın veya hedefi manuel olarak kadraja alın.
3. Hedef kutuda belirdiğinde HUD'de takip çizgisi, LEAD ibresi ve vuruş olasılığı görünür.
4. Kilit barı dolduğunda `TARGET LOCKED` mesajı gelir; `[Y]` ile atışı onaylayın.
5. Atış sonrası EVAL aşaması tamamlanana kadar bekleyin; gerekirse `N` ile hedefi bırakın.
6. Acil durumda `SPACE`; çıkışta `Q`.

### 11.3 HUD'de okunacaklar

- **Sol üst:** durum metni, LiDAR mesafesi, sinyal gücü ve açısal hata.
- **Sağ üst:** FPS göstergesi (kilit/atış anında gizlenir).
- **Üst orta:** `[P CONTROLLER]` veya `[RL CONTROLLER]` bannerı ve devriye durumu.
- **Merkez:** nişangah, kilit barı, `HIT PROBABILITY: %xx`.
- **Hedef üzerinde:** `TARGET` köşe kutusu, LEAD noktası ve takip çizgisi.
- **Alt:** operatör komut lejandı ve olay günlüğü.

---

## 12. Telemetri ve Analiz

### 12.1 Üretilen dosyalar

| Dosya | İçerik |
| :--- | :--- |
| `logs/turret_fcs/YYYY-MM-DD/telemetry_test_YYYYMMDD_HHMMSS.csv` | 35 kolonlu kare bazlı FCS telemetrisi (şema 2.1) |
| `logs/turret_fcs/YYYY-MM-DD/telemetry_test_YYYYMMDD_HHMMSS.meta.json` | Donanım, `CONFIG`, sütun şeması, git commit ve oturum özeti |
| `logs/turret_fcs/YYYY-MM-DD/telemetry_test_YYYYMMDD_HHMMSS_events.csv` | Zaman damgalı FCS taktiksel olaylar |
| `logs/turret_basket/YYYY-MM-DD/basket_telemetry_YYYYMMDD_HHMMSS.csv` | Basket görevi durum, menzil, kilit ve balistik telemetrisi |
| `logs/turret_dart/YYYY-MM-DD/dart_telemetry_YYYYMMDD_HHMMSS.csv` | Dart görevi hedef dilim, rüzgar/trim, kilit ve puan telemetrisi |

### 12.2 Analiz komutları

```bash
# Son telemetri kaydını incele
venv\Scripts\python.exe analysis\turret_fcs\logs\inspect_logs.py

# Kontrol ve kararlılık figürlerini üret
venv\Scripts\python.exe analysis\turret_fcs\comparison\plot_tuned_system.py

# Sistem tanımlama figürünü üret
venv\Scripts\python.exe analysis\turret_fcs\system\python\system_identification.py

# Kalman doğrulama figürünü üret
venv\Scripts\python.exe analysis\turret_fcs\kalman\generate_kalman_plots.py

# P vs RL benzetim benchmark'ını üret
venv\Scripts\python.exe analysis\turret_fcs\comparison\generate_benchmark_plots.py

# Mimari, akış ve donanım SVG şemalarını üret
venv\Scripts\python.exe -B analysis\generate_diagrams.py

# 2 aşamalı Optuna boru hattı ve Optuna Before/After panoları
venv\Scripts\python.exe -B analysis\run_optuna_pipeline.py
venv\Scripts\python.exe -B analysis\plot_webots_optuna_before_after.py

# Basket (7 figür) ve Dart (4 figür) analiz paketleri
venv\Scripts\python.exe -B analysis\turret_basket\run_all_basket_analyses.py
venv\Scripts\python.exe -B analysis\turret_dart\generate_dart_plots.py

# TurretEnv sysid profili uydurma ve gece boyu PPO taraması
venv\Scripts\python.exe -B analysis\turret_fcs\system\python\fit_turret_env_sysid.py
venv\Scripts\python.exe -B analysis\turret_fcs\controllers\rl\run_zero_wrapper_overnight.py
```

### 12.3 RL politikasını yeniden eğitme

```bash
# 350.000 adımlık (varsayılan) 15-D Simetrik PPO eğitimi
venv\Scripts\python.exe turret_fcs\rl\train_rl.py

# SB3 modelini bağımsız NumPy MLP'ye aktar
venv\Scripts\python.exe analysis\turret_fcs\controllers\rl\export_rl_policy.py
```

Eğitim çıktısı `turret_fcs/rl/models/` altına yazılır. Üretim çıkarımı `.npz` dosyasını kullanır; PyTorch veya Stable-Baselines3 kurulu olmasa da RL modu çalışır.

---

## 13. Dizin Yapısı

```text
turret-multimission/
├── .github/workflows/ci.yml          # Python 3.10-3.12 + Windows test, ruff ve ARM GCC firmware matrisi
├── analysis/                         # Üç görev için doğrulama, benchmark, log ve figür araçları
│   ├── README.md                     # Analiz paketi dizini
│   ├── optuna_registry.py            # 6 Optuna çalışmasının ortak SSOT arama uzayı kayıt defteri
│   ├── run_optuna_pipeline.py        # 2 aşamalı (Python TPE -> Webots TPE) Optuna orkestratörü
│   ├── plot_webots_optuna_before_after.py # 6 çalışma Before/After + yakınsama panosu üreticisi
│   ├── static_tracker_scoring.py     # Basket ve Dart 1. aşama takipçileri için ortak maliyet motoru
│   ├── thesis_style.py               # Ortak 300 DPI IEEE / tez Matplotlib stili
│   ├── generate_diagrams.py          # Üç görev için tek noktadan SVG mimari/akış/donanım üreteci
│   ├── turret_fcs/                   # FCS Python & MATLAB analiz betikleri, sysid, gece PPO taraması ve figürler
│   ├── turret_basket/                # Basket 7 adet 300 DPI figür ve Optuna analizleri
│   └── turret_dart/                  # Dart 4 adet 300 DPI figür üreticisi (`generate_dart_plots.py`)
├── docs/                             # Üç görev için teknik dokümantasyon, CAD ve SVG varlıkları
│   ├── README.md                     # Dokümantasyon dizini
│   ├── turret_fcs/                   # FCS firmware, reproducibility, CAD ve SVG varlıkları
│   ├── turret_basket/                # Basket kılavuzları ve SVG varlıkları
│   └── turret_dart/                  # Dart kılavuzu, SVG varlıkları ve basılabilir şablonlar (printables/)
├── logs/                             # Merkezi saha telemetri logları (turret_fcs, turret_basket, turret_dart / YYYY-MM-DD)
├── main.bat                          # Tek pencerede canlı görev geçişli başlatıcı (F1/F2/F3)
├── mission_launcher.py               # Ortak kamera + STM32 üzerinde F1/F2/F3 canlı mod değiştirici
├── stm32/                            # Tüm 3 görev için tek ortak STM32F401RE firmware (turret_multimission.bin)
├── tests/                            # Kategorize testler (fcs, basket, dart, platform, webots)
├── turret_fcs/                       # Görev 1: Hava Savunma Atış Kontrol Sistemi
│   ├── main.bat                      # Gerçek zamanlı FCS başlatıcı
│   ├── config.py                     # FCS SSOT konfigürasyonu
│   ├── main.py                       # Ana çalışma döngüsü
│   ├── fcs_manager.py                # FCS karar çekirdeği
│   ├── ballistics.py                 # 1.2 g karesel sürüklemeli RK4 süper-elevasyon çözücüsü
│   ├── p_controller.py               # Tip-1 P kontrolcü
│   ├── rl_controller.py              # PPO RL kontrolcü (`equivariant_film_v1` + 4-kadran Klein)
│   ├── velocity_ff.py                # Kalman Velocity Feedforward (VFF)
│   ├── kalman_filter.py              # CV Kalman + aday geri oynatma
│   ├── lock_manager.py               # Dinamik kilit + vuruş olasılığı
│   ├── engagement.py                 # 5 aşamalı angajman FSM + hedef kaybı iptali
│   ├── target_selector.py            # Hedef seçimi ve önceliklendirme
│   ├── camera_thread.py              # Sıfır gecikmeli kamera thread'i
│   ├── fcs_comm.py                   # STM32 115200 Baud ikili protokol
│   ├── protocol.py                   # PC-STM32 ortak sözleşme
│   ├── fcs_hud.py                    # MIL-STD taktik HUD
│   ├── presenter.py                  # HUD sunum katmanı
│   ├── telemetry.py                  # Telemetri şeması 2.1
│   ├── patrol_generator.py           # Figure-8 devriye yörüngesi
│   ├── weights.py                    # YOLO ağırlık ve Webots varlık yöneticisi
│   ├── webots_env.py                 # Çapraz platform Webots/venv/`runtime.ini` çözümleyicisi
│   ├── rl/                           # Gymnasium ortamı, `symmetric_policy.py`, `sysid_profile.py`, eğitim ve modeller
│   └── yolo/                         # Veri toplama ve etiketleme araçları
├── turret_core/                      # Üç görev arasında paylaşılan çekirdek altyapı
│   ├── paths.py                      # Proje/çalışma zamanı kök dizini çözümleyicisi
│   ├── webots_env.py                 # Çapraz platform Webots/venv/`runtime.ini` çözümleyicisi
│   ├── protocol.py                   # PC-STM32 ortak ikili protokol sabitleri
│   ├── protocols.py                  # Kamera, dedektör, takipçi ve haberleşme arayüzleri
│   ├── camera_thread.py              # Sıfır gecikmeli çoklu-platform kamera iş parçacığı
│   ├── comm.py                       # STM32 seri haberleşme tabanı ve ortak tutamaç
│   ├── rl_tracker.py                 # 21-D 0-wrapper Equivariant FiLM PPO takipçi tabanı
│   ├── engagement.py                 # Ortak auto PRE_AIM -> READY -> ARMED atış FSM tabanı
│   ├── hud.py                        # Ortak HUD çizim ilkelleri ve taban sınıfı
│   ├── telemetry.py                  # Tamponlu CSV telemetri taban sınıfı
│   ├── weights.py                    # YOLO ağırlık ve Webots varlık indirici
│   ├── models.py                     # Kanonik RL politika yolu çözücü (`fcs_tracker_policy.npz`)
│   └── models/                       # Paylaşılan görsel kilit politikası (`fcs_tracker_policy.npz`)
├── turret_basket/                    # Görev 2: Bardak İçi Dart Basket Görevi (Cup Basket Challenge)
│   ├── main.bat                      # Basket görevi başlatıcı
│   ├── config.py                     # Basket SSOT konfigürasyonu (1.2 g dart, 0.0570 m paralaks)
│   ├── main.py                       # Basket ana döngüsü
│   ├── basket_manager.py             # Basket karar çekirdeği (eğik menzil sin/cos + auto PRE_AIM)
│   ├── rl_tracker.py                 # Cup Mouth Tracker (21-D FiLM CAPSPPO, `cup_tracker_policy.npz`)
│   ├── rl_ballistics.py              # Saf RL Balistik (2-128-128-2 Direct PPO, sıfır RK4)
│   ├── engagement.py                 # Basket atış FSM
│   ├── basket_comm.py                # Basket STM32 UART iletişimi
│   ├── protocol.py                   # Basket PC-STM32 ortak protokol sözleşmesi
│   ├── basket_hud.py                 # Basket taktik HUD
│   ├── presenter.py                  # Basket sunum katmanı
│   ├── telemetry.py                  # Basket oturum ve olay telemetrisi
│   ├── rl/                           # Kupa takip/balistik Gymnasium ortamları ve modeller
│   └── yolo/                         # Bardak tespit modeli (CupDetector)
├── turret_dart/                      # Görev 3: Dart Tahtası 20-Dilim & Bullseye Görevi
│   ├── main.bat                      # Dart görevi başlatıcı
│   ├── config.py                     # Dart SSOT konfigürasyonu (insan sınıfı yasaklı, 1.25 g)
│   ├── main.py                       # Dart ana döngüsü
│   ├── dartboard_targets.py          # 38 cm 20-dilim hedef geometrisi ve 2B puanlama (SSOT)
│   ├── dart_manager.py               # Dart karar çekirdeği + 27-D fire tetikleme & FFT skorlama
│   ├── rl_tracker.py                 # 21-D statik/dönen FiLM CAPSPPO takipçileri
│   ├── rl_fire.py                    # 27-D sıfır-oracle Klein-4 bağımsız ateşleme politikası
│   ├── rl_ballistics.py              # 8-D Saf RL Balistik (sıfır RK4 / sıfır ILC) + atış-arası geri bildirim
│   ├── engagement.py                 # Dart atış FSM
│   ├── dart_comm.py                  # Dart STM32 UART iletişimi
│   ├── protocol.py                   # Dart PC-STM32 ortak protokol sözleşmesi
│   ├── dart_hud.py                   # Dart taktik HUD (hedef dilim, rüzgar, fire prob & trim)
│   ├── presenter.py                  # Dart HUD sunum katmanı
│   ├── telemetry.py                  # Dart oturum, rüzgar/trim ve puan telemetrisi
│   ├── rl/                           # Dartboard takip/ateşleme/balistik RL ortamları ve modeller
│   └── yolo/                         # Hibrit CV + YOLO DartDetector & FFT hizalamalı darbe tespiti
├── webots/                           # Webots R2025a Dijital İkiz
│   ├── worlds/
│   │   ├── turret_fcs.wbt            # Hava savunma simülasyon dünyası
│   │   ├── turret_basket.wbt         # Bardak basketi simülasyon dünyası
│   │   ├── turret_dart.wbt           # 1:1 dokulu 38 cm dart tahtası simülasyon dünyası
│   │   └── textures/                 # Webots tahta dokusu (dartboard_38cm.png)
│   ├── controllers/
│   │   ├── webots_turret_fcs/        # Hava savunma dijital ikiz denetleyicisi (ZOH 30 ms lag)
│   │   ├── webots_turret_basket/     # Bardak basketi temas fiziği denetleyicisi
│   │   ├── webots_turret_dart/       # Dart tahtası 3B CCD puanlama denetleyicisi
│   │   └── balloon_mover/            # Dinamik hedef balon hareketlendiricisi
│   ├── balloon_profile.json          # 9 hedef manevra profili (0-8)
│   └── tuning_params.json            # Webots-only P kazanç ayarları
├── weights/                          # YOLO model ağırlıkları (best.pt, yolov8n.pt)
├── .clang-format                     # STM32 C kod biçimlendirme ayarları
├── .editorconfig                     # Editör satır sonu ve girinti kuralları
├── .env.example                      # Yerel ortam değişkeni şablonu
├── setup_env.bat                     # Windows sanal ortam ve paket kurulumu
├── setup_env.sh                      # Linux/macOS sanal ortam ve paket kurulumu
├── pyproject.toml                    # Paket ve pytest yapılandırması
├── pyrightconfig.json                # Pyright tip ve modül yolu yapılandırması
├── ruff.toml                         # Ruff lint yapılandırması
├── CITATION.cff                      # Akademik atıf üstverisi
├── CHANGELOG.md                      # Sürüm ve değişiklik geçmişi
├── AGENTS.md                         # Teknik hafıza ve mimari kararlar arşivi
├── README.md                         # Proje ana dokümantasyonu
└── LICENSE                           # MIT
```
---

## 14. Dokümantasyon ve Proje Hafızası

- [Proje Teknik Hafızası & Karar Günlüğü (AGENTS.md)](AGENTS.md)
- [Değişiklik Geçmişi (CHANGELOG.md)](CHANGELOG.md)
- [Analiz ve Doğrulama Araçları](analysis/README.md) ([FCS](analysis/turret_fcs/README.md) | [Basket](analysis/turret_basket/README.md))
- [Teknik Dokümantasyon Dizini](docs/README.md)
- [FCS Firmware Kılavuzu](docs/turret_fcs/firmware.md): STM32CubeIDE kurulumu, pinout, flaşlama ve güvenlik bekçileri.
- [FCS Tekrar Üretilebilirlik Kılavuzu](docs/turret_fcs/reproducibility.md): testler, RL eğitimi, benchmark ve figür üretimi.
- [Basket Görevi Kılavuzu](docs/turret_basket/README.md): Cup Basket Challenge görevi mimarisi ve çalıştırma.
- [Basket Firmware Kılavuzu](docs/turret_basket/firmware.md): Basket STM32 yapılandırması ve pinout.
- [Basket Tekrar Üretilebilirlik Kılavuzu](docs/turret_basket/reproducibility.md): Basket ortamı, Optuna TPE eğitimi ve doğrulama.
- [Dart Görevi Kılavuzu](docs/turret_dart/README.md): 20-dilim hedefleme, 2B rüzgar telafisi (ILC) ve FFT darbe tespiti.

---

## 15. Lisans ve Telif Hakkı

Bu proje [MIT Lisansı](LICENSE) kapsamında lisanslanmıştır. Yıldız Teknik Üniversitesi Kontrol ve Otomasyon Mühendisliği Bölümü Bitirme Çalışması ve Tasarım Projesi kapsamında geliştirilmiştir.

```bibtex
@misc{turret_fcs_2026,
  author = {Senturk, Berkay},
  title = {Modular Autonomous Turret Platform (Turret Multi-Mission)},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/brkaysenturk/turret-multimission}}
}
```

### Güvenlik ve etik kullanım

- Sistem yalnızca akademik araştırma, kontrol teorisi doğrulaması ve güvenli sünger dart hedefleri için tasarlanmıştır.
- Gömülü yazılımda fiziksel ateşleme `ENABLE_PHYSICAL_FIRE` derleme anahtarıyla kontrol edilir (kuru tezgâh testleri için `0`, kontrollü laboratuvar atış denemeleri için `1`).
- İnsanlara, canlı hedeflere veya yetkisiz nesnelere karşı kullanılamaz.
- Donanım testleri E-stop, 300 ms heartbeat ve 800 ms IWDG koruması altında yapılmalıdır.
- Sistem bir güvenlik sertifikasyonu değildir; askeri/operasyonel kullanım için ayrı bir emniyet ve uygunluk süreci gerekir.
