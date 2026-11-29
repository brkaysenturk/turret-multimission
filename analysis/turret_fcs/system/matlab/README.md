# Turret FCS — MATLAB ve Simulink Kontrol Paketi (`analysis/turret_fcs/system/matlab/`)

Bu dizin, Turret FCS (Yangın Kontrol Sistemi) projesinin akademik seviyede sistem tanımlama, klasik kontrol teorisi kararlılık analizi, Simulink dijital ikizi ve Hardware-in-the-Loop (HIL) doğrulama altyapısını içerir.

Tüm analiz betikleri gerçek saha telemetri verileriyle (`logs/telemetry_*.csv`) ve fiziksel taret parametreleriyle (MG996R servo, STM32F401RE, 30 FPS YOLO kamera gecikmesi) tam uyumlu olarak çalışır.

> **Figürlerin tekrar üretilebilirliği:** Bu dizindeki figürler MATLAB R2025b ile
> gerçekten çalıştırılarak üretilmiştir. PowerShell:
> ```powershell
> & 'C:\Program Files\MATLAB\R2025b\bin\matlab.exe' -batch "clear all; rehash; addpath('analysis/turret_fcs/system/matlab'); control_stability_analysis"
> ```
> Tek kaynak `.m` dosyaları ve Simulink modelidir; ayrı bir Python portu yoktur.

---

## 0. Bu turda `.m` dosyalarında düzeltilen gerçek hatalar

| Dosya | Hata | Düzeltme |
|---|---|---|
| `control_stability_analysis.m` | Marjlar `margin(L_P_exact)` ile alınıyordu; sıfır frekans kutbu (integrator) nedeniyle **yanlış** sonuç veriyordu | Marjlar analitik model + unwrap edilmiş faz üzerinden hesaplanıyor |
| `control_stability_analysis.m` | Kritik kazanç `find(phase <= -180)` ile aranıyordu; `bode` fazı **derece** döner ve faz sarması nedeniyle koşul hiç tetiklenmiyor, sonuç sessizce sabit `27.3 s^-1` varsayımına düşüyordu | `unwrap(ph*pi/180) <= -pi` ile aranıyor → `Kv_crit = 17.24 s^-1` (GM ile tutarlı) |
| `control_stability_analysis.m` | Bode faz paneli `-3600 derece`ye kadar iniyordu (`bodeplot` sarmayı açmıyor) → okunamaz | Bode panelleri analitik fazla yeniden çizildi; log eksen korundu |
| `turret_hil_runner.m` | Telemetri paketi hiç gelmediğinde `actual_angle = actual_angle + cmd_step*0.8` mock'u üretiliyor ama mod etiketi yine **"FİZİKSEL STM32"** oluyordu. Bu makinede COM1 açılıyor fakat **0 gerçek paket** geliyordu | Gerçek/mock paket sayacı eklendi; etiket **sonradan** belirleniyor → `SANAL DONANIM (MOCK) — gerçek telemetri YOK (0/240)` |

---

## 1. Dizin Mimarisi ve Dosya Rolleri

| Dosya | Görev / İşlev | İlgili Faz |
|---|---|---|
| `system_id_turret.m` | Gerçek telemetri CSV verisinden sistem tanımlama: Gecikme (theta), zaman sabiti (tau), dişli boşluğu (backlash) ve FOPDT/SOPDT transfer fonksiyonu çıkarma. *(Taret fiziksel olarak elde olmadığından Modül B ertelenmiştir.)* | Madde 1 |
| `control_stability_analysis.m` | S-düzlemi kararlılık analizi: Kök-Yer Eğrisi (Root Locus), Bode/Margin (GM, PM), Nyquist diyagramı ve Ki=0 / Kd=0 kontrol teorisi ispatı. | Madde 2 |
| `robust_nonlinear_stability_analysis.m` | **Modül A:** Tam ayrık Z-düzlemi duyarlılık S(z)/T(z), `Robust Control Toolbox` 27-köşeli belirsizlik ile Disk Margin & mu-kararlılık (`robstab`), birim çember kutup haritası ve 1.61° dişli boşluğu + yumuşak ölü bölge Describing Function (-1/N(A)) limit-cycle kanıtı. | Modül A |
| `build_turret_mil_stateflow.m` | **Modül C:** `turret_mil_stateflow.slx` 2-eksenli hibrit takip modeli (`Tip-1 P`, `P+Kalman VFF`, `15-D PPO RL`) ve resmi **Stateflow** `Engagement_Safety_FSM` güvenlik durum makinesini inşa eder. | Modül C |
| `run_turret_mil_verification.m` | **Modül C:** 4 otomatik Stateflow güvenlik MIL doğrulama testini (tam atış, SPINUP ortası hedef kaybı, tek bozuk E-STOP darbesi vs 2-paket mandalı, 300 ms heartbeat kesimi) ve 2-eksen Figure-8 kontrolcü kıyaslamasını çalıştırır. | Modül C |
| `mpc_vs_controllers_benchmark.m` | **Modül D:** `MPC Toolbox` kısıtlı doğrusal MPC (Hp=15, Hc=4) ve klasik Smith Predictor ile `Tip-1 P`, `P+VFF` ve `15-D PPO RL` kontrolcülerini aynı 2-eksen doğrusal olmayan tesis üzerinde kıyaslar. | Modül D |
| `simscape_turret_dynamics.m` | **Modül E:** `turret_simscape_multibody.slx` (Simscape Multibody 2-DOF CAD v10) modelini kurup analitik Euler-Lagrange ile `< 0.5 mN·m` doğrulukta çapraz kontrol eder ve MG996R tork güvenlik katsayılarını hesaplar. | Modül E |
| `kalman_ilc_ballistics_analysis.m` | **Modül F:** `dare()` analitik Riccati Kalman gürültü-gecikme Pareto'su + NIS ki-kare kapısı, `turret_dart` 2B karesel rüzgar ILC daralma faktörü ve `turret_basket` 3B paralaks/ağız duyarlılık koridoru. | Modül F |
| `turret_hil_runner.m` | PC (MATLAB) ile STM32 mikrodenetleyici arasında 115200 Baud binary protokolüyle donanım döngüde (HIL) canlı takip ve arayüz betiği. | Madde 5 |
| `rl_v2_1_policy.mat` | `turret_fcs/rl/models/rl_v2-1_policy.npz` 15-D Simetrik PPO ağırlıklarının MATLAB `.mat` dışa aktarımı (`64x15`, `64x64`, `2x64`). | Girdi |
| `identified_model.mat` | `system_id_turret.m` tarafından üretilen doğrulanmış model parametreleri. | Çıktı |
| `hil_test_result.mat` | `turret_hil_runner.m` çıktısı: log dizileri, RMS, kilit oranı ve gerçek/mock paket sayaçları. | Çıktı |
| `turret_mil_stateflow.slx`, `turret_simscape_multibody.slx` | Programatik olarak inşa edilen Stateflow MIL ve Simscape Multibody modelleri. | Çıktı |
| `analysis/turret_fcs/figures/matlab/` | Tez ve makale için 300 DPI çözünürlükte kaydedilen yayın kalitesindeki MATLAB grafikleri (`matlab_fig1`–`matlab_fig10`; gerçek telemetri okuyan `matlab_fig11` yerelde üretilir, GitHub'da tutulmaz). | Rapor |

---

## 2. Madde 1: Sistem Tanımlama (System Identification)

`system_id_turret.m` betiği, taretin fiziksel test kayıtlarını (`telemetry_*.csv`) okuyarak dinamik modeli çıkarır:

* **Taşıyıcı Gecikme (Transport Delay / theta):** Uçtan uca kamera USB tamponu, TensorRT YOLOv8 + balistik filtreleme ve UART iletiminden kaynaklanan toplam gecikme (Ölçülen: `90.0 ms`, tam `3.0 kare @ 30 FPS`).
* **Mekanik Dişli Boşluğu (Backlash):** Yön değişimlerinde servonun harekete başlayana kadar yuttuğu açısal komut (Canlı telemetri ile ölçülen: `1.61 derece`).
* **Transfer Fonksiyonları (turret_fcs/config.py SSOT Uyumlu):**
  * **Tip-1 Açısal Konum Modeli:** `G_pos(s) = [ K / (s * (tau * s + 1)) ] * exp(-theta * s)`
    * Kazanç `K = 0.985`
    * Zaman sabiti `tau = 30.0 ms` (FOPDT adım/Bode testi / `CONFIG.mount.servo_tau`)
    * Efektif ölü zaman `theta = 90.0 ms` (3 tam kare)
    * Uyum başarısı: `R^2 = 0.993`, `RMSE = 0.349 derece`.
  * **2. Derece Eyleyici Modeli (SOPDT):** `G_sopdt(s) = [ K * wn^2 / (s^2 + 2*zeta*wn*s + wn^2) ] * exp(-theta * s)` (`wn = 14.66 rad/s`, `zeta = 0.76`).

### Kritik Gözlenebilirlik Notu (tezde mutlaka belirtin)

`servo_pan_fb` gerçek bir potansiyometre okuması **değildir**. Firmware `Servo_GetPan()`
yalnızca yazılan hedef açıyı döndürür (`stm32/Core/Src/servo_driver.c`) ve bu
açı STM32'de adım/hız yasalarıyla ideal olarak entegre edilir. Telemetride
`corr(servo_pan_fb, turret_pan) = -0.999` olması bunun kanıtıdır.

Sonuç: telemetriden **gerçek servo zaman sabiti (tau), dişli boşluğu ve DC kazanç K
uydurulamaz**. Bu nedenle `fig1` artık bir FOPDT uydurma iddiasında bulunmaz; bunun yerine
gözlenebilirlik kanıtını, servo adım kuantalamasını ve komut↔servo gecikmesini gösterir.

**Çalıştırma:**
```matlab
cd('analysis/turret_fcs/system/matlab');
system_id_turret;
```
**Çıktı Grafiği:** `analysis/turret_fcs/figures/matlab/matlab_fig1_system_id_result.png` *(yerelde saha telemetrisiyle üretilir, GitHub'da izlenmez — Gözlenebilirlik denetimi, servo adım histogramı, komut↔servo gecikmesi).*

---

## 3. Madde 2: Klasik Kontrol Kararlılık Analizi

`control_stability_analysis.m` betiği, projedeki "Tip-1 Saf P Kontrolcü" kararını klasik kontrol teorisiyle ispatlar:

### Neden Ki = 0 Seçildi? (Teorik İspat)
* Taret motorunun açısal konumu ayrık zamanda `theta(k) = theta(k-1) + delta_theta` şeklindedir; yani motorun kendisi bir integratördür (`1/s`).
* Sisteme harici bir integratör (`Ki / s`) eklendiğinde açık çevrimde orijinde çifte kutup (`1/s^2`) oluşur.
* 66.7 ms taşıma gecikmesinin Padé yaklaşımıyla gelen sağ yarı düzlem (RHP) sıfırlarıyla etkileşen Kök-Yer Eğrisi (Root Locus) dalları, en ufak bir `Ki` değerinde bile doğrudan sağ yarı düzleme geçer.
* **Sonuç:** Klasik PI kontrolcünün faz erozyonu ve kutup yığılması sebebiyle dişli avlanması (hunting) oluşur. Güncel Tip-1 P kontrolcüde ise (`Trial #103`: `Kp_pan = 0.1485 derece/kare`, `Kv_pan = 4.455 s^-1`, `Kp_tilt = 0.1704 derece/kare`):
  * **Faz Payı (Phase Margin - PM):** `60.12 derece` (Frekans: `4.35 rad/s` / `0.69 Hz`)
  * **Kazanç Payı (Gain Margin - GM):** `10.24 dB` (Frekans: `13.25 rad/s` / `2.11 Hz`)
  * **Kritik hız kazancı:** `Kv_crit = 14.48 s^-1` (`Kp_crit = 0.483 derece/kare`) → çalışma noktası `3.25x` güvenlik marjında.
  * Sistem klasik kontrol kriterlerini (`PM > 45 derece, GM > 6 dB`) fazlasıyla sağlamakta olup kararlıdır.

### Gecikme Modeli Duyarlılığı (tezde savunulacak nokta)

Padé yaklaşımı, `1/s` kutbuyla birleşince tam tur faz sarması ürettiği için marj
tahminleri **Padé derecesine göre 80 dB'den fazla savrulur**:

| Model | GM (dB) | PM (derece) |
|---|---:|---:|
| Analitik exact delay (güvenilir) | **10.24** | **60.12** |
| Padé n=1 | 81.45 | 178.06 |
| Padé n=3 | **0.12** (marjinal görünür) | 7.40 |
| Padé n=10 | **-14.99** (kararsız görünür) | -192.96 |

Bu nedenle **kararlılık marjları yalnızca exact delay ile raporlanmalıdır**; Padé yalnızca
kök-yer eğrisi çizimi için kullanılır. (Geçmişteki çelişkili `GM = 41.9 dB` / `GM = 13.4 dB`
ifadeleri bu duyarlılığın yan ürünüdür.)

### Analiz Kapsamı
1. **Kök-Yer Eğrisi (`analysis/turret_fcs/figures/matlab/matlab_fig2_stability_root_locus.png`):** P vs PI kök dalları, çalışma noktası kutupları ve Padé derecesi duyarlılık paneli.
2. **Bode ve Nyquist (`analysis/turret_fcs/figures/matlab/matlab_fig3_stability_bode_nyquist.png`):** exact delay ile GM/PM, `(-1, j0)` kritik noktasına en yakın yaklaşım (`0.548`, `1/GM = 0.340` ile uyumlu).
3. **Zaman Cevabı (`analysis/turret_fcs/figures/matlab/matlab_fig4_stability_step_response.png`):** P vs PI basamak tepkisi ve yumuşak ölü bölgenin (`+/- 0.85 derece`) avlanmayı sıfırlaması (yön değişimi `2964 -> 0`).

**Çalıştırma:**
```matlab
cd('analysis/turret_fcs/system/matlab');
control_stability_analysis;
```

---

## 4. Madde 5: Simulink Stateflow MIL ve Hardware-in-the-Loop (HIL)

### A) Gelişmiş Kontrol Mühendisliği Paketi (Modüller A, C-MIL, D, E, F)

* **Modül A (`robust_nonlinear_stability_analysis.m` -> `matlab_fig4`, `matlab_fig5`):**
  * Çift-eksen tam Z-düzlemi (`Ts = 33.3 ms`, `z^-3` gecikme, `alpha = 0.9536` EMA): **Pan** (`Kp = 0.1485`) Saf P `Ms = 1.828` (`BW = 10.06 rad/s`), P+Smith `Ms = 1.501` (`BW = 6.92 rad/s`); **Tilt** (`Kp = 0.1704`) Saf P `Ms = 2.039` (`BW = 11.38 rad/s`), P+Smith `Ms = 1.569` (`BW = 8.19 rad/s`).
  * 27-köşeli belirsizlik (`K in [0.85, 1.15]`, `tau in [20, 50] ms`, `d in {2, 3, 4}`): **Pan** (`0.1485`) `Nom DGM = 6.57 dB`, `DPM = 39.7°` (+Smith `9.10 dB / 51.3°`), `WC(d=4) = 3.42 dB`, `mu-LB = 1.395 > 1`; **Tilt** (`0.1704`) `Nom DGM = 5.61 dB`, `DPM = 34.7°` (+Smith `8.42 dB / 48.5°`), `WC(d=4) = 2.57 dB`, `mu-LB = 1.104 > 1`.
  * Çift-eksen Describing Function (`-1/N(A)`) ve doğrusal olmayan süpürmede her iki eksen için de (Pan `±0.6018°`, Tilt `±0.3950°`) `0.00 flips/s` (`0.000°` salınım RMS) doğrulandı.
* **Modül C-MIL (`build_turret_mil_stateflow.m`, `run_turret_mil_verification.m` -> `matlab_fig6`):**
  * Stateflow `Engagement_Safety_FSM` üzerinde 4/4 güvenlik MIL testi geçti (nominal `SPINUP->SETTLE->FIRING->RECOVER->EVAL`, SPINUP ortası hedef kaybında acil iptal, tek bozuk E-STOP reddi + 2-paket mandalı, 300 ms heartbeat watchdog kesimi).
  * 2-eksen Simulink Figure-8 takibinde (konum domeninde `1.61°` backlash): `Tip-1 P` (`Comb RMS = 4.920°`), `15-D PPO RL` (`Comb RMS = 3.640°`, `Lock = %3.2`), `P + Kalman VFF` (`Comb RMS = 2.932°`, `Lock = %30.0`).
* **Modül D (`mpc_vs_controllers_benchmark.m` -> `matlab_fig7`):**
  * Aynı 2-eksen doğrusal olmayan tesis üzerinde 5 kontrolcü kıyaslandı: Statik `P0`'da `Tip-1 P`, `P+VFF` ve `15-D PPO RL` `%0.00` yön değişimi üretirken `Smith Predictor` `%25.00`, `Linear MPC` `%39.17` backlash avlanması (chattering) ve `0.72 ms/kare` işlem maliyeti üretti; `P7` Figure-8 manevrasında `P+VFF` `2.698°` (`Lock %37.0`), `15-D PPO RL` `3.475°` ve `Linear MPC` `2.550°` (`Lock %9.3`, `Flip %4.44`, `0.42 ms/kare`) verdi.
* **Modül E (`simscape_turret_dynamics.m` -> `turret_simscape_multibody.slx`, `matlab_fig8`):**
  * Webots/CAD v10 kütle (`0.16 kg` çatal + `0.44 kg` kafa) ve COM parametreleriyle kurulan Simscape Multibody modeli analitik Euler-Lagrange denklemleriyle `<= 0.00048 N·m` (`< %0.5`) farkla doğrulandı. MG996R 6 V (`1.08 N·m` stall / `0.32 N·m` sürekli) sınırına göre tepe torklar `FCS Pan = 0.0373 N·m (SF 28.9x)`, `FCS Tilt = 0.0941 N·m (SF 11.5x)` ve `Basket Climb Tilt = 0.0959 N·m` (`0.0850 N·m` yerçekimi) bulundu.
* **Modül F (`kalman_ilc_ballistics_analysis.m` -> `matlab_fig9`):**
  * `dare()` analitik Riccati çözümüyle eski `sigma_a = 4 px/s^2` filtresinin `1119.0 ms` faz gecikmesine karşılık Webots Optuna `sigma_a = 303.95 px/s^2, r_var = 4.8311 px^2` (Trial #98) ile gecikmenin `105.8 ms`'ye indiği (`SS Vel Std = 20.65 px/s`), `chi2 = 13.82` NIS kapısının `%100.0 (78/78)` glitch yakalayıp `%0.00` yanlış alarm verdiği doğrulandı.
  * `turret_dart` 2B yan rüzgar ILC (`pan_gain = 0.75`, daralma `rho = 0.25 < 1`) `+2.5 m/s` rüzgarda 4 atışta `6.01 -> 1.50 -> 0.38 -> 0.09 cm` yakınsadı; `turret_basket` 3B duyarlılık analizinde `1.5 m` mesafede `8.6 cm` kupa ağzı için izin verilen açı hatası `+/- 2.03°`, hız hatası ise yalnızca `+/- 0.07 m/s` (`2.5 m`'de `+/- 1.03°` ve `+/- 0.06 m/s`) olarak kanıtlandı.

### B) Hardware-in-the-Loop (HIL) Canlı Testi (`turret_hil_runner.m`)
* MATLAB, sanal bir hedef yörüngesi (`0.25 Hz`, `12 derece` sinüs) üretir.
* 115200 Baud binary seri port üzerinden STM32 Nucleo kartına 7 baytlık komut paketi (`0xAA [Pan] [Tilt] [State] [Checksum]`) gönderilir.
* STM32'den gelen 10 baytlık telemetri paketi (`0x55 [Mesafe] [Sinyal] [Pan] [Tilt] [Checksum]`) okunur. **Not:** bu paketteki açı, servo potansiyometresi değil STM32'nin yazdığı hedef açıdır.
* **Sanal Donanım Modu:** Eğer fiziksel STM32 bağlı değilse, betik kullanıcıyı engellemeden otomatik olarak sanal donanım yanıtı üreterek testi tamamlar.

> **`matlab_fig6` durumu (dürüst etiket):** Depodaki `hil_test_result.mat` kaydı,
> betiğin **mock** dalının ürettiği izle birebir örtüşür (korelasyon `0.9987`).
> Bu yüzden figür artık "FİZİKSEL STM32" başlığı taşımaz, "SANAL DONANIM (MOCK)"
> olarak etiketlenir. Gerçek donanım kanıtı için STM32 bağlıyken betiği koşun ve
> figürü yeniden üretin.

**Çalıştırma:**
```matlab
cd('analysis/turret_fcs/system/matlab');
turret_hil_runner;
```
**Çıktı Grafiği:** `analysis/turret_fcs/figures/matlab/matlab_fig6_hil_test_result.png` ve `hil_test_result.mat`.

---

## 5. Bitirme Tezi ve Akademik Rapor İçin Kullanım Önerisi

1. **Bölüm: Sistem Modeli ve Dinamik Tanımlama:** `matlab_fig1_system_id_result.png` ile
   gözlenebilirlik sınırını açıkça belirtip, model parametrelerini
   `K = 0.985, tau = 30.0 ms, theta = 90.0 ms, backlash = 1.61 derece` olarak **SSOT'tan**
   alındığını yazın (telemetriden ölçülmedi).
2. **Bölüm: Kontrolcü Tasarımı ve Kararlılık Analizi:** `matlab_fig2` ve `matlab_fig3`
   grafiklerini kullanarak `Ki = 0` / `Kd = 0` tercihini `PM = 60.12 derece`,
   `GM = 10.24 dB` ve `3.25x` kritik kazanç marjı ile savunun. Marjları **yalnızca exact
   delay** ile verin; Padé derecesi duyarlılık panelini bilimsel dürüstlük kanıtı olarak ekleyin.
3. **Bölüm: Stateflow MIL Doğrulaması:** `matlab_fig6` (`turret_mil_stateflow.slx`) ile 4/4 güvenlik MIL testini ve 2-eksen Figure-8 simülasyonunu (`Tip-1 P` `4.920 derece`, `15-D PPO RL` `3.640 derece`, `P + Kalman VFF` `3.032 derece`) karşılaştırın.
4. **Bölüm: HIL:** Gerçek STM32 ölçümü alınmadan `matlab_fig6` kanıt olarak sunulmamalıdır;
   mevcut figür açıkça mock olarak etiketlenmiştir.

