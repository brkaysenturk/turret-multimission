# Modüler Otonom Taret Platformu (Turret Multi-Mission)

## Kapsamlı Proje Hafızası, Mimari Kararlar ve Gelişim Dokümanı (AGENTS.md)

> Bu doküman; projenin en başından bugüne kadar geçirdiği tüm fazları, alınan mimari/matematiksel kararları, "Neden böyle yaptık?" arşivini ve gelecekte açılacak yeni yapay zeka sohbetlerinin bağlamı hiç kaybetmemesi için gereken tam teknik hafızayı içerir.

---

## 1. Kesin Biçimlendirme ve İletişim Kuralları (STRICT)

- **ÖNBELLEK YAZMA:** `setup_env.bat` (Windows) ve `setup_env.sh` (Linux/macOS) proje ortamını kurarken Python bytecode, Ruff ve pip önbelleklerini kapatır (`python -B -m turret_fcs.webots_env` ile Webots `runtime.ini` dosyalarını üretir). VS Code proje terminalleri de bu önbellekleri kapatır; pytest disk önbelleği proje ayarında kapalıdır. Bilgisayarın genel ortam değişkenlerini veya başka projelerin önbelleklerini değiştirmeyin.
- **ASLA LATEX VEYA DOLAR İŞARETİ (`$`, `$$`) KULLANILMAYACAK:**
  Kullanıcı arayüzü LaTeX/MathJax desteklemez; ham kod gibi çirkin görünür.
  Tüm matematik, açılar, birimler ve formüller düz metin (plain text) olarak yazılacaktır:
  Örnek: `45 derece`, `5.0 saniye`, `30 FPS`, `50 Hz`, `Kp = 0.10`, `e_ss = v * (T - Kd) / Kp`, `+/- 45 derece`, `tau = 45 ms`.
- **DOKÜMANTASYONA VE COMMITLERE ANLIK KONUŞMA SAYILARI YAZILMAYACAK:**
- **GIT COMMIT DİLİ VE FORMATI (STRICT ENGLISH):**
  Tüm Git commit mesajları istisnasız İNGİLİZCE ve Conventional Commits formatında (`feat:`, `fix:`, `docs:`, `refactor:`, `chore:`, vb.) yazılacaktır. Asla Türkçe commit mesajı atılmayacaktır.
- **GITHUB RELEASE NOTLARI DİLİ VE TEK ŞABLON KURALI:**
  Tüm GitHub Release notları (`v1.0`..`v4.3` ve sonrası) tek bir iki dilli (`Türkçe + English`) ortak şablonda yazılacaktır (`# vX.Y — <TR Başlık> / <EN Title>`, ardından `## Türkçe` ve `## English` bölümleri altında `Özet/Summary`, `Öne Çıkan Değişiklikler/Highlights`, `Doğrulama/Validation`).
- **MODÜL BAŞLIK DİLİ:** Tüm aktif Python modül docstring başlıkları (`"""..."""`) Türkçe yazılır.
- **DOSYA BAĞLANTILARI:** Kod içindeki dosya ve sınıflara her zaman GitHub markdown link formatında (`[README.md](file:///c:/YTU/turret-multimission/README.md)`) referans verilecektir.

---

## 2. Projenin Başlangıcından Bugüne Kronolojik Evrimi (Gelişim Fazları)

### FAZ 1: İlk Kurulum, Hedef Tespiti ve Temel Takip (İlk Adımlar)

- **Problem:** Hava tehditlerine (mikro İHA ve balonlar) karşı yüksek hızlı hedef tespiti ve optik eksen yönlendirmesi gerekiyordu.
- **Geliştirilenler:**
  - C++ tabanlı yüksek FPS HSV renk uzayı filtreleme ve morfolojik hedef yakalama hattı (`hsv/`).
  - Daha sonra askeri sınıfta genel nesne tespiti için **YOLOv8n derin öğrenme modeli** ve çoklu hedef takibi için **ByteTrack (kalıcı kilit kimliği / lock persistence)** mimarisine geçildi.
  - Video akışında donma ve USB tampon yığılmasını engellemek için `threading` tabanlı sıfır gecikmeli kamera sürücüsü ([camera_thread.py](file:///c:/YTU/turret-multimission/turret_fcs/camera_thread.py)) yazıldı.

### FAZ 2: Sensör Füzyonu ve TF-Luna ToF LiDAR Entegrasyonu

- **Problem:** Tek kamera (monoküler) ile derinlik ve balistik mesafe doğru kestirilemiyordu.
- **Geliştirilenler:**
  - Benewake TF-Luna ToF LiDAR sensörü 100 Hz UART hattıyla doğrudan STM32'ye bağlandı.
  - **Menzil Kapılama (Range Gating) İcadı:** Hedef namlu merkezinden uzaktayken veya hedef kaçtığında LiDAR lazer ışınının arkadaki odaya/duvara çarpıp mesafeyi aniden 4-5 metreye fırlatması engellendi. Hedef merkezde değilken son geçerli hedef mesafesi (`last_valid_target_dist_m`) dondurularak kararlılık sağlandı.

### FAZ 3: STM32F401RE Gömülü Donanım ve Güvenlik Bekçileri (Watchdogs)

- **Problem:** PC tarafı kilitlendiğinde ya da seri iletişim koptuğunda servoların ve fırlatıcıların kontrolden çıkma riski vardı.
- **Geliştirilenler:**
  - STM32F401RE Nucleo üzerinde 100 Hz ikili (binary) haberleşme paketi ve ters kayan pencereli (sliding window) ayrıştırıcı geliştirildi ([fcs_comm.py](file:///c:/YTU/turret-multimission/turret_fcs/fcs_comm.py)).
  - **300 ms Heartbeat Watchdog:** PC 300 ms boyunca yeni komut göndermezse STM32 acil duruma geçer ve `Launcher_EmergencyStop()` ile volan motorlarını ve solenoidi anında keser.
  - **Mandallı E-Stop (Space Tuşu):** Operatör acil frene bastığında taret donanımsal mekanik merkezine (90°, 90°) kilitlenir.
  - **80 ms Kenar Tetiklemeli Solenoid Darbe Protokolü:** Çift dart atılmasını ve solenoid bobininin aşırı ısınıp yanmasını önleyen donanımsal darbe sınırlaması protokolü tasarlandı (firmware ve config ile uyumlu; masaüstü ve güvenlik testlerinde fiziksel ateşleme yolu yazılımsal/donanımsal olarak izole edilmektedir).

### FAZ 4: Klasik Kontrol Teorisinin Evrimi ve "Tip-1 P" Kararı

- **Problem:** İlk başta sisteme klasik PID uygulanmaya çalışıldı, ancak servolar şiddetle titredi (limit cycle) ve kararsızlığa girdi.
- **Alınan Kararlar:**
  - **Neden Ki ve Kd (D-termi) Kullanılmadı?:**
    1. **Ki = 0:** STM32 üzerindeki açısal pozisyon denklemi `theta(k) = theta(k-1) + delta_theta` şeklindedir. Yani motorun kendisi ayrık zamanda saf bir integratördür (Tip-1 Servomekanizma). Klasik kontrol teorisine göre Tip-1 sistemler statik hedef (basamak) girdilerinde hatayı ölü bölge kararlı bandı içine (Pan: ±0.85°, Tilt: ±0.95°) asimptotik olarak çeker; ölü bölgeye girildiğinde motor eforu sıfırlandığı için bu bant dahilinde sınırlı kalıcı durum hatası kalır ve mekanik dişli titreşimi (hunting) tamamen sıfırlanır. Hareketli hedeflerdeki sonlu rampa gecikmesi ise (`e_ss = omega / Kv`) Kalman filtreli hız kestirimi ve balistik hız ileri beslemesi (velocity feedforward) ile karşılanır. Yazılıma harici bir Ki integrali koymak açık çevrime ikinci bir kutup (`1/(z-1)^2`) ekleyerek rezonans faz çökmesine ve kontrolsüz limit döngüsü (limit cycle) titreşimine yol açıyordu. Bu yüzden `Ki = 0` yapıldı.
    2. **Kd = 0 (D-termi İptali):** Kamera tabanlı hedef hız/konum kestirimleri, donanımın ayrık kuantalaması ve YOLO görüntü gürültüsü içerir. MG996R gibi dahili potansiyometreli ve yüksek mekanik boşluklu (backlash) servolara harici türev eklemek motorlarda limit cycle titreşimine ve dişli yıpranmasına yol açtığı için D-termi tamamen kaldırılmış; yerine kritik sönümlü saf P omurgası tercih edilmiştir. Çevik manevra ihtiyacı ise doğrudan PPO RL moduna bırakılmıştır.
  - **Neden Sert Ölü Bölge Değil de Yumuşak Ölü Bölge (Soft Deadband)?:** Sert eşikte (`if abs(err) < db: step = 0 else: step = Kp * err`), eşikten çıkıldığı an motora ani basamak darbesi biniyor ve dişlileri yıpratan bir avlanma (hunting/chattering) oluşuyordu. Yumuşak ölü bölge formülüyle (`eff_err = sign(err) * (|err| - db)`) hata eşiği aşıldığı an motor harekete sıfırdan pürüzsüz başlar hale getirildi.

### FAZ 5: Webots Dijital İkizi (R2025a) ve Kinematik Doğrulama

- Fiziksel tarete zarar vermeden önce kinematik doğrulamayı yapmak için Webots ortamında MG996R servo tork sınırları, kütle eylemsizlikleri ve kamera optik açısı birebir simüle edildi.

### FAZ 6: Pekiştirmeli Öğrenme (RL) ve Kontrolcü Mimarisi

- **Problem:** Tesis üzerinde yaklaşık 80 ms (yaklaşık 2.5 kare) taşıma gecikmesi vardı. Hedef aniden yön değiştirdiğinde klasik kontrolcü geride kalıyordu.
- **Geliştirilenler:**
  - 500k adımlık ilk PPO denemesi simülasyonun ideal şartlarına aşırı uyum sağladı (overfitting).
  - Optuna (TPE) ile Bayesyen Hiperparametre Optimizasyonu yapıldı (`best_params.json`).
  - Gözlem uzayı Bryson Kuralı ile [-1.0, 1.0] aralığına normalize edildi; sakinlik şartlı Gauss hedef kilit ödülü geliştirildi.
  - **11-Boyutlu Durum Uzayı:** `[norm_err_x, norm_err_y, norm_d_err_x, norm_d_err_y, norm_vx, norm_vy, norm_dist, act_pan_t1, act_tilt_t1, act_pan_t2, act_tilt_t2]`.
  - **A/B Toggle Mimarisi:** Karmaşık ve kararsızlığa açık dışbükey harmanlama yerine operatörün `M` tuşuyla seçebildiği saf **`[P CONTROLLER (Hassas Kilit)]`** ve **`[RL CONTROLLER (Çevik Takip)]`** mimarisine geçildi.

### FAZ 7: v1.1 Denetimi ve Kusursuzlaştırma

- Gerçek donanım testleriyle sistemin açıkları kapatıldı:
  1. Başarısız hibrit harmanlama ve parazit yapan D-termi tamamen kaldırıldı; sistem saf **Yumuşak Ölü Bölgeli Tip-1 P Kontrolcü** ve **PPO RL** ayrık modlarına oturtuldu.
  2. Simülasyon ortamındaki eylem geçmişinin kamera gecikme kuyruğuna sokulması hatası düzeltildi; eylemler taze yoldaki komutlar (`a(t-1), a(t-2)`) olarak verilerek sim-to-real boşluğu kapatıldı.
  3. Gerçek donanım asimetrik sınırları (Pan 0.55°/kare, Tilt 0.22°/kare) ve dikey eksendeki 300g pirinç namlu eylemsizliği için yumuşak dikey sönümleme filtresi eklendi.
  4. STM32 için 0.1° altı UART Kuantalama Biriktiricisi (`residue accumulator`) entegre edildi.
  5. PPO modeli bu yeni ortamda 250.000 adım eğitildi ve ortalama ödülü **3.260 puana** çıkarak kaydedildi.

### FAZ 8: v1.2 Üretim Sürümü (Production Release) ve Şeytanın Avukatı Denetimi

- Gerçek donanım doğrulama testleri ve derin kod denetimi tamamlandı:
  1. **Tilt Ekseninde Limit Cycle'ın Sıfırlanması:** Smith Predictor uygulanan eylem belleği (`act_hist_1`, `act_hist_2`) ölü bölge sonrasına taşındı; asimetrik ölü bölgeler (Pan 0.85°, Tilt 0.95°), kilit yakını sönümleme (0.45 - 1.0) ve sıfır jerk dikey EMA filtresi ile fiziksel testte %50.2 kilitlenme oranı, 13.16 saniye (1.061 kare) aralıksız rekor kilit serisi ve dikeyde %0.0 yön değişimi (sıfır titreşim) elde edildi.
  2. **Hedef Kayıp Toleransı Koruması:** `main.py` içinde hedefin 1 karelik geçici tespit kaçışında erken `fcs.reset()` çağrısı engellendi, `max_lost_frames=5` toleransı (`CONFIG.selector`) korundu.
  3. **Ego-Hareket Aktüatör Gözlemcisi İlklendirmesi:** `fcs_manager.py` içinde hedef yeni yakalandığında (`was_lost`) aktüatör gözlemcisinin sıfırdan başlaması sağlanarak önceki artık hareket komutlarından kaynaklanan sahte optik akış sıçraması engellendi.
  4. **Patrol Birikimli Adımlayıcı (Step Accumulator):** 80-100 FPS döngüde merkeze dönerken 0.20° gibi minik adımların MG996R ölü bölgesinde takılı kalmasını önlemek için `patrol_generator.py` içine birikimli adım mekanizması eklendi; komutlar birikip `0.95°` eşiğini aştığında taret 90-90 mekanik merkezine net torklu adımlarla döner hale getirildi.
  5. **Dinamik Kalman Hız Ölü Bölgesi (Dynamic Velocity Deadband):** Taret dönüş hızı (`ego_speed`) ve hedef mesafesine (`dist_m < 1.2m`) bağlı olarak Kalman hız ölü bölgesi 45 px/s'den 120 px/s'ye dinamik genişletildi. Yakın mesafedeki sahte hız dalgalanmaları 358.3 px/s'den 70.2 px/s'ye (5 kat sakin) düşürüldü. (FAZ 9'da kaldırıldı; yerine sabit 30-60 px/s yumuşak ölü bölge geldi.)
  6. **Takip Histerezisi & CONF HUD:** `target_selector.py` arama modunda `conf = 0.28`, kilitli takip modunda ise `conf = 0.16` dinamik toleransına geçirildi. Taret hızla dönerken ve hareket bulanıklığı oluştuğunda hedefin kopması engellendi; anlık güven skoru (% CONF) hem HUD retikülüne hem de CSV telemetrisine bağlandı.

### FAZ 9: Kalman Filtresinin Sıfırdan Yeniden Tasarımı (CV + Robust Tekil-Sıçrama Kapısı)

- **Sorun:** Adaptif Q tabanı `4 px/s^2` idi; sabit hızlı hedefte bile hız öğrenimi aşırı yavaştı. Dönüş anında ölçülen 3-kare eğim doğrudan duruma yazılıyor (state overwrite), ivme sınırı ve çıkış EMA'sı gecikmeyi büyütüyordu. Gerçek logda Kalman hızı dünya LOS hızıyla yalnızca 0.44 korelasyon ve %66 işaret uyumu veriyordu.
- **Yeni tasarım (tek katman):**
  1. Durum `[x, y, vx, vy]`, sabit hızlı (CV) model, tek süreç gürültüsü `sigma_a = 300 px/s^2`, tek ölçüm gürültüsü `r_var = 64 px^2`, Joseph formu.
  2. Adaptif Q, sigma artış hızı sınırı, dönüş dedektörü/P şişirme, ivme sınırı, 3-kare ölçüm eğimi, hız EMA'sı, yeniden yakalama beklemesi ve mesafe bazlı ölü bölge tamamen kaldırıldı.
  3. Tek karelik 150 px üstü bbox sıçramasında R 100 kat büyütülür (kazanç bastırılır). Aynı sapma 3 kare sürerse takip yeniden başlatılır: konum ölçümden, hız sıfırdan.
  4. Ego kaynağı: son motor komutunun 30 ms birinci derece servo yanıtı. STM potansiyometre farkı ego için kullanılmaz; 0.1° kuantalama ve 1.9°'ye varan sıçramalar kare farkında büyük sahte hız üretir.
  5. Lead: `bbox + hız * lead_time`. Filtrenin konum gecikmesi lead'e ikinci kez eklenmez.
  6. Çıkışta yalnızca 30-60 px/s yumuşak ölü bölge vardır.
- **Doğrulama:**
  - Gerçek log `telemetry_test_20261024_035501.csv`: dünya LOS referansına karşı korelasyon 0.44 -> 0.83, işaret uyumu %66 -> %77, 120 px/s üstü hızlarda %69 -> %92. İkinci logda korelasyon 0.57 -> 0.81.
  - Webots zemin gerçeği: işaret uyumu %87-92, hız büyüklüğü kazancı eski filtreye göre belirgin şekilde arttı; 300 px/s^2 Q değeri 400/500/800'e göre daha iyi RMSE ve işaret verdi.
  - Test paketi 41 -> 46 test; tümü geçiyor.
- **Sınır:** P FF hâlâ kapalı (`velocity_ff_enabled=False`). Kalman hızı P motorunu sürmüyor; yalnızca lead/HUD ve telemetri için kullanılıyor; RL gözlemine runtime'da sıfır verilir.

### FAZ 10: P Kontrolcünün Yeniden Tasarımı (P) ve Webots Doğrulaması

- **Sorun:** Eski P aynı açıyı iki kez EMA ile filtreliyor (`compute_angles` + `compute_p`), ardından pan çıkışına sabit `0.20 derece/kare` slew koyuyordu. 30 FPS'de bu 6 derece/s yapay hız tavanıdır; hedef 10-12 derece/s hareket ettiğinde P matematiksel olarak yetişemez. Sabit Kp de büyük hatada yavaş, merkezde gereğinden sertti.
- **Yeni varsayılan:** `turret_fcs/p_controller.py` içindeki `PController`.
  1. Tek EMA (`alpha = 0.85`); çift filtreleme kaldırıldı.
  2. Pan `Kp = 0.22`, tilt `Kp = 0.11` (30 FPS bazında). Hata 5 dereceyi aştıkça Kp yumuşak geçişle 1.6 kata kadar artar. (Webots taraması 0.30'u en iyi gösterdi ama **gerçek tarete 0.30 rezonansa girdi**; saha geri bildirimiyle 0.22/0.11'e çekildi.)
  3. Sabit pan slew yerine komut ivme sınırı: pan 120, tilt 80 derece/s^2. Steady-state hız tavanı yok; kalkış/dönüş yumuşak.
  4. Ki, Kd ve hız FF yok; yumuşak ölü bölge (0.85/0.95 derece) korunur.
  5. Tek kontrolcü yolu vardır: `turret_fcs/p_controller.py` içindeki `PController`. Seçici, ortam değişkeni ve eski kontrolcü v2.0'de kaldırıldı.
- **Webots kazanç taraması (6 profil x 8 kazanç, `analysis/p_profile_sweep.py`):**

  | Profil | 0.20 | 0.24 | 0.28 | 0.30 | 0.32 | 0.34 | 0.36 | 0.38 |
  |---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
  | Standart sinüs (2) | ✅ | – | ✅ | ✅ | ✅ | – | – | – |
  | Figure-8 (7) | ✅ | ✅ | ✅ | ✅ | ✅ | – | – | – |
  | Hızlı sinüs (3) | ✅ | ✅ | ✅ | ✅ | ✅ | – | – | – |
  | Zigzag (5) | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
  | Step/hold (4) | ⚠️ | – | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |

  - **Metodolojik Not (Tez ve Karşılaştırma):** Bu tarama tablosu, önceki kazanç planlaması (`far_gain = 1.6`) ve eski ivme sınırı (120/80 derece/s^2) koşullarında ölçülmüştür. FAZ 14 ile birlikte kazanç planlaması tamamen kaldırılmış ve ivme sınırları fiziksel servo kabiliyetine (pan 400.0, tilt 267.0 derece/s^2) güncellenmiştir. Tez çalışmasında güncel doğrusal Tip-1 P mimarisi sınırları kullanılacaksa [p_profile_sweep.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/controllers/p/p_profile_sweep.py) yeni parametrelerle yeniden koşulabilir.
  - Kararlılık ölçütü: komut yön değiştirme oranı ve doyum (komut adımının 1.35 dereceyi aşma yüzdesi). Limit cycle'da yön değiştirme %8'e, doyum %50'ye çıkıyor; kararlı koşularda %0.8-1.9.
  - Standart sinüste sınır 0.35-0.39 arasında. Zigzag'de 0.27 hâlâ %89.6 kilit, 0.30 sınır, 0.34 çöküş. Step/hold'da 0.20 bile %25 doyumda, 0.30'da kilit %0.
  - **Tek bir evrensel Kp yok.** Taban 0.22/0.11; `webots_tuning.py` profil bazlı tavan uygular (standart/figure-8 0.32, zigzag 0.27, hızlı sinüs 0.25, step/hold 0.15).
  - Tilt: 0.13, 0.10'a göre tilt hatasını 1.83 -> 1.76 dereceye düşürüp kilidi artırdı.
- **TurretEnv kapalı çevrim karşılaştırması (20 tohum, randomization açık):** ortalama hata 109 -> 66 px, RMS 121 -> 82 px, kilit oranı %0.9 -> %14.2; komut jerk'i 0.022 -> 0.053.
- **Test paketi:** 46 -> 67 -> 33 test (konsolide edildi).
- **Saha dersi (kritik):** Webots'un 1.2 derece backlash modeli, gerçek dişli boşluğu + potansiyometre gürültüsünü tam temsil etmiyor. Simülasyonda kararlı olan kazanç, saha için üst sınır değildir. 0.30 pan kazancı gerçek tarete rezonansa girdi; 0.22/0.11'e inildi. Simülasyondan seçilen değeri sahada muhafazakâr başlangıç kabul et ve gerçek testle doğrula.
- **Tuning güvenliği:** tarama limitleri sessizce kırpmayacak şekilde gevşetildi ve kırpma olursa `[TUNE UYARI]` basılıyor; profil bazlı `PROFILE_LIMITS` tablosu var. Bu, 0.28-0.42 değerlerinin yanlışlıkla 0.20'ye kırpılması hatasını önler.

### FAZ 11: RL Sarmalayıcı ve P-Harman Denemesi (v1.3, tarihsel)

- **Sorun:** Son RL kontrolcü gerçek/Webots kapalı çevrimde çok mikro düzeltme ve çoklu eksende titreme üretiyordu. Ölçüm: saf politika Webots profil 2'de pan RMS 3.26 derece, komut yön değiştirme %6.0, tilt hatası 2.05 derece, kilit %29.
- **Kök nedenler (ölçüldü, tahmin değil):**
  1. Eski `RLController` gözlemi P'nin EMA'li hatasından üretiyordu; politika eğitimdeki ölçülen bbox dağılımını görmüyordu.
  2. Eylem geçmişine filtrelenmiş motor komutunu yazıyordu; politika eğitimde kendi ham aksiyonunu görüyordu.
  3. Çıkışta EMA + 0.10 derece/kare slew + 0.85 derece yazılım ölü bölgesi vardı; politika bunlarla eğitilmediği için faz gecikmesi ve limit cycle oluşuyordu.
  4. Hedef kaybında eylem geçmişi temizlenmiyordu; yeniden yakalamada hayalet aksiyonlar politikaya giriyordu.
  - TurretEnv teşhisi (aynı 12 tohum): ham politika 40.5 px RMS, eski sarmalayıcı 67.1 px, filtresiz temiz sarmalayıcı 40.2 px. Yani sorun politika değil, sarmalayıcıydı.
- **Yeni sarmalayıcı:** `turret_fcs/rl_controller.py` içindeki `RLController`.
  1. 11 boyutlu gözlem eğitimle aynı; gözlem ölçülen bbox'tan üretilir; hız bileşenleri runtime'da sıfırdır (FAZ 14).
  2. Politika ağırlıkları `turret_ppo_v14_policy.npz` olarak dışa aktarılır; çıkarım SB3/torch sürümünden bağımsız 11-64-64-2 NumPy MLP ile yapılır.
  3. Eylem geçmişi uygulanan normalize komutu saklar; reset ve hedef kaybında temizlenir.
  4. EMA/slew yok. Açısal yumuşak ölü bölge (pan 0.85°, tilt 0.95° ve Hermite taper geçişi; politikanın sıfır-hata bias'ını ve dişli boşluğu rezonansını bastırır; `soft_deadband_enabled` bayrağıyla tetiklenir) ve yön değiştiren aksiyonda 0.5 sönümleme var.
  5. v1.3'te son komut P ile harmanlandı: `u = 0.3 * u_RL + 0.7 * u_P`. Bu harman v2.0'de kaldırıldı; RL artık saf PPO aksiyonu kullanır.
  6. Tek RL yolu vardır: `turret_fcs/rl_controller.py` içindeki `RLController`. Seçici ve eski sarmalayıcı v2.0'de kaldırıldı.
- **Webots doğrulaması (profil 2, ilk 600 kare):**

  | Kontrolcü | Pan RMS | Piksel | Kilit | Kilitli kalma | Yön değiştirme | Tilt hatası |
  |---|---:|---:|---:|---:|---:|---:|
  | Saf RL (filtresiz) | 3.26° | 65.4 px | %29.0 | %13.0 | %6.0 | 2.05° |
  | **RL (v1.3 P harmanı)** | **2.04°** | **42.7 px** | **%37.7** | **%95.0** | **%1.9** | **0.67°** |
  | P (0.22) | 2.07° | 42.3 px | %39.8 | %82.2 | %0.9 | 1.34° |

  - RL, P ile aynı pan/piksel hatasını verirken tilt hatasını 1.34 -> 0.67 dereceye düşürür, kilitli kalma süresini %82 -> %95'e çıkarır; komut yön değiştirme %0.9 -> %1.9'a çıkar ama hâlâ kararlı banttadır.
  - v1.3'te saf RL bu plantta kararsızdı; bu yüzden P harmanı kullanıldı. v2.0'de plant/ödül/hız gözlemi düzeltilerek saf RL çalıştırıldı (FAZ 13).
- **Negatif sonuç (dürüstçe):** 1.2 derece backlash ve yüksek jerk cezasıyla iki kez yeniden eğitim denendi. İlki satürasyona (RMS 439 px), ikincisi sabit maksimum komuta takıldı; yeni modeller kullanılmadı ve silindi. Sorun politika/plant uyumsuzluğu; sarmalayıcı tek başına çözemiyor.
- **Test paketi:** 67 -> 33 test. Aynı işlevi gören testler birleştirildi; ölü FF testleri ve eski RL smoothing testleri kaldırıldı.

### FAZ 12: Repo Geneli Denetim, Temizlik ve Son Mimari

- **Kapsam:** P kontrolcü ve Kalman filtresi hariç tüm Python, Webots, STM32 ve analiz katmanları.
- **Düzeltilen gerçek hatalar:**
  1. `TargetSelector.is_tracking` kısa hedef kaybında hemen false oluyordu; 0.16 takip eşiği devre dışı kalıyordu. Artık `lost_counter <= max_lost_frames` boyunca histerezis korunur. Ayrıca ByteTrack ID atlaması mekânsal kapı ile reddedilir.
  2. `FCSCommunicator` 10 baytlık paketi tek `read` çağrısında bekliyordu; bölünmüş paketler kayboluyordu. Artık kalıcı RX tamponu, yeniden senkronizasyon ve checksum döngüsü vardır. Sıfır komutta yalnız bir eksenin artığı sıfırlanıyordu; artık her eksen bağımsız sıfırlanır. Açıkça verilen port, ST-Link otomatik seçiminden önce denenir.
  3. `CameraThread` "Logi C270" arıyordu; gerçek cihaz adı "Logitech C270" olduğu için eşleşmiyordu. "C270" alt dizesi kullanılır.
  4. Webots tuning varsayılanları 0.11/0.06 idi; bu, `tuning_params.json` yoksa P'i sessizce legacy kazanca düşürüyordu. Varsayılanlar artık `CONFIG.control.kp_pan/kp_tilt` (0.22/0.11).
  5. HUD spin-up sayacı 1.0 s sabitini kullanıyordu; gerçek 0.25 s (idle) veya 1.0 s (cold) süresi artık parametre olarak geçirilir. SETTLE aşaması da ayrı gösterilir.
  6. Üretim ve Webots telemetrisi gerçek kamera açısal hatası yerine P kontrolcünün filtrelenmiş `actual_pan/tilt` değerini yazıyordu. Artık `last_pan_err_deg/last_tilt_err_deg` kullanılır. `latency_ms` dt değil, gerçek döngü işleme süresidir.
  7. Webots telemetrisi hedef güvenini 0.90 sabitine, hit_prob'u 0-1 ölçeğine yazıyordu; artık gerçek `target_conf` ve yüzde `hit_probability` yazılır.
  8. Firmware'de kullanılmayan `FCS_Comm_IsNewCommand/GetPan/GetTilt/GetState`, `Luna_IsDataReady` ve çift tersleme yapan `PAN_DIR_INVERT/TILT_DIR_INVERT` kaldırıldı.
  9. `patrol` dokümanındaki ±35/±8 değerleri kodla (±45/±16) uyumsuzdu; doküman düzeltildi.
- **Kaldırılanlar:** Eski `legacy/hsv` C++ prototipi, boş pip geçici dizinleri, `.pytest_cache`, `egg-info`, kullanılmayan Webots analiz betikleri/görselleri, YOLO eğitim eğrileri, eski mimari PNG'leri. GitHub'da `back_up` etiketi ve iki yerel yedek dal silindi; v1.0-v1.3 release etiketleri korundu.
- **Geriye dönüklük kararı (v2.0'de güncellendi):** Eski P/RL kontrolcüleri, factory seçicileri ve ortam değişkenleri v2.0'de tamamen silindi. Tek yol `PController` ve `RLController`'dır; v1.3 davranışı için `v1.3` etiketi kullanılır.

### FAZ 13: Saf RL Kurtarma, Tek Kontrolcü Mimarisi ve v2.0 Sürümü

- **Amaç:** P harmanı olmadan, yalnızca PPO aksiyonuyla Webots ve gerçek donanım fiziğine yakın çalışan bir RL kontrolcü.
- **Yapılan plant düzeltmeleri:**
  1. `servo_deadband` 0.10 derece olarak korundu. 1.20 dereceyi deadband yapmak yanlıştı; 1.50 derece/kare adımı tamamen yutuyordu.
  2. 1.20 derece ayrı `backlash_deg` olarak modellendi: komut biriktirici (`cmd += step`), sonra backlash (`target - 1.20`). Webots'taki modelle aynı.
  3. `max_step_pan/tilt` 0.80/0.50'den 1.50/1.50'ye çıkarıldı. Webots motor hızı 1.35 derece/kare yerine 1.50 derece/kare (30 FPS'te 45 derece/s) yapıldı.
  4. Ödül progress formuna çevrildi: `r = 2.0*(e_prev^2 - e^2) - 0.05*e^2 - 0.02*|u|^2 - 0.08*|du|^2 + bullseye`.
  5. Eğitimde gerçek hız gözlemi kullanıldı; runtime'da Kalman hızı sıfırlandı. Webots/gerçek Kalman hızı gürültülü olduğu için politika onunla doyuma giriyordu. Statik hedefte sıfır hız eğitim dağılımında olduğu için güvenli.
  6. `blend_with_p` tamamen kaldırıldı; RL saf PPO aksiyonu üretir.
- **Eğitim:** 250k adım, PPO MlpPolicy, `turret_ppo_v14.zip` ve `turret_ppo_v14_policy.npz` (SB3/torch bağımsız NumPy çıkarım).
- **Webots sonuçları (ilk 600 kare):**

  | Profil | Kontrolcü | Pan RMS | Piksel | Kilit | Kilitli kalma | Yön değiştirme | Tilt hatası |
  |---|---|---:|---:|---:|---:|---:|---:|
  | 2 standart | RL saf PPO | 1.93° | 40.6 px | %36.3 | %92.5 | %4.4 | 0.78° |
  | 2 standart | P 0.22 | 2.07° | 42.3 px | %39.8 | %82.2 | %0.9 | 1.34° |
  | 5 zigzag | RL saf PPO | 2.34° | 42.9 px | %47.0 | %94.2 | %5.1 | 0.78° |
  | 5 zigzag | P 0.22 | 2.66° | 49.0 px | %39.5 | %80.8 | %1.6 | 1.16° |
  | 7 figure-8 | RL saf PPO | 2.06° | 43.6 px | %35.0 | %93.8 | %4.5 | 0.86° |
  | 7 figure-8 | P 0.22 | 2.14° | 43.8 px | %38.8 | %65.2 | %0.8 | 1.87° |

  - Saf RL üç profilde de P'a göre daha düşük pan RMS, piksel hatası ve tilt hatası; kilitli kalma süresi belirgin yüksek. Yön değiştirme %4.4-5.1 ile P'nin üstünde ama limit-cycle eşiği %8'in altında.
- **Sınır:** Bu sonuçlar Webots'tadır; gerçek taret testi yapılmadı. Yön değiştirme oranı P'den yüksek olduğu için sahada uzun süreli aşınma izlenmelidir.
- **Kontrolcü sadeleştirmesi:** P MAX üretim `p_controller.py` (`PController`), RL MAX üretim `rl_controller.py` (`RLController`) oldu. Eski kontrolcüler, factory seçicileri, `TURRET_P_CONTROLLER` / `TURRET_RL_CONTROLLER` ortam değişkenleri, `p_controller_impl` / `rl_controller_impl` alanları, `kp_pan_max` / `kp_tilt_max` takma adları ve v1.3 `turret_ppo_final` modeli silindi. Hiç okunmayan FF/EMA config alanları da kaldırıldı.
- **Kurulum düzeltmesi:** `requirements.txt` çözülemiyordu (SB3 2.3.2 + gymnasium 1.0.0 + numpy 2.1.3 çelişkisi). Yeni pinler: numpy 1.26.4, stable-baselines3 2.4.1, gymnasium 1.0.0. `setup_env.bat` uygun Python'u seçiyor, bozuk venv'i yeniden kuruyor, CPU torch wheel kuruyor ve importları doğruluyor. Temiz klonda 28/28 test ve YOLO çıkarımı doğrulandı.
- **RL çıkış katmanı düzeltmesi (v2.0):** `rl_controller.py` çıkışında yumuşak ölü bölge ölçeği (taper) ve ivme sınırı zaten vardı, ama `if self.deadband_px > 0.0` kapısı (sonradan `soft_deadband_enabled` bayrağına çevrildi) yüzünden hiç devreye girmiyordu. Ölçek + ivme sınırı (120/80 derece/s^2) devreye alındı, `fcs_manager` ivme sınırını RL'e geçirir, `max_step_tilt_deg` 1.50 -> 0.75 yapıldı. Gerçek log: kilit %1.5 -> %47.4, pan RMS 5.80 -> 4.23, merkezde komut 0.531 -> 0.021, median hata 5.47 -> 2.03.
- **SSOT sözleşmesi (v2.0):** `RLConfig` eklendi (ölü bölge, taper, hız/mesafe ölçekleri, YOLO gürültüsü, servo tau aralığı, bölüm uzunluğu); `far_gain`, `far_error_deg`, `cmd_accel_*`, `lead_time_*`, `eval_display_time_s` ControlConfig/BallisticsConfig'e taşındı. P, RL, TurretEnv, FCS lead ve Webots EVAL süresi artık bu alanları okur. Kullanılmayan `lidar.gate_angle_deg` ve ölü `DEFAULT_LEAD_TIME` silindi. `tests/test_config_consistency.py` her CONFIG alanının okunduğunu ve varsayılanların bağlı olduğunu doğrular.
- **Firmware sertlestirme (v2.0):** STM32 tarafinda alti gercek acik kapatildi.
  1. Bagimsiz watchdog (IWDG, ~800 ms) eklendi. STM32Cube HAL IWDG surucusu kullanilir: stm32f4xx_hal_iwdg.c/.h projeye eklendi, HAL_IWDG_MODULE_ENABLED acildi, MX_IWDG_Init() (prescaler 64, reload 400) ve dongu basina HAL_IWDG_Refresh() eklendi; IWDG .ioc dosyasina da islendi (CubeMX yeniden uretiminde silinmesin). Yazilim kilitlenirse MCU reset atar ve pinler tekrar LOW'a cekilir; onceden volan sonsuza kadar donmeye devam ediyordu. DEBUG derlemesinde __HAL_DBGMCU_FREEZE_IWDG() ile breakpoint sirasinda IWDG dondurulur.
  2. E-stop artik basamaksiz degil: dogrudan Servo_SetPan(90) yazimi MAX_STEP korumasini atliyor ve 45 dereceye varan ani tork soku uretiyordu. Yerine hiz sinirli Servo_HomeStep() geldi (45 derece/s).
  3. state bayti 0-3 araliginda dogrulaniyor; E-stop yalnizca ust uste iki tutarli pakette kabul ediliyor. Tek bozulmus paket tareti merkeze firlatamiyor.
  4. Zaman tabanli hiz siniri: PC kare basina delta gonderir; firmware gercek dt'yi olcup 45 derece/s ile sinirlar (Not: guncel [servo_driver.h](file:///c:/YTU/turret-multimission/stm32/Core/Inc/servo_driver.h) icinde `MAX_RATE_PAN_DPS` ve `MAX_RATE_TILT_DPS`, `45 deg/s` PC tavanina 11 ms dongu jitter payi eklenerek `60.0f` olarak tanimlidir). PC FPS'i artarsa taret hizi degismez (onceden 60 FPS'te 90 derece/s oluyordu).
  5. 2000 ms servo park korumasi: PC kalici olarak yoksa servolar merkeze indirilir; onceden iki MG996R son konumda surekli stall akimi cekiyordu.
  6. Launcher_TriggerFire() volan hazir degilse atisi reddedip false donuyor; LAUNCHER_STATE_SPINUP ve FLYWHEEL_SPINUP_MS kaldirildi. Onceden sessizce 500 ms bekliyor, PC ise FIRING fazini 80 ms tuttugu icin dart gec ve yanlis yonde firlatilabiliyordu.
- **Dogrulama:** Firmware arm-none-eabi-gcc 14.3 ile sifir uyarida derlendi ve linklendi (Debug text ~18 KB / 18048 B, Release text ~10 KB / 9960 B, data 20 B, bss 1948 B); protokol PC tarafiyla degismedi, test paketi konsolide ve tam kapsamlı.
- **Sürüm:** Tüm v1.3 sonrasi degisiklikler v2.0'de toplandi; test paketi konsolide 28 test.

### FAZ 14: Algoritmik Kararlılık, 150 px Robust Tekil-Sıçrama Kapısı ve Dinamik İvme İyileştirmesi

- **Kapsam:** P Kontrolcü, Kalman Filtresi, RL Kontrolcü ve Sistem Entegrasyonu.
- **Yapılan İyileştirmeler:**
  1. **P Kontrolcü Kazanç Planlaması Kaldırıldı:** Büyük açılarda Kp'yi 1.6 katına çıkaran yapay kazanç planlaması (`far_gain`, `far_error_deg`) tamamen kaldırıldı; sistem saf, öngörülebilir ve doğrusal Tip-1 P mimarisine kavuştu (`Kp_pan = 0.22`, `Kp_tilt = 0.11`).
  2. **İvme Sınırı 400.0 / 267.0 derece/s^2 Seviyesine Yükseltildi:** Önceki 120 / 80 derece/s^2 sınırı adımı 11.3 karede (375 ms) doyuma ulaştırıyor ve kapalı çevrimde gecikmeye (+%11 P RMS, +%21 RL RMS) neden oluyordu. 400.0 (Pan) ve 267.0 (Tilt) derece/s^2 sınırına çekilerek hem ani tork darbesi önlendi hem de tork doyuma ulaşma süresi 113 ms'ye (~2.5 tau) indirilerek sistemin çevikliği korundu.
  3. **Hedef Kaybında Komut Belleği Sıfırlaması (`on_target_lost`):** Tip-1 sistemde a * dt^2 ivme sınırı uygulanırken hedef kaybolduğunda `smooth_cmd` sıfırlanmadığı için zıt yönde yeni beliren bir hedefe ilk 7 kare boyunca ters yöne komut verme regresyonu kapatıldı. `fcs_manager` hedef kaybında `p_controller.on_target_lost()` ve `rl_controller.on_target_lost()` çağırarak bellek artıklarını temizler.
  4. **Kalman 150 px Robust Tekil-Sıçrama Kapısı (NIS Yerine):** Gerçek saha telemetri verisi (15:08 ve 12:17 oturumları) üzerinde yapılan analizde, taretin normal dinamik dönüşlerinde inovasyonun 30-70 px civarında olduğu; inovasyon kovaryansı S (~9.2 px) çok dar kaldığı için teorik Ki-Kare NIS kapısının (d^2 > 13.82) normal manevraları hatalı şekilde "aykırı değer" sayarak 5400 karede 302 kez sahte reset attığı tespit edildi. NIS kapısı tamamen kaldırılarak sahada kanıtlanmış fiziksel 150 px inovasyon artık kapısına dönüldü (`residual > 150 px`). Tekil sıçramada ölçüm kovaryansı R * 100 yapılarak sönümlenir, 3 kare üst üste sapmada takip sıfırdan başlatılır. Bu sayede gerçek veride hız korelasyonu 0.77'den 0.969'a çıkmış, hız RMSE'si 221 px/s'den 81 px/s'ye inmiş ve sahte reset sayısı 0'a düşmüştür.
  5. **Ego-Hareket Ayrıklaştırma Uyumu:** `fcs_manager.py` içindeki analitik 1 - exp(-dt/tau) formülü, aktüatör modelinin geri Euler ayrıklaştırmasıyla (`dt / (tau + dt)`) eşitlendi; ilk karedeki %23'lük ego aşımı sıfırlandı (`tau = 0.045 s`).
  6. **Lead Süresi ve Tilt Limiti Uyumu:** Balistik lead süresi tavanı 0.25 s'den 0.40 s'ye çıkarıldı (3.85 metreye kadar kesintisiz balistik lead). Tilt adımı tavanı tüm kontrolcülerde (P, RL, FCS) 0.75 derece olarak eşitlendi.
  7. **RL Çalışma Zamanı Hız Gözleminin Sıfırlanması ve Parametre Temizliği:** Kapalı çevrimde (Webots ve gerçek donanım) Kalman hızının ego-hareket faz gecikmesi sebebiyle motorda pozitif geri besleme ve avlanma/osilasyon (limit cycle) ürettiği tespit edilerek, RL çalışma zamanı hız gözlemi `fcs_manager` içinde `0.0, 0.0` olarak sabitlendi (P kontrolcünün Kalman hızını motora vermemesiyle aynı mimari ilke). Politika hedefin dinamik hareketini 11 boyutlu durum uzayındaki konum hatası, hata türevi (`d_err`) ve 2 adımlık eylem geçmişiyle stabil ve sönümlü şekilde karşılar. Kullanılmayan ölü config parametreleri (`deadband_exit_px`, `velocity_gate_px_s`, `far_gain`, `far_error_deg`) ve ölü bayraklar (`uses_velocity_obs`, `prefers_smooth_velocity`, `uses_measured_bbox`) silindi.
  8. **Gereksiz Dosya Temizliği:** Eski MATLAB analiz betiği (`analysis/turret_fcs_analysis.m`) ve güncelliğini yitirmiş `docs/evidence/` klasörü silindi; sistem analiz grafiği `analysis/figures/` altına taşındı.

---

### FAZ 15: v2.1 Sürümü — Kalman Aday Yörünge Geri Oynatma, Kısa Kayıp Tahmin Köprüsü ve UART Kayan Pencere

- **Kapsam:** Kalman Filtresi, FCS Durum Makinesi, P Kontrolcü, Hedef Seçici, STM32 UART Alıcısı, RL Simülasyon Altyapısı ve SSOT/CI.
- **Yapılan İyileştirmeler:**
  1. **Kalman Aday Yörünge Geri Oynatma (`_outlier_history`):** 150 px üstü tek karelik sahte YOLO sıçramalarında durum ölçümle bozulmadan salt tahminle (`x_pred`, `P_pred`) korunur; sapma kendi içinde tutarlı şekilde 3 kare (`reacquire_frames`) sürerse yeni hedef sıçraması kabul edilerek ilk kareden itibaren biriktirilen aday ölçümler ileri sarılarak (`_predict_state` + `_correct_state`) hız vektörü sıfırlanmadan anında öğrenilir.
  2. **Kısa Hedef Kaybında Ego-Telafili Kalman Tahmin Köprüsü:** Hedef 1-5 kare (`max_lost_frames`) boyunca anlık olarak YOLO tespitinden kaçtığında, `FCSManager` ego-hareket piksel kaymasını hesaplamaya ve `tracker.predict_only(dt, ego_dx, ego_dy)` ile hedef konumunu ilerletmeye devam eder; kontrolcü bu kısa boşlukta tahmin edilen yörüngeyi sürdürür.
  3. **LiDAR İlk Ölçüm Sıçrama Muafiyeti:** İlk geçerli LiDAR ölçümü geldiğinde varsayılan 2.0 m başlangıç değerinden farkın sahte sıçrama (`range_jump`) sayılması engellendi (`bool(self._range_history)` kontrolü).
  4. **P Kontrolcü FPS-Bağımsız EMA:** `compute_angles` içindeki açısal EMA filtresi anlık `dt` süresine göre sürekli-zaman eşdeğeriyle (`alpha_eff = 1.0 - (1.0 - alpha) ** (dt / nominal_dt_s)`) ölçeklenir.
  5. **Güven Ağırlıklı Hedef Seçimi:** `TargetSelector` içinde mekânsal kapı ve merkez önceliklendirmesi güven skoruyla ağırlıklandırıldı (`dist_sq / max(conf, 0.1)`).
  6. **STM32 UART Kayan Pencere (Sliding Window) Senkronizasyonu:** `fcs_comm.c` içinde checksum hatası durumunda tampon tamamen sıfırlanmak yerine bir sonraki `0xAA` başlığına kaydırılarak paket kaybı önlendi.
  7. **RL ve P Kontrolcü Çok-Değişkenli Bayesyen (Optuna TPE) Optimizasyonu ve Canlı Doğrulama:** `turret_env.py` yüksek sadakatli aktüatör/kuantalama (`0.10 derece`), 2. derece gövde eylemsizliği ve zaman korelasyonlu YOLO titreşimi ile güncellendi. Rezonans korumalı (kareselli `flip_rate` ve `jerk` cezalı) Optuna TPE aramasıyla:
     - **PPO RL Kontrolcüsü (`turret_ppo_v14.zip` / `.npz`):** 14x150k TPE denemesi (Deneme #11: `lambda_u = 0.019262`, `mu_du = 0.005215`, `learning_rate = 0.000155`) sonrası 250.000 adım eğitilerek jerk %23.3 düşürüldü ve canlı donanımda doğrulandı.
     - **Tip-1 P Kontrolcüsü (`PController`):** 100 TPE denemesi x 30 tohum (Deneme #60: `kp_pan = 0.1953`, `kp_tilt = 0.1544`, `alpha_filter = 0.9306`, `cmd_accel_pan_deg_s2 = 353.1`, `cmd_accel_tilt_deg_s2 = 213.6`) ile kilitlenme oranı 2.6 kat artırıldı, yön değiştirme (`flip_rate`) düşürüldü ve canlı donanımda doğrulandı.
     - Tüm SSOT sabitleri `CONFIG` üzerinden bağlandı ve sürüm `v2.1` olarak etiketlendi.

### FAZ 16: Bardak İçi Dart Basket Görevi (Cup Basket Challenge), 2-Aşamalı Hiyerarşik Yapay Zeka ve Webots Temas Fiziği Kusursuzlaştırması

- **Görev Tanımı:** Masanın üzerindeki dar ağızlı bardağın içine micro-dart fırlatılarak basket sokulması görevi (`turret_basket/`, `webots/worlds/turret_basket.wbt`).
- **2-Aşamalı Hiyerarşik Yapay Zeka Mimarisi:**
  1. **1. Aşama (Cup Mouth Tracker):** Bardağın gövde/taban merkezine değil, ağız çemberine odaklanan `aim_mouth_ratio = 0.12` hedefleme noktası ve Optuna TPE ile optimize edilmiş çevik optik takip.
  2. **2. Aşama (Ballistic AI Policy Network):** Analitik denklem yerine tez/danışman kısıtlarına uygun olarak 10.000 yörüngeli fizik güdümlü PPO/MLP sinir ağı politikası (`basket/models/cup_ballistic_policy.npz`). ToF LiDAR menziline göre gereken süper-elevasyon açısını (+21.8° - +22.6°) ve volan hızını (4.4 m/s) kestirir.
- **Düzeltilen Kritik Hatalar ve Fizik Motoru Düzeltmesi:**
  1. **Webots Trambolin Etkisi (ODE Contact Matrix):** Dart bardağın tam göbeğine girmesine rağmen `bounce = 0.5` kaldığı için 25 cm havaya geri sekiyordu. `WorldInfo -> contactProperties` içinde `cup_ceramic` ve `dart_foam` için `bounce 0.01`, `bounceVelocity 0.5` ve açısal sönümleme `0.35` yapılarak kinetik enerji emildi ve dart bardağın içinde kalarak resmen basket sağlandı.
  2. **Optik Açı Üzerine Balistik Ekleme Karmaşası:** Kamera bardağın ağzını `-1.5°` açıda gördüğü için, balistik açı bu ofsetin üstüne eklendiğinde (`-1.5° + 21.8° = +20.3°`) dart ön dudağa takılıyordu. Mutlak açıya ve `+0.8°` dikey paralaks telafisine geçilerek namlu tam `+22.6°`ye oturtuldu.
  3. **Servo Tırmanma ve Oturma Süresi (Settling):** 24 derecelik tırmanışta erken atışı önlemek için açı sensörü kontrolü (`tilt_settled < 0.25°`) ve `0.50 saniye` taban bekleme süresi getirildi.
  4. **Firmware Hız Limiti ve Güvenlik Doğrulaması:** STM32'deki `45.0 derece/saniye` hız limitinin ana direct-fire FCS'deki 2-4 derecelik küçük balistik düzeltmeler için `400 ms`lik spin-up+settle süresiyle %400 güvenlik marjına sahip olduğu ve optik görsel servomekanizmanın enkodersiz tam kararlılık sağladığı matematiksel ve deneysel olarak doğrulandı.

### FAZ 17: v3.1 Kapsamlı Güvenlik, Fizik, Rezidüel PPO ve Repo Hijyeni Denetimi

- **Güvenlik ve Donanım Koruması (`ENABLE_PHYSICAL_FIRE = 1` korundu):**
  - İnsan kilitlenme riski kaldırıldı: `turret_dart/config.py` içinden COCO `0` (`person`) sınıfı silindi; `turret_fcs/main.py` ve `webots_turret_fcs.py` içinde `weights/best.pt` yoksa `yolov8n.pt` yedeğine düşme iptal edildi (açık `FileNotFoundError`).
  - Webots Basket ve Dart denetleyicilerinde `SPACE` (E-STOP) ve `N` (İptal) aktif atış sekansını (`shot_in_progress`) anında keser hale getirildi.
  - STM32 `turret_basket/stm32/Core/Src/servo_driver.c` içindeki hatalı `PA8 (TIM1_CH1)` 20 kHz PWM çakışması kaldırıldı.
  - Her iki STM32 yazılımında volan ramp-down `uint32_t` taşması (`int32_t` clamp), E-STOP onay sayacı 1-fazla hatası, B1 E-STOP sırasında eski `FIRING` paketlerinin boşaltılması ve `Error_Handler()` içinde donanım PWM (`TIM1->CCR2 = 0`, `BDTR &= ~MOE`) kesimi düzeltildi.
  - Tüm Python seri port modülleri (`fcs_comm.py`, `basket_comm.py`, `dart_comm.py`) `threading.Lock`, 4096 bayt RX tampon tavanı, `math.isfinite` ve `time.monotonic()` ile güvenli hale getirildi.
  - `engagement.py` içine atış öncesi (`SPINUP`/`SETTLE`/`FIRING`) hedef kaybı iptali (`target_present=False`) eklendi; `main.py` ve `webots_turret_fcs.py` içinde `EVAL` (1.50 s) sırasında `LockManager`/LiDAR donmasını önlemek için `is_physical_firing` kullanıldı.
- **Fizik, Kinematik ve Seçenek B (`turret_basket` Karesel RK4 + Gerçek Rezidüel PPO):**
  - `webots_hardware_interface.py` içindeki ZOH servo lag bug'ı (`dt/tau = 1.07 -> 1.0`) tam ayrıklaştırmayla (`1 - exp(-dt/tau) = 0.656`) düzeltildi; `webots/balloon_profile.json` eksik virgül hatası giderildi.
  - `turret_basket` ve `turret_dart` kütleleri gerçek `0.0012 kg` / `0.00125 kg` değerlerine çekildi; CAD v10 `0.0570 m` paralaksı SSOT yapıldı; eğik LiDAR okuması `sin/cos` ile yatay ve dikey bileşenlere ayrıştırıldı.
  - `turret_basket/rl/cup_env.py` içindeki yarım-ağız kontrolü gerçek 2B ağız düzlemi geçişine (`simulate_cup_shot`) ve karesel hava direncine (`k = 0.0404 1/m`) geçirildi; `turret_basket/rl/train_rl.py` gerçek Stable-Baselines3 PPO rezidüel eğitimine yükseltildi (basket oranı %30 -> %86.0 DR / %100 deterministik).
  - `turret_dart` donanım ortamı 1.25 g karesel sürüklemeye geçirildi (%96.0 bullseye, 49.0/50 ort. puan).
  - `fcs_manager.py` ilk LiDAR okumasında arka duvar reddi (`wall_rejected`), `dob.py` gerçek Tip-1 DOB (`d_err/dt + prev_u/dt`, ilk kare sıçramasız) ve `turret_fcs/rl/` kırık importları düzeltildi.
- **Analiz Yolları, Grafikler ve Repo Hijyeni:**
  - `turret_fcs/analysis/` altındaki 15 betiğin kırık `FIG_DIR` / `LOGS_DIR` yolları düzeltildi, `plot_pipeline_latency_fig17.py` eklendi ve tüm Python + SVG grafikleri güncel kod/verilerden yeniden üretildi.
  - `.github/workflows/ci.yml` Windows ruff yolu (`turret_fcs turret_basket turret_dart tests webots`), `CITATION.cff`, `pyproject.toml`, `README.md`, çift `\r\r\n` satır sonları ve kopya basket analiz dosyaları temizlendi.

### FAZ 18: v3.1 Kontrolcü Yükseltmesi (15-D Simetrik PPO & Gecikme-Hizalı DOB), Devriye Pürüzsüzleştirme ve Dart Tahtası Challenge Paketi

- **Turret FCS Kontrol & Devriye İyileştirmeleri:**
  - **Gecikme-Hizalı Tip-1 DOB (`turret_fcs/dob.py`):** 90 ms (3 kare) kamera-servo taşıma gecikmesiyle hizalanmış komut kuyruğu ve basamak sıçrama koruması eklendi; Webots 9-senaryo Optuna Trial #108 (`dob_gain = 0.8403`, `dob_tau_s = 0.0825`, `max_dob_speed_deg_s = 26.2978`, `dob_deadband_low/high = 3.0993 / 4.9763`) ile statik eksen yön değişimi `%0.00` seviyesinde tutulurken hareketli hedef kilit oranı 3x–9.5x yükseltildi (`Cost: 11.100 -> 3.811`).
  - **Yol A Saf 15-D Simetrik PPO (`turret_fcs/rl_controller.py`, `turret_env.py`, `rl_v2-1_policy.npz`):** `obs_dim = 15, symmetric = True` (3 adımlı hata + eylem geçmişi), gürültüsüz ödül fonksiyonu, 14x120k Optuna + 400k eğitim + 120-denemelik sarmalayıcı Optuna (Trial #99: `deadband_pan/tilt = 0.3378 / 0.3297`, `taper_pan/tilt = 0.4620 / 0.2789`, `reversal_damping = 0.4117`, `in_flight_damping = 0.1287`) ile statik RMS `0.21 -> 0.15 derece` seviyesine indirildi (`Cost: 1.222 -> 1.216`).
  - **Devriye Titreme Önleme (Option B) & HUD Taşma Düzeltmesi:** `turret_fcs/stm32/Core/Src/servo_driver.c` & `main.c` içine yalnızca devriye modunda (`state == TRACKING && speed_pwm == 0`) çalışan 100 Hz mikro-interpolatör eklendi (aktif takipte 0 ms ek gecikme); `patrol_generator.py` 12.0 s C1-sürekli smoothstep ve vektörel merkeze dönüşle pürüzsüzleştirildi; `fcs_hud.py` içinde `PATROL: RTB BORESIGHT` kutu genişliği taşması giderildi.
  - `webots/worlds/turret_fcs.wbt` (`basicTimeStep 4`), `webots/tuning_params.json`, `webots_tuning.py`, `webots_flywheel_launcher.py` ve `webots_telemetry_logger.py` SSOT ile eşitlendi.
- **Turret Basket & Dart 15-D Takipçi ve Dart Challenge Özellikleri:**
  - `turret_basket` ve `turret_dart` 1. aşama takipçileri (`rl_tracker.py`) 15-D Simetrik PPO + sönümlenen yoldaki komut gözlemcisi (`tau = 0.145 s`) + Webots 6-mesafe Optuna Trial #1 (`RMS 0.266 deg, Overshoot 0.060 deg, Lock %100.0, Flip %0.00`) ile eşitlendi.
  - **Dart Tahtası 20-Dilim Hedefleme & 1:1 Çizim:** `turret_dart/dartboard_targets.py` ile `1–6` hızlı dilim ve `T` özel puan/dilim girişi eklendi; 1:1 basılabilir 38.0 cm tahta (`turret_dart/assets/dartboard_38cm_print.pdf`, `dartboard_38cm_300dpi.png`) ve birebir Webots dokusu (`webots/worlds/textures/dartboard_38cm.png`, `turret_dart.wbt`) üretildi.
  - **Yan Rüzgar Bozucusu & 2B Online Rüzgar Telafisi (ILC):** Webots'ta gerçek dart yan yüzey alanı (`k_side = 0.53`) üzerinden ayarlanabilir yan rüzgar (`W/X/Z`, `-3.0..+3.0 m/s`), `rl_ballistics.py` ve `dart_manager.py` içinde 2B atış-arası `pan_trim` + `tilt_trim` öğrenmesi ve Webots 3B yerel-tahta CCD yapışma düzeltmesi tamamlandı.
  - **FFT Alt-Piksel Hizalamalı `post_frame` Darbe Tespiti:** `turret_dart/yolo/dart_detector.py` içine `cv2.phaseCorrelate` tabanlı alt-piksel geri dönüş kayması (MG996R backlash) hizalaması, dairesel maske, medyan pozlama normalizasyonu ve parlak dart renk desteği eklendi (`<= 3 px` doğruluk).
  - **Tam Grafik Seti & Doğrulama:** `turret_dart/analysis/generate_dart_plots.py` (3 adet 300 DPI grafik) eklendi; tüm 30 Python figürü (20 FCS + 7 Basket + 3 Dart) güncel değerlerle yeniden çizildi; **71/71 pytest geçti, 0 ruff uyarısı**.

### FAZ 19: v3.2–v4.0 STM32 Donanım Güvenliği, Sim-to-Real Kinematik Eşitliği, Kalman VFF ve 5-Kontrolcü Webots Kalibrasyonu

- **STM32 Gömülü Güvenlik & Donanım Doğrulaması (`turret_fcs/stm32` & `turret_basket/stm32`):**
  - TIM1 volan PWM polaritesi (`TIM_OCPOLARITY_HIGH`), donanım kesme hata işleyicilerinde (`HardFault`, `BusFault`, `UsageFault`, `MemManage`) anında `Launcher_EmergencyStop()` çağrısı, TF-Luna LiDAR atomik double-buffering + 200 ms bayat veri zaman aşımı (`LUNA_TIMEOUT_MS = 200u`, zaman aşımında `d = 0u, s = 0u`), `UART_RxRingBuffer_Clear()` kritik bölge koruması ve `SERVO_TILT_MAX_DEG = 135.0f` senkronizasyonu tamamlandı; STM32CubeIDE `arm-none-eabi-gcc` ile tüm `.elf` hedefleri 0 uyarı / 0 hata ile derlendi.
- **Sim-to-Real Aktüatör & 3B Kinematik Eşitliği (Sıfır Ground-Truth Hilesi):**
  - `TurretEnv._apply_backlash` ve `WebotsActuatorPlant.apply_backlash` simetrik merkezli `+/- 0.805 derece` (`1.61 derece` toplam boşluk) modelinde birleştirildi; `dob.py` ve `p_controller.py` içinde `estimate` ile `record_applied` ayrıştırılarak kırpılmış gerçek motor adımı kaydedildi.
  - `webots_turret_basket.py` içindeki çift hız sınırlaması kaldırıldı; 2-eksenli LiDAR kapılama (`abs(err_pan) < 1.15` ve `abs(err_tilt) < 1.35`, dart için `2.5 derece`) hem Webots hem de gerçek donanım yöneticilerine (`basket_manager.py`, `dart_manager.py`) eklendi.
  - Webots basket balistiğinde sıfır ground-truth kullanarak yalnızca sensör açısı (`tilt_sensor_deg`), optik hata ve LiDAR mesafesi üzerinden CAD v10 3B pivot-kamera `(0.055, -0.0314) m` ve pivot-namlu `(0.075, +0.0256) m` rijit gövde trigonometrisi + `0.5 * backlash_deg` yukarı ön-telafisi uygulandı (3/3 Webots basket doğrulaması).
- **4 Optuna Paketi Yeniden Kalibrasyonu & Test Sözleşmeleri:**
  - Güncellenen 96 ms gecikmeli + 30 ms ZOH + merkezli 1.61 derece boşluklu tesis üzerinde DOB (Trial #108), RL Wrapper (Trial #99) ve Webots Cup/Dart Tracker (Trial #1: aşım `1.694 -> 0.060 derece`, maliyet `182.35 -> 5.42`) yeniden optimize edilerek tüm konfigürasyonlara ve 30 akademik grafiğe işlendi.
  - Webots `P` modu için `[O]` tuşuyla darbesiz (`set_enabled`) DOB aç/kapat desteği eklendi; `turret_fcs`, `turret_basket` ve `turret_dart` için tüm 7 mimari/akış/donanım SVG diyagramı tek üreteçten (`analysis/generate_diagrams.py`) canlı `CONFIG` verileriyle güncellendi.
  - Not (v3.3 Kök Dizin Birleştirmesi): Tüm görevlerin analiz betikleri ve figürleri kök `analysis/turret_{fcs,basket,dart}/`, dokümanları ise kök `docs/turret_{fcs,basket,dart}/` altına taşınmış; STM32 firmware tek ortak `stm32/` projesi (`turret_multimission.bin` / `.hex`) altında birleştirilmiş, root başlatıcı (`main.bat`, `mission_launcher.py`) ve PWM atış kalibrasyon paketi (`analysis/turret_basket/calibration/`) eklenmiştir.
- **v4.0 Production Release (Tam Şeytanın Avukatı Denetimi, 5-Kontrolcü Webots Kalibrasyonu & MATLAB/STM32 Bütünlüğü):**
  - `dob.py` yerine `velocity_ff.py` (`Trial #70`, VFF/P geri besleme ayrımı + `18.0 deg/s` tilt tavanı) getirildi; Saf P `Trial #103` (`rob9 = 153.343`, `P0 = %0.00`), P+VFF `Trial #70` (`rob9 = 126.145`, `P0 = %0.00`), 15-D Simetrik PPO `Trial #5` + 4-kadran Klein simetrisi `Z_2 x Z_2` + ZOH `gear_dir` + yaklaşma bölgesi pasif `0.0` durdurma (`rob9 = 103.318`), Basket Cup Tracker `Trial #158` (`cost = 1.507`, `lock = %99.48`, `flip = %0.00`), Dart Bullseye Tracker `Trial #94` (`cost = 10.136`, `lock = %53.65`, `6/6` mesafe) canlı Webots R2025a üzerinde doğrulandı.
  - MATLAB R2025b (`GM = 10.24 dB`, `PM = 60.12°`, Simulink SS `RMS = 1.881°`) ve STM32 firmware (`turret_multimission.bin = 13556 B`, `E-STOP` mandal koruması, `TIM_BDTR_OSSR`/`OSSI`, `b1_has_edge` tick-0, `NVIC_PRIORITYGROUP_4`) dahil tüm analizler/SVG'ler eşitlenip **95/95 pytest + clean ruff** ile mühürlendi.
- **Yerel Kalibrasyon Araçları, Merkezi Loglar ve Webots Opt-In Telemetri (v4.0+):**
  - Fiziksel tezgâh kalibrasyon betikleri ([hardware_optical_calibration.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/system/python/hardware_optical_calibration.py), `run_hardware_calibration.bat`, `analysis/turret_basket/calibration/*` ve kalibrasyon testleri) GitHub'da takip edilir; gerçek donanım telemetrisinden üretilen ara raporlar (`docs/reports/`) GitHub'da izlenmez (`.gitignore`).
  - Üç görev için gerçek zamanlı telemetri kök [logs/](file:///c:/YTU/turret-multimission/logs/) altında standart `logs/turret_{fcs,basket,dart}/YYYY-MM-DD/` hiyerarşisinde toplanır ([turret_fcs/telemetry.py](file:///c:/YTU/turret-multimission/turret_fcs/telemetry.py), [turret_basket/telemetry.py](file:///c:/YTU/turret-multimission/turret_basket/telemetry.py), [turret_dart/telemetry.py](file:///c:/YTU/turret-multimission/turret_dart/telemetry.py), [mission_launcher.py](file:///c:/YTU/turret-multimission/mission_launcher.py)).
  - Webots simülasyonları normal açılışta diske log yazmaz; yalnızca `WEBOTS_TELEMETRY_ENABLED=1` / `WEBOTS_TELEMETRY_PATH` (FCS), `CUP_TELEMETRY_CSV` (Basket) veya `DART_TELEMETRY_CSV` (Dart) verildiğinde `webots/logs/YYYY-MM-DD/` altına kaydeder.
  - GitHub CI test paketi **99/99** testtir (yerel kalibrasyon testleriyle birlikte toplam **110/110** test).

### FAZ 20: v4.1 İki Aşamalı 6-Çalışma Optuna Hattı, MATLAB R2025b Gelişmiş Kontrol Paketi ve Kalman/VFF/Dart İyileştirmeleri

- **2 Aşamalı Python-to-Webots Optuna Kayıt Defteri ve Orkestrasyon (`optuna_registry.py`, `run_optuna_pipeline.py`):**
  - 6 çalışmanın tümü (`fcs_p`, `fcs_rl`, `fcs_kalman`, `fcs_vff`, `basket_cup`, `dart_tracker`) tek SSOT kayıt defterinde toplandı.
  - Aşama 1 (hızlı Python Optuna TPE -> izole `*_python_presweep.json`), üretim dosyalarını ezmeden adayları üretip Aşama 2 paralel Webots Optuna TPE çalışmasına (`Trial #0` aktif prod + `Trial #1..3` sıcak başlangıç) besler; eski tekil `run_all_webots_optuna.py` ve çakışan kalıntı JSON/betikler temizlendi.
  - Yeni [optimize_kalman_webots.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/kalman/optimize_kalman_webots.py) (100 Webots denemesi) ve [optimize_kalman_vff.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/controllers/p/optimize_kalman_vff.py) (150 Python ön taraması) eklendi.
- **v4.1 Seçici Terfi & Dijital İkiz Kalibrasyonu:**
  - `fcs_kalman` (`Trial #98`), `fcs_vff` (`Trial #62`), `dart_tracker` (`Trial #95`) terfi edildi; eski v4.0 ayar/DB snapshot'ları yerelde `scratch/v4_0_prod_archive/` altında arşivlendi.
- **MATLAB R2025b Gelişmiş Doğrulama Paketi & Birleşik 3B CCD:**
  - Z-düzlemi `S(z)`/`T(z)` + 27-köşeli mu/disk marjı + Describing Function (`robust_nonlinear_stability_analysis.m`), Stateflow MIL (`turret_mil_stateflow.slx`), doğrusal MPC benchmarkı (`mpc_vs_controllers_benchmark.m`), 2-DOF Simscape Multibody (`turret_simscape_multibody.slx`) ve analitik Kalman DARE / Dart ILC / Basket 3B duyarlılık (`kalman_ilc_ballistics_analysis.m`) eklendi; Basket/Dart 3B CCD fonksiyonları ([check_cup_ccd_3d](file:///c:/YTU/turret-multimission/turret_basket/rl_ballistics.py), [check_dartboard_ccd_3d](file:///c:/YTU/turret-multimission/turret_dart/rl_ballistics.py)) ortak modüllere çekildi.

### FAZ 21: v4.2 2-Aşamalı Optuna & Webots Geometri/Skorlama Düzeltmeleri ve 4 FCS Çalışmasının Nedensel Yeniden Kalibrasyonu

- **Webots Optuna Değerlendirici ve Geometri Hatalarının Giderilmesi:**
  - **1.0 m -> 1.5 m Senaryo Düzeltmesi:** Webots dünyasında (`turret_fcs.wbt`) balon küre merkezi (`fixed_y - 0.385`) ve C270 kamerası (`y = +0.055`) nedeniyle `fixed_y = 1.0 m` senaryoları gerçekte `0.560 m` mesafede `756x757 px` (`571,863 > max_area 400,000 px^2`) ürettiği için hedef merkezlenince `TargetSelector` tarafından reddediliyordu ve skorlamada sahte uçurumlar (`P8` `14 vs 15` kare eşiği ve eski pencere artıkları) yaratıyordu. `1.5 m` (`1.060 m` gerçek kamera mesafesi, `399x400 px`, `159,609 px^2`) ile değiştirildi ve tüm 10 senaryoda `%100.0` tespit kapsaması sağlandı.
  - **`_score_det_arrays` & Kalman Zemin Gerçeği Düzeltmesi:** Profil 8 `14 vs 15` kare uçurumu kaldırıldı, ilk `0.16 s` (3 karelik bayat gözlem artığı) dışlandı, ilk 3 kare medyanı ve düzgün kapsam cezası eklendi. [optimize_kalman_webots.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/kalman/optimize_kalman_webots.py) içindeki `gy = dist_m` hatası gerçek kamera mesafesi `dist_m - 0.440` olarak düzeltildi.
  - **`P0_200cm` Oturmuş Statik Pencere & `P3` Çevik Sinüs (`15 derece/s`):** Webots dünyasında `P0_200cm` başlangıçtaki `+6.3 derece` dikey basamak tırmanışı (`0..1.0 s`) sonrası `t >= 1.0 s` oturmuş statik pencerede (`compute_static_guard_penalty`) sıfır osilasyon ve `>= %95` kilit arandı; `2.0 m` ve `3.0 m`'deki tekrarlı `P2` yerine `P3` Çevik Sinüs (`15 derece/s`) konularak `p8_300cm` süresi `7.0 s`'ye eşitlendi.
  - **2-Aşamalı Füzyon Hizalaması:** Aşama 1 Python ön taramaları Webots-hizalı 15 ms ODE motor kaskadı, `k = 6` (`min_norm_dist = 0.18` azalan eşik merdiveni) sıcak başlangıç ve Aşama 2 boyut ölçekli `recommended_webots_startup_trials` ile eşitlendi; `ego_tau_s` arama alt sınırı `CONFIG.mount.servo_tau = 0.030 s` ile tutarlı hale getirildi.
- **Nedensel Sırayla Yeniden Koşturulan 4 FCS Çalışması (`fcs_p -> fcs_rl -> fcs_kalman -> fcs_vff`):**
  - `fcs_p` (`Trial #145`, `160` deneme): maliyet `-1.959 -> -31.384`, RMS `2.84 -> 2.17 derece`, kilit `%59.2 -> %71.4`, `P0` oturmuş (`t>=1s`) flip `%0.00` (`lock %100.0`), `P3_200cm` kilit `%22.5 -> %57.8`; parametreler `kp = (0.2792, 0.1707)`, `deadband = (0.3092, 0.2696)`, `cmd_accel = (665.69, 316.54)`, `in_flight_damping = 0.8942`, `alpha = 0.9751`.
  - `fcs_rl` (`Trial #98`, `120` deneme): maliyet `-33.951 -> -47.408`, RMS `2.35 -> 2.19 derece`, kilit `%72.1 -> %75.8`, `P0` oturmuş flip `%0.00` (`lock %100.0`); parametreler `deadband = (0.3160, 0.2716)`, `taper = (0.2686, 0.2290)`, `reversal_damping = 0.9455`, `in_flight_damping = 0.6565`.
  - `fcs_kalman` (`Trial #58`, `100` deneme, yeni P üzerinde): maliyet `5.349 -> 4.137`, hız RMSE `3.21 -> 2.29 deg/s`, işaret hatası `%0.59 -> %0.29`, `P0` statik kaçak `0.000 deg/s`; parametreler `sigma_a = 587.01`, `r_var = 4.4623`, `deadband = (28.16, 40.56) px/s`, `ego_tau_s = 0.0726 s`.
  - `fcs_vff` (`Trial #65`, `80` deneme, yeni P + yeni Kalman üzerinde): maliyet `-50.043 -> -73.579`, RMS `1.92 -> 1.66 derece`, kilit `%81.3 -> %87.8`, `P0` tam-epizo flip `%3.57 -> %0.00`, `P3_200/300` kilit `%87.7 / %88.2`; parametreler `vff_gain = 0.9841`, `vff_deadband = (2.8176, 4.3800) deg/s`, `max_vff_speed_deg_s = 19.6374 deg/s`.
  - `dart_tracker` (`Trial #142`, `8D`, `3.0 s` senaryo, `160` deneme): Basket ile eşitlenerek `cmd_accel_pan/tilt` arama uzayına açıldı (`in_flight_damping` üst sınırı `1.75`) ve `1.8 s` erken kesilme düzeltildi; maliyet `4.342 -> 2.891`, RMS `0.307 -> 0.096 derece`, `6/6` mesafede kilit `%100.0`, aşım `0.000 derece`, flip `%0.00` (`deadband = 0.0445/0.0564`, `taper = 1.4628/2.5273`, `in_flight_damping = 1.5880`, `reversal_damping = 0.9481`, `cmd_accel = 198.26/106.29`).
- **MATLAB R2025b, Python Grafikler & Doğrulama:**
  - MATLAB `P + 3-Kare Smith Predictor`: nominalde `GM = 8.46 dB`, `PM = 57.04 derece` (`Z-düzlemi Ms = 1.844`), 27-köşeli belirsizlik taramasında `+Smith` ile **`27/27` kararlı** (`mu = 1.186` Pan, `1.933` Tilt `> 1.0`, `d=4` en kötü durumda `3.25 / 5.32 dB` DGM; Smith-siz Saf P `24/27`, `mu = 0.328`); Describing Function `+Smith + Soft DB` ile her iki eksende `0.00 flips/s` (`SS RMS = 0.000 deg`); Stateflow MIL `4/4` geçti (`P+VFF Figure-8 RMS = 2.141 deg`); Simscape `Pan 32.6x / Tilt 11.0x` tork marjı; Kalman DARE faz gecikmesi `70.6 ms` (`%100.0` glitch yakalama).
  - Tüm Python/MATLAB/Optuna figürleri yenilendi, `113` test + `ruff` tam geçti, sürüm `v4.2` olarak etiketlendi ve tüm GitHub Release notları (`v1.0..v4.2`) tek iki dilli şablonda standartlaştırıldı.

---

## 3. "Neden Böyle Yaptık?" Arşivi (Jürinin Sorabileceği Kritik Savunmalar)

| Soru / Konu | Verilecek Bilimsel ve Mühendislik Cevabı |
|---|---|
| **Neden türev (D-termi) kullanmadınız?** | Kamera ve YOLO tespit gürültüsünün türevi servolarda yüksek frekanslı mekanik titreşime (chattering) ve dişli aşınmasına yol açar. STM32 pozisyon biriktiricisi ayrık zamanda saf integratör olduğu için yumuşak ölü bölgeli ve 3-kare Smith Predictor sönümlemeli (`in_flight_damping = 0.8942`) Tip-1 P kontrolcü statik hedeflerde hatayı ölü bölge sınırları içerisine (Pan ±0.3092°, Tilt ±0.2696°, `Trial #145`) asimptotik olarak çekip sıfır motor titreşimi sunar. Hareketli hedeflerdeki sonlu rampa hatası Kalman lead'i ve P modunda `[F]` tuşuyla opsiyonel açılabilen Kalman Velocity Feedforward (`vff_enabled = False` varsayılan) ile karşılanır; hızlı manevralarda ise 15-D Simetrik PPO RL devreye girer. |
| **Neden integral (Ki) kullanmadınız?** | STM32 gömülü yazılımındaki pozisyon biriktiricisi (`theta_k = theta_{k-1} + delta`) ayrık zamanda saf integratördür (z/(z-1)). Harici Ki integrali sistemi Tip-2 yaparak çift kutuplu rezonans faz çökmesine ve kontrolsüz salınıma (limit cycle) sürükler. |
| **Neden ölü bölgeye yumuşak geçiş (Soft Deadband) koydunuz?** | Sert eşikli ölü bölge, eşik sınırında anlık basamak darbesi üreterek dişli boşluğuyla (backlash) birleştiğinde yüksek frekanslı mekanik titreşime yol açar. Yumuşak ölü bölge hatayı sıfırdan başlatarak sıfır jerk ile kalkış sağlar. |
| **Neden MPC veya LQR değil de PPO RL?** | Sistemde analitik olarak modellenmesi zor olan süreksiz doğrusal olmayanlıklar vardır (ölü bölge, 0.1° UART kuantalaması, 1.61° dişli boşluğu, 90.0 ms uçtan uca taşıma gecikmesi). PPO, bu rastgeleleştirilmiş POMDP ailesi üzerinde çevrimdışı eğitilmiş amortize bir optimal politika sunar; çalışma zamanında tek ileri geçiş maliyeti 0.17 ms'dir. |
| **Eylem geçmişi (Action History) neden gözlem uzayında?** | Smith Predictor ilkesine göre, 90.0 ms (3 kare) gecikmeli bir sistemde ajan doğru karar verebilmek için motora gönderilmiş ama henüz kameraya yansımamış olan "yoldaki komutları" (in-flight commands) bilmek zorundadır. 15-D simetrik durum uzayında 4 adımlı eylem geçmişi (`act_t-1..t-4`) ve dişli temas yönü (`gear_dir`) yer alır. |
| **Kalman inovasyon kapısı (100 px + NIS) nasıl evrildi?** | v2.0 (FAZ 14) döneminde ego-hareket belirsizliği eklenmemiş ham NIS kapısı (`S ~ 9.2 px`) normal taret manevralarını aykırı değer sayarak 5400 karede 302 sahte reset üretmişti; bu nedenle 150 px artık kapısına geçilmişti. v3.x/v4.0 (`kalman_filter.py`) ile CWNA süreç gürültüsü, 3 kare gecikme hizalı `ServoMotionEstimator` ve ego/backlash varyansı (`ego_var_x/y`) eklendikten sonra hem fiziksel `100 px` tekil sıçrama kapısı hem de %99.9 Ki-kare NIS kapısı (`chi2 > 13.8155`) birlikte güvenle çalışır hale getirildi; 3 kare tutarlı sıçramada aday yörünge geri oynatılır (`replay`). |
| **RL gözlem uzayında neden harici Kalman hızı yok?** | Eski 11-D mimaride (FAZ 14) taret hızlı dönerken ego-hareket faz gecikmesinden kaynaklanan sahte Kalman hızının pozitif geri besleme (limit cycle) ürettiği tespit edildi ve çalışma zamanında hız gözlemi `0.0` olarak sabitlendi. Güncel 15-D Simetrik PPO (`rl_v2-1_policy.npz`) mimarisinde ise hız sütunları gözlem uzayından tamamen kaldırıldı (`[err(2), d_err(2), dist(1), act_t-1..t-4(8), gear_dir(2)]`); Kalman hızı balistik lead, HUD/telemetri ve P modunda `[F]` ile açılan VFF için kullanılır. |
| **Atış anında neden basamak sıçraması olmuyor?** | Kademeli atış senkronizasyonu devrededir: Y tuşundan sonra 0.25 s SPINUP/SLEW ile taret balistik önleme ve süper-elevasyon açısına gider; ardından 0.15 s SETTLE ile komut sabit tutulup servo lag/backlash oturur (lead/gravity canlı kalır). Sonra 80 ms solenoid darbesi uygulanır ve taret 250 ms RECOVER (`recovery_time_s = 0.25 s`) aşamasında optik merkeze döner. EVAL 1.5 s gösterilirken ilk 0.75 s (22 kare) kilit muafiyeti uygulanır. |

---

## 4. Temel Kod Dosyaları ve İşlev Haritası

- [config.py](file:///c:/YTU/turret-multimission/turret_fcs/config.py): SSOT (Single Source of Truth) merkezi konfigürasyon; optik, aktüatör, kontrolcü ve yol parametreleri.
- [main.py](file:///c:/YTU/turret-multimission/turret_fcs/main.py): Ana atış kontrol döngüsü, OpenCV video işleme, klavye kontrolleri.
- [mission_launcher.py](file:///c:/YTU/turret-multimission/mission_launcher.py): Ortak kamera (`CameraThread`) ve STM32 seri portu üzerinde `[F1] FCS / [F2] BASKET / [F3] DART` canlı görev değiştirici.
- [telemetry.py](file:///c:/YTU/turret-multimission/turret_fcs/telemetry.py): v2 Telemetri kaydedicisi (35 kolon, hedef kutu boyutu, angajman evresi ve LiDAR ToF menzil kapılama dahil, gerçek kamera hatası ve kalıcı dosya tanıtıcılı I/O), oturum özeti (`.meta.json`) ve taktiksel olay günlüğü (`_events.csv`); çıktıları `logs/turret_fcs/YYYY-MM-DD/` altına yazar.
- [turret_basket/telemetry.py](file:///c:/YTU/turret-multimission/turret_basket/telemetry.py), [turret_dart/telemetry.py](file:///c:/YTU/turret-multimission/turret_dart/telemetry.py): Basket ve Dart görevleri için `logs/turret_{basket,dart}/YYYY-MM-DD/` tamponlu CSV ve olay günlüğü kaydedicileri.
- [fcs_manager.py](file:///c:/YTU/turret-multimission/turret_fcs/fcs_manager.py): Durum makinesi (Arama, Tespit, Takip, Kilit, Ateşleme), balistik motoru, A/B mod yönetimi (`P` vs `RL`), menzil kapılama, 1. derece aktüatör gözlemcili ego-hareket telafisi (`ego_tau_s = 0.0693 s`, geri Euler ayrıklaştırması, ego için komut modeli), hedef kaybında kontrolcü komut belleği temizleme (`on_target_lost`).
- [ballistics.py](file:///c:/YTU/turret-multimission/turret_fcs/ballistics.py): 1.2 g sünger dart aerodinamik sürükleme katsayısı, RK4 süper-elevasyon, uçuş süresi ve düşüş çözücüsü.
- [p_controller.py](file:///c:/YTU/turret-multimission/turret_fcs/p_controller.py): Üretim P; tek EMA (`alpha_filter = 0.9751`), saf oransal (`Kp_pan=0.2792, Kp_tilt=0.1707`, `deadband=0.3092/0.2696 deg`), pan 665.69 / tilt 316.54 derece/s^2 komut ivme sınırı (`a * dt^2`), asimetrik frenleme + 3-kare Smith Predictor (`in_flight_damping = 0.8942`), gerçek uygulanan komut senkronizasyonu (`record_applied`), hedef kaybında komut sıfırlaması (`on_target_lost`).
- [velocity_ff.py](file:///c:/YTU/turret-multimission/turret_fcs/velocity_ff.py): Kalman Velocity Feedforward (`VelocityFeedforward`); `dob.py` yerine geçti, ego-kompanzasyonlu `KalmanFilter` hız vektörünü yumuşak hız ölü bölgesi (`0.5427 - 3.4620 derece/s`) + kazanç (`0.8099`) + tavan (`22.5600 derece/s`) üzerinden P moduna ekler (`Trial #12`, `[F]` ile darbesiz aç/kapat, varsayılan kapalı).
- [kalman_filter.py](file:///c:/YTU/turret-multimission/turret_fcs/kalman_filter.py): Hedef durum kestirimi ve ego-hareket modeli; Webots `Trial #143` CV Kalman filtresi (`r_var = 5.1912 px^2`, `sigma_a = 596.41 px/s^2`, çıkış hız ölü bölgesi `37.06 - 55.52 px/s`), `ServoMotionEstimator` (`ego_tau_s = 0.0693 s`, merkezli backlash) ve `rotated_pixel_shift` birleşik yapısı.
- [optuna_registry.py](file:///c:/YTU/turret-multimission/analysis/optuna_registry.py), [run_optuna_pipeline.py](file:///c:/YTU/turret-multimission/analysis/run_optuna_pipeline.py) ve [static_tracker_scoring.py](file:///c:/YTU/turret-multimission/analysis/static_tracker_scoring.py): 6 Optuna çalışmasının ortak SSOT arama uzayı, 2 aşamalı Python-to-Webots orkestratörü ve Basket/Dart ortak statik takipçi maliyet motoru.
- [rl_controller.py](file:///c:/YTU/turret-multimission/turret_fcs/rl_controller.py) ve [symmetric_policy.py](file:///c:/YTU/turret-multimission/turret_fcs/rl/symmetric_policy.py): Üretim RL; saf PPO (`450k` `cand1_t0_seed42`), 15-64-64-2 Simetrik NumPy MLP ile `equivariant_film_v1` + `9/15/21-D` gözlem desteği (SB3/torch bağımsız, 4-kadran Klein simetrisi `Z_2 x Z_2`), ölçülen bbox gözlemi (`d_err_ema_alpha = 0.7309`). Üretimde `deadband_only` modundadır (`taper = 0.0 / 0.0`, `in_flight_damping = 0.0`, `reversal_damping = 1.0`, pan `0.3160°` / tilt `0.2716°` ince servo ölü bölgesi); tam sarmalayıcı (`Trial #129`) arşivde korunur. Tüm eşikler `CONFIG.rl` / `CONFIG.control` içinden gelir.
- [export_rl_policy.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/controllers/rl/export_rl_policy.py): PPO zip modelini SB3'ten bağımsız `rl_v2-1_policy.npz` artifact'ine aktarır ve ileri geçişi doğrular.
- [rl_diagnose.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/controllers/rl/rl_diagnose.py) ve [run_zero_wrapper_overnight.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/controllers/rl/run_zero_wrapper_overnight.py): Üretim RL / ham politika teşhis aracı ve gece boyu `100 x 2 x 320k` + `5 x 3 x 450k` PPO tarama orkestratörü.
- [p_profile_sweep.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/controllers/p/p_profile_sweep.py): 6 profil x 8 kazanç Webots taraması ve limit-cycle sınıflandırması.
- [fcs_hud.py](file:///c:/YTU/turret-multimission/turret_fcs/fcs_hud.py): Askeri standartta dinamik taktiksel HUD arayüzü ve renk disiplini (Yeşil, Mavi, Kırmızı).
- [lock_manager.py](file:///c:/YTU/turret-multimission/turret_fcs/lock_manager.py): Dinamik kilit toleransı ve kademeli Gauss vuruş olasılığı (`hit_probability`).
- [fcs_comm.py](file:///c:/YTU/turret-multimission/turret_fcs/fcs_comm.py): STM32 ile 115200 Baud ikili (binary) UART paketi alışverişi, 0.1° altı kuantalama biriktiricisi.
- [camera_thread.py](file:///c:/YTU/turret-multimission/turret_fcs/camera_thread.py): Watchdog korumalı, sıfır gecikmeli kamera iş parçacığı.
- [patrol_generator.py](file:///c:/YTU/turret-multimission/turret_fcs/patrol_generator.py): Lissajous eğrisi parametrik hava sahası tarama devriyesi.
- [turret_env.py](file:///c:/YTU/turret-multimission/turret_fcs/rl/turret_env.py) ve [sysid_profile.py](file:///c:/YTU/turret-multimission/turret_fcs/rl/sysid_profile.py): `9/15/21-D` (`raw_history_21`) ve `30-D privileged_critic` destekli simülasyon ortamı; merkezlenmiş `+/-0.5*backlash` (`1.61 derece`) ölü bantlı histerezis, `33.3 - 55.5 ms` (`18 - 30 FPS`) dalgalanması, gecikmeli sensör kuyruğu + taze eylem geçmişi ve [fit_turret_env_sysid.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/system/python/fit_turret_env_sysid.py) ile tanımlanan Webots sysid profili.
- [train_rl.py](file:///c:/YTU/turret-multimission/turret_fcs/rl/train_rl.py): Simetrik PPO eğitim motoru (`350k` CLI varsayılanı; üretimdeki `rl_v2-1_policy.npz` modeli `450k` `cand1_t0_seed42` eğitimidir).
- [webots_env.py](file:///c:/YTU/turret-multimission/turret_fcs/webots_env.py), [setup_env.bat](file:///c:/YTU/turret-multimission/setup_env.bat) ve [setup_env.sh](file:///c:/YTU/turret-multimission/setup_env.sh): Çapraz platform kurulum betikleri, Webots yürütücü çözümleyicisi ve `runtime.ini` üreticisi.
- [webots_turret_fcs.py](file:///c:/YTU/turret-multimission/webots/controllers/webots_turret_fcs/webots_turret_fcs.py): Webots dijital ikiz ana döngüsü; üretim FCS/HUD modüllerini kullanır, kademeli SPINUP/SETTLE/FIRING sekansı içerir.
- [webots_tuning.py](file:///c:/YTU/turret-multimission/webots/controllers/webots_turret_fcs/webots_tuning.py): Webots-only Kp/max_output override, profil tavanı ve telemetri metadata'sı; varsayılan P kazançları `CONFIG.control.kp_pan/kp_tilt` ile aynıdır.
- [system_identification.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/system/python/system_identification.py): Sentetik nominal SOPDT/FOPDT analizi; gerçek telemetriye fit yapmaz, ölçülmüş tau/backlash üretmez.
- [hardware_optical_calibration.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/system/python/hardware_optical_calibration.py): Fiziksel taret üzerinde tek koşumda optik backlash/deadband, uçtan uca gecikme, asimetrik servo `tau` ve TF-Luna ofsetini ölçen kalibrasyon aracı.
- [weights.py](file:///c:/YTU/turret-multimission/turret_fcs/weights.py): GitHub Releases varlıklarından (Release Assets) model ağırlıklarını (`best.pt`, `yolov8n.pt`, `webots_assets.zip`) otomatik indiren yardımcı modül.
- [engagement.py](file:///c:/YTU/turret-multimission/turret_fcs/engagement.py): Ayrıştırılmış 5 aşamalı atış ve hedef angajman durum makinesi (`SPINUP`, `SETTLE`, `FIRING`, `RECOVER`, `EVAL`).
- [presenter.py](file:///c:/YTU/turret-multimission/turret_fcs/presenter.py): Ayrıştırılmış taktiksel HUD çizim ve sunum katmanı.
- [keymap.py](file:///c:/YTU/turret-multimission/turret_fcs/keymap.py): Operatör klavye kontrolleri ve mod geçişleri işleyicisi.
- [main.c](file:///c:/YTU/turret-multimission/stm32/Core/Src/main.c): Tüm üç görev için ortak STM32F401RE firmware'i (100 Hz servo/LiDAR döngüsü, devriye mikro-interpolasyonu, IWDG, heartbeat, mandallı E-stop).
- [basket_manager.py](file:///c:/YTU/turret-multimission/turret_basket/basket_manager.py), [rl_tracker.py](file:///c:/YTU/turret-multimission/turret_basket/rl_tracker.py), [rl_ballistics.py](file:///c:/YTU/turret-multimission/turret_basket/rl_ballistics.py), [turret_basket/protocol.py](file:///c:/YTU/turret-multimission/turret_basket/protocol.py): Kupa bardağı basketi görevi orkestratörü, 15-D Simetrik PPO Cup Mouth Tracker (`Trial #4`) ve 1.2 g karesel RK4 + Gerçek Rezidüel PPO balistik çözücüsü.
- [dart_manager.py](file:///c:/YTU/turret-multimission/turret_dart/dart_manager.py), [dartboard_targets.py](file:///c:/YTU/turret-multimission/turret_dart/dartboard_targets.py), [rl_ballistics.py](file:///c:/YTU/turret-multimission/turret_dart/rl_ballistics.py), [turret_dart/presenter.py](file:///c:/YTU/turret-multimission/turret_dart/presenter.py), [turret_dart/protocol.py](file:///c:/YTU/turret-multimission/turret_dart/protocol.py): 20-dilim dart tahtası orkestratörü (`Trial #208`), hedef geometrisi, 1.25 g karesel RK4 balistik ve 2B online rüzgar telafisi (ILC).
- [test_portability.py](file:///c:/YTU/turret-multimission/tests/platform/test_portability.py), [test_stm32_c_firmware.py](file:///c:/YTU/turret-multimission/tests/platform/test_stm32_c_firmware.py): Çapraz platform kurulum, Webots `runtime.ini`, host `gcc` STM32 C modül doğrulaması ve paketlenebilirlik sözleşme testleri (`148` testlik paket).
- [firmware.md](file:///c:/YTU/turret-multimission/docs/turret_fcs/firmware.md): CubeIDE derleme, ST-Link flaşlama, pinout ve bekçi köpeği kılavuzu.
- [reproducibility.md](file:///c:/YTU/turret-multimission/docs/turret_fcs/reproducibility.md): Test, RL eğitim ve tekrar üretilebilirlik kılavuzu.

---

## 5. Yeni Bir Sohbet Açıldığında Hatırlanacaklar

Yeni bir sohbet açıldığında asistan bu dosyayı okur okumaz:

1. Sistemin **v4.3 Production Release** sürümünde olduğunu; Hava Savunma (`turret_fcs`), Kupa Basketi (`turret_basket`) ve Dart Tahtası (`turret_dart`) üç alt-sistemini standart monorepo altında birleştirdiğini; `450k cand1_t0_seed42` 15-D Simetrik PPO (`rl_v2-1_policy.npz`, `equivariant_film_v1` + `9/15/21-D` desteği, 4-kadran Klein simetrisi `Z_2 x Z_2`, FCS üretimde `deadband_only` ve tam sarmalayıcı `Trial #129` arşivde, Basket `Trial #4` / 240 deneme, Dart 8D `Trial #208` / 240 deneme, üç görevde byte-özdeş politika `SHA256 = A3F60415...`), `dob.py` yerine geçen Kalman Velocity Feedforward (`velocity_ff.py`, Webots `Trial #12`, P modunda `[F]` tuşuyla darbesiz aç/kapat), Webots `Trial #143` CV Kalman filtresi (`r_var=5.1912`, `sigma_a=596.41`, `ego_tau_s=0.0693`), STM32 100 Hz devriye mikro-interpolasyonu, karesel RK4 + Gerçek Rezidüel PPO basket balistiği, 20-dilim dart hedefleme + 2B rüzgar telafisi (direkt karesel RK4 balistik çözücü + karesel yan rüzgar ILC), FFT alt-piksel hizalamalı `post_frame` darbe tespiti ile GitHub CI'da **148 testin** (`test_portability.py`, host `gcc` C firmware testleri ve kalibrasyon testleri dahil) geçtiğini; ağırlık varlıklarının `v4.3` release'inden indirildiğini (`DEFAULT_RELEASE_TAG = "v4.3"`), merkezi logların `logs/turret_{fcs,basket,dart}/YYYY-MM-DD/` altında tutulduğunu ve Webots loglarının yalnızca açık env flag ile opt-in üretildiğini,
2. RL politikasının `rl_v2-1.zip` / `rl_v2-1_policy.npz` olduğunu; eski modellerin ve ara denemelerin silindiğini, üretim çıkarımının SB3/torch bağımsız yapıldığını,
3. Varsayılan ve tek P/RL kontrolcülerinden varsayılanın **Saf P** (tek EMA `alpha=0.9751`, saf oransal, Webots 160-trial Optuna `Trial #145`: `Kp_pan=0.2792 / Kp_tilt=0.1707`, `deadband=0.3092 / 0.2696 deg`, `cmd_accel=665.69 / 316.54 deg/s^2`, `in_flight_damping=0.8942`, `vff_enabled=False` — `[F]` ile Kalman VFF `Trial #12` açılır) olduğunu; eski kontrolcü, seçici ve `dob.py`'nin silindiğini, v1.3 davranışı için `v1.3` etiketinin kullanıldığını,
4. Asla LaTeX / dolar işareti (`$`) kullanmaması gerektiğini,
5. Kodda veya tezde yapılacak her yeni geliştirmenin yukarıdaki mimari ve güvenlik disiplinine bağlı kalması gerektiğini,
6. Kalman filtresinin FAZ 9, FAZ 14, FAZ 15, FAZ 20, FAZ 21 ve FAZ 22 (`Trial #143`: `r_var = 5.1912`, `sigma_a = 596.41`, çıkış ölü bölgesi `37.06 - 55.52 px/s`, `ego_tau_s = 0.0693 s`) ile sabit hızlı (CV) + 100 px / NIS inovasyon kapılı ve aday geri oynatmalı yapıya kavuştuğunu; adaptif Q, dönüş override'ı, ivme sınırı, 3-kare eğim ve çıkış EMA'sının kaldırıldığını, test paketinin konsolide ve yeşil olduğunu anında bilir.
7. P'in FAZ 10, FAZ 14, FAZ 15 ve Webots Optuna TPE (`Trial #145`) ile kararlılaştırıldığını; çift EMA, 0.20 derece/kare pan slew ve yapay kazanç planlamasının kaldırıldığını, ivme sınırının `665.69 / 316.54 derece/s^2` (`in_flight_damping = 0.8942`) olduğunu, tabanın `0.2792 / 0.1707` (`deadband = 0.3092 / 0.2696 deg`, MATLAB `P+Smith`: `GM = 8.46 dB`, `PM = 57.04 deg`, Z-düzlemi `Ms = 1.844`) olduğunu, canlı telemetri sistem tanılama modelinin (`tau = 30.0 ms`, `theta = 90.0 ms`, `backlash = 1.61 deg`) `turret_fcs/config.py` (SSOT) ile tam uyumlu olduğunu bilir.
8. **DOB -> Kalman VFF Geçişi:** `dob.py` ham `u(k-3)/dt` türevi kullandığı için `P8` köşe girişinde yüksek yön değişimi (`%6.9 - %11.5`) ve statikte titreme üretiyordu; ego-hizalı Kalman (`ServoMotionEstimator` + `rotated_pixel_shift`, `Trial #143`) + VFF geri besleme ayrımı + yumuşak hız ölü bölgesi (`0.5427 - 3.4620 deg/s`, `gain = 0.8099`, `max = 22.5600 deg/s`, Webots Optuna `Trial #12`) ile statik `P0` flip `%0.00` ve statik hız sızıntısı `0.000 deg/s` seviyesinde tutulurken 9-senaryo maliyet `-69.777 -> -70.940` düzeyine indirildi ve `[F]` tuşuna atandı.
9. RL'in v2.0'de saf PPO'ya çevrildiğini; P harmanının kaldırıldığını, eski 11-D modellerde hız gözleminin ego faz gecikmesi kaynaklı osilasyon nedeniyle `0.0` yapıldığını, güncel 15-D Simetrik PPO'da (`rl_v2-1_policy.npz`) ise hız sütunlarının gözlemden tamamen çıkarıldığını bilir.
10. FAZ 12'de repo geneli denetim yapıldığını; hedef seçici histerezis/ID kapısı, UART RX tamponu ve eksen-bazlı residue, Webots tuning varsayılanları, HUD spin-up süresi, gerçek telemetri hatası/latency'si ve firmware ölü API'lerinin düzeltildiğini bilir.
11. FAZ 14 ile hedef kaybı sonrası zıt yönde komut vermeyi önleyen `on_target_lost` sıfırlamasının eklendiğini, ego modelinin geri Euler ile eşitlendiğini (`tau = 0.0300 s`), lead tavanının 0.40 s yapıldığını ve tilt adımı limitinin 0.75 derece olarak tüm hatlarda eşitlendiğini bilir.
12. **P vs RL Dürüst Karşılaştırması ve Determinizm Doğrulaması:** Gymnasium ortamındaki determinizm kaçağı (`global np.random` -> `self.np_random`) düzeltildikten sonra:
    - *Tarihsel `FCSManager` 50-tohum karşılaştırması (v2.1):* P Kontrolcü Medyan Hata `56.79 px`, RMS `80.80 px`, Kilit `%47.67`; eski PPO v2.1 Medyan Hata `45.71 px`, RMS `69.28 px`, Kilit `%71.23`.
    - *Güncel `450k cand1_t0_seed42` `TurretEnv v3` 50-tohum değerlendirmesi (`turret_fcs/rl/model_metrics.json`, Tohumlar 100-149):* Medyan piksel hatası `7.32 px` (`IQR = 31.90 px`), genel kilit oranı `%62.47`, ortalama flip `%1.85`, basamak yanıtı kilidi `%100.0` ve basamak aşımı `0.06 deg` (Webots 9-senaryoda `-65.210`, ortalama kilit `%81.7`, `P0` flip `%0.00`).
    - **Hız Gözlemi (Velocity Observation) Notu:** Eski 11-D modellerde `obs[4:6]` (Kalman hız kestirimi) kapalı çevrim osilasyonunu önlemek için sıfır besleniyordu; güncel 15-D Simetrik PPO (`rl_v2-1_policy.npz`) mimarisinde hız girişi gözlem uzayında yer almaz (`obs[4]` normalize mesafedir, `obs[5:13]` 4 adımlı eylem geçmişi ve `obs[13:15]` dişli yönüdür). Politika hata türevi ve Smith Predictor eylem geçmişi ile osilasyonsuz çalışır.
13. **v4.0 Kapsamlı Şeytanın Avukatı (Adversarial) Denetim Düzeltmeleri:**
    - **P + VFF Geri Besleme Ayrıştırması & RL Simetri Projeksiyonu:** `PController.record_applied(..., vff_pan, vff_tilt)` VFF katkısını ayırarak `in_flight_damping` kör noktasını ve rampa gecikmesini kaldırdı; `VelocityFeedforward` tilt eksenine `max_tilt_speed_deg_s = 18.0 deg/s` tavanı eklendi. `RLController` içinde yeniden eğitim gerektirmeden 4-kadran Klein simetrisi (`Z_2 x Z_2`) ve `TurretEnv` uyumlu ZOH `gear_dir` hizalaması sağlandı.
    - **Basket & Dart 3B CAD v10 + İkinci Derece Rüzgar ILC:** `compute_basket_3d_geometry` ve `compute_dart_3d_geometry` hem gerçek yöneticilerde hem Webots'ta tek kaynak yapıldı; `solve_basket_baseline` ekstrem yükselme `x_rim is None` ikili arama hatası düzeltildi; `DartBallistics` doğrusal yan rüzgar modeli karesel RK4 sürükleme modeline ve 2-taraf monotonic ILC tersine geçirildi; her iki görevde `lidar_valid` atış kapısı zorunlu kılındı.
    - **STM32 Donanım Güvenliği & Repo Hijyeni:** `fcs_comm.c` içinde E-STOP mandalının `FIRING->TRACKING` geçişinde ezilmesi önlendi; `stm32f4xx_it.c` ve `flywheel_solenoid.c` için `TIM_BDTR_OSSR`/`TIM_BDTR_OSSI` donanım kesimi eklendi; `b1_has_edge` tick-0 hatası ve `NVIC_PRIORITYGROUP_4` tutarlılığı sağlandı. Stale `p_webots_optuna_dob*` dosyaları silindi, analiz/MATLAB/doküman/SVG çıktıları v4.0 SSOT ile eşitlendi.

---

## Release ve Repo Standartları (YTÜ Repo Serisi)

- **Sürüm Formatı:** Tüm projelerde sürüm numarası 2 haneli `X.Y` olarak tutulur (etiket: `vX.Y`); 3 haneli `X.Y.Z` kullanılmaz.
- **Git Etiket ve Release Commit Kuralı:**
  - Etiketler daima annotated olarak oluşturulur: `git tag -a vX.Y -m "Release vX.Y: ..."`.
  - Release commit mesajı standardı: `chore(release): bump vX.Y and sync release metadata`.
- **Eşzamanlı Güncellenecek Dosyalar:** Her sürümde `pyproject.toml` (`version = "X.Y"`), paket `__version__` alanları (`turret_fcs/__init__.py`, `turret_basket/__init__.py`, `turret_dart/__init__.py`), `CITATION.cff` (`version: X.Y` ve `date-released`), `CHANGELOG.md` (`## [X.Y] - YYYY-MM-DD`) ve `README.md` release rozeti (`Pre-release` için turuncu `#f59e0b`, `Production` için yeşil) birlikte senkronize edilir.
- **Ortak Grafik, Diyagram ve Yardımcı Yerleşimi:**
  - Çekirdek ortam çözümleyici (`webots_env.py`) birincil çekirdek paket içinde (`turret_fcs/webots_env.py`), dokümantasyon haritası ise `docs/README.md` içinde tutulur.
  - Test yardımcıları kuralı: Pytest fixture'lar için `conftest.py`, açıkça import edilen yardımcılar için `_helpers.py` kullanılır.
  - Python 300 DPI tez stili: `analysis/thesis_style.py`
  - İngilizce SVG mimari/akış diyagram üreteci: `analysis/generate_diagrams.py`
  - MATLAB R2025b ortak grafik yardımcıları (`analysis/turret_fcs/system/matlab/`): `apply_thesis_theme.m`, `create_thesis_figure.m`, `save_thesis_figure.m` ve toplu yürütücü `run_all_matlab_analysis.m`.

---

## FAZ 22: 100x2x320k PPO + 450k Final Elemesi ve 60*d / 30*d Webots Optuna Güncellemesi

- **PPO Eğitim & Webots Elemesi (`cand1_t0_seed42_policy.npz`) ve Çapraz Platform Altyapı:**
  - [run_zero_wrapper_overnight.py](file:///c:/YTU/turret-multimission/analysis/turret_fcs/controllers/rl/run_zero_wrapper_overnight.py) ile yürütülen `100` temiz deneme x `2` seed x `320.000` adım (yalnızca Seed 1 `320k` bitiminde `MedianPruner`, `44` tam / `56` budandı) sonunda gece boyu tarama taban adayı `#0` (`cost = 1075.07`) liderliğini korudu (Not: `turret_fcs/rl/best_params.json`, `train_rl.py` tarafından okunan `3.3-static-corner` `Trial #14` / `180k` hiperparametre tohumunu ayrı tutar).
  - İlk 5 farklı aday (`#0, #32, #53, #60, #40`) x `3` seed x `450.000` adım (`15` final model) eğitilip Webots 9-senaryo + `P0` elemesinde **`cand1_t0_seed42`** (`-65.210`, `mean_rms=2.00 deg`, `mean_lock=%81.7`, `mean_flip=%1.93`, `p0_flip=%0.00`) mevcut üretim politikasını (`-50.068`, `mean_lock=%76.7`, `mean_flip=%3.68`) açık ara geçti ve [rl_v2-1_policy.npz](file:///c:/YTU/turret-multimission/turret_fcs/rl/models/rl_v2-1_policy.npz) olarak üretime alındı.
  - Çapraz platform kurulum için [setup_env.sh](file:///c:/YTU/turret-multimission/setup_env.sh) ve [webots_env.py](file:///c:/YTU/turret-multimission/turret_fcs/webots_env.py) eklendi; `test_portability.py` ile `148` testlik doğrulama paketi sağlandı.
- **RL `deadband_only` Modu & `#129` Wrapper Geri Dönüş Arşivi:**
  - 3 katmanlı Webots ablation testinde yeni `450k` politika **sıfır wrapper (`pure_ppo`)** ile `-65.374` (`lock=%83.2`, `p0_flip=%0.00`), yalnızca servo ölü bölgesi açık (`deadband_only`) ile `-64.724` (`lock=%83.0`, `flip=%2.33`, `p0_flip=%0.00`) aldı. Bu nedenle FCS RL tarafında `taper_pan_deg = 0.0`, `taper_tilt_deg = 0.0`, `in_flight_damping = 0.0`, `reversal_damping = 1.0` ile **saf PPO + deadband_only** düzenine geçildi (ince servo ölü bölgesi `0.3160 / 0.2716 deg` donanım koruması olarak tutuldu).
  - İleride tam wrapper'a dönülmek istenirse, yeni `450k` PPO üzerinde `180` denemelik Webots Optuna ([p_webots_optuna_rl_results.json](file:///c:/YTU/turret-multimission/analysis/turret_fcs/controllers/p/p_webots_optuna_rl_results.json)) **`Trial #129`** (`cost = -67.531`, `mean_rms=1.996 deg`, `mean_lock=%82.22`, `mean_flip=%1.74`) parametreleri arşivde saklıdır: `rl_deadband_pan_deg = 0.2550`, `rl_deadband_tilt_deg = 0.2679`, `taper_pan_deg = 0.2116`, `taper_tilt_deg = 0.2509`, `reversal_damping = 0.9798`, `rl_in_flight_damping = 0.1229`.
- **Kalman, VFF ve Birleşik Statik Takipçiler (Basket & Dart):**
  - **`fcs_kalman` (`150` deneme, `Trial #143`):** `7.858 -> 4.241`; `r_var = 5.1912`, `sigma_a = 596.41`, `velocity_deadband_low/high = 37.06 / 55.52 px/s`, `ego_tau_s = 0.0693 s` (`P0` statik hız sızıntısı `0.068 -> 0.000 deg/s`, işaret hatası `%0.57 -> %0.41`).
  - **`fcs_vff` (`120` deneme, `Trial #12`):** `-69.777 -> -70.940`; `vff_gain = 0.8099`, `vff_deadband_low/high = 0.5427 / 3.4620 deg/s`, `max_vff_speed_deg_s = 22.5600` (statik sızıntısı sıfır olan yeni Kalman ile eşleştirildi).
  - **Üç Görevde Tek Politika + Ortak Statik Maliyet SSOT ([static_tracker_scoring.py](file:///c:/YTU/turret-multimission/analysis/static_tracker_scoring.py)):**
    - Yeni `450k` `cand1_t0_seed42` ağırlığı (`SHA256 = A3F60415...`) üç görevin tamamına ([rl_v2-1_policy.npz](file:///c:/YTU/turret-multimission/turret_fcs/rl/models/rl_v2-1_policy.npz), [cup_tracker_policy.npz](file:///c:/YTU/turret-multimission/turret_basket/rl/models/cup_tracker_policy.npz), [dart_tracker_policy.npz](file:///c:/YTU/turret-multimission/turret_dart/rl/models/dart_tracker_policy.npz)) bayt-bayt eşitlendi.
    - `basket_cup` ve `dart_tracker` için 8D arama uzayı ([optuna_registry.py](file:///c:/YTU/turret-multimission/analysis/optuna_registry.py)), Aşama-1/Aşama-2 `RLTracker` çağrıları (`3.5 s` senaryo, son `1.0 s` kuyruk, son kilitsiz kare tabanlı gerçek `settling_time` ve `cmd_jerk` pürüzsüzlük cezası) tek doğruluk kaynağına indirildi.
    - **`basket_cup` (`480` Pre / `240` Webots, `Trial #4`):** `4.8099 -> 1.1499`; `avg_rms = 0.0515 deg`, `avg_over = 0.0037 deg`, `avg_settling = 1.509 s`, `avg_lock = %100.0`, `avg_flip = %0.00`, `avg_jerk = 0.0371` ([cup_tracker_params.json](file:///c:/YTU/turret-multimission/turret_basket/rl/models/cup_tracker_params.json): `deadband = 0.095 / 0.090`, `taper = 1.35 / 0.60`, `in_flight = 1.08`, `reversal = 0.4499`, `accel = 196.88 / 121.88`).
    - **`dart_tracker` (`480` Pre / `240` Webots, `Trial #208`):** `8.7549 -> 1.1337`; `avg_rms = 0.0562 deg`, `avg_over = 0.0000 deg` (6/6 mesafede sıfır aşım), `avg_settling = 1.440 s`, `avg_lock = %100.0`, `avg_flip = %0.00`, `avg_jerk = 0.0206` ([dart_tracker_params.json](file:///c:/YTU/turret-multimission/turret_dart/rl/models/dart_tracker_params.json): `deadband = 0.0466 / 0.0591`, `taper = 3.4889 / 2.7988`, `in_flight = 1.3740`, `reversal = 0.5571`, `accel = 163.18 / 81.45`).
- **Bilerek Korunanlar (Prod Değiştirilmedi):**
  - **`fcs_p`:** `240` denemede `Trial #145` (`kp_pan = 0.3185`, `kp_tilt = 0.2249`, `in_flight_damping = 0.8551`) Webots maliyetini `-35.853 -> -41.695`'e çekse de, MATLAB R2025b gürbüz kararlılık analizinde 27-köşeli belirsizlik tamponu `robstab mu = 1.186 -> 1.004` (%0.4 sınırına) ve Z-düzlemi `Ms = 1.844 -> 1.983` seviyesine gerilediği için sim-to-real güvenlik marjı adına mevcut prod `P` (`0.2792 / 0.1707`) korundu.

---

## FAZ 23: Tam Saf-RL Çoklu Görev Mimarisi, 27-D Bağımsız Ateşleme Politikası ve v5.0 Sürümü

- **Sıfır Sarmalayıcılı (0-Wrapper) 21-D Equivariant FiLM CAPSPPO Üç Görevde Aktif:**
  - **FCS (`r6_t039_s561` -> [fcs_tracker_policy.npz](file:///c:/YTU/turret-multimission/turret_core/models/fcs_tracker_policy.npz)):** `30-D` asimetrik privileged critic ile eğitilen `21-D` tek geçişli Equivariant FiLM aktör (`96-96`), tüm dış sarmalayıcılar (`deadband/taper/damping`) kapatılarak Webots 10-senaryo benchmarkında `-73.6826` maliyet, `2.0703 derece` ortalama RMS, `%81.13` kilit ve `%0.00` statik `P0` yön değişimi sağladı ([model_metrics.json](file:///c:/YTU/turret-multimission/turret_fcs/rl/model_metrics.json)).
  - **Basket & Dart Görev Özgü Takipçiler:** [cup_tracker_policy.npz](file:///c:/YTU/turret-multimission/turret_basket/rl/models/cup_tracker_policy.npz) (kupa ağzı merkezleme), [dart_tracker_policy.npz](file:///c:/YTU/turret-multimission/turret_dart/rl/models/dart_tracker_policy.npz) (statik dart tahtası) ve ~0.16 s görsel hareket histerezisiyle otomatik devreye giren [dart_rotating_tracker_policy.npz](file:///c:/YTU/turret-multimission/turret_dart/rl/models/dart_rotating_tracker_policy.npz) sıfır sarmalayıcılı `21-D` FiLM PPO olarak ayrıştırıldı.
- **Çalışma Zamanında Sıfır RK4 / Sıfır Analitik ILC — Saf RL Balistik Motorları:**
  - [turret_basket/rl_ballistics.py](file:///c:/YTU/turret-multimission/turret_basket/rl_ballistics.py) (`cup_ballistic_policy.npz`, `2-128-128-2` Direct PPO) ve [turret_dart/rl_ballistics.py](file:///c:/YTU/turret-multimission/turret_dart/rl_ballistics.py) (`dart_ballistic_policy.npz`, `8-128-128-3` Direct PPO) çalışma zamanında hiçbir RK4 yörünge integrasyonu veya analitik ILC formülü çalıştırmaz; yalnızca önceki atışın FFT darbe hatasını (`dx_m`, `dz_m`) ve son eylemi alarak süper-elevasyon, volan hızı ve pan trimi üretir (NaN/sonlu-değer koruma testleriyle doğrulanmıştır).
- **27-D Sıfır-Oracle Bağımsız Ateşleme Politikası ([rl_fire.py](file:///c:/YTU/turret-multimission/turret_dart/rl_fire.py) -> [dart_fire_policy.npz](file:///c:/YTU/turret-multimission/turret_dart/rl/models/dart_fire_policy.npz)):**
  - Eski `21-D` tracker içine gömülü `Fire Head` kaldırıldı. Yerine yalnızca çalışma zamanında gerçekten ölçülebilen sinyallerden oluşan (`21-D` takipçi gözlemi + açısal hız büyüklüğü, radyal konum/hata ve kestirilen atış belirsizliği = `27-D`) Klein-4 simetri değişmez `27-96-96-2` `StandaloneFirePolicy` (`thr = 0.45`) geliştirildi.
  - Canlı Webots R2025a 17-senaryolu A/B testinde ([fire_policy_webots_comparison.json](file:///c:/YTU/turret-multimission/analysis/turret_dart/fire_policy_webots_comparison.json)): eski gömülü `Fire Head` (`A1/A2`) genel isabet `%41.2` iken, yeni `27-D` bağımsız politika (`B`) toplam isabeti **`%88.2`** seviyesine (kesinlik `%93.8`, statik bullseye `%100.0`, statik T20 `%100.0`, dönen dilim `%60.0` isabet / `%75.0` kesinlik) çıkardı.
  - Çalışma zamanı kodlarından, `StaticRLTrackerBase`'den ve `.npz` tracker dosyalarından eski `has_fire_head` / `fire_w1..b3` kalıntıları ile eski deneysel `rl_v3_*` artıkları tamamen temizlendi.
- **Ortak Otomatik Ön-Konumlandırmalı Angajman FSM ([turret_core/engagement.py](file:///c:/YTU/turret-multimission/turret_core/engagement.py)) & Doğrulama:**
  - `BallisticEngagementFSM` (`PRE_AIM -> READY -> ARMED -> FIRING -> RECOVER`) `PRE_AIM`, `READY` ve `RECOVER` aşamalarında volanları kesinlikle kapalı (`STATE_TRACKING`) tutar; operatör `[Y]`/`[F]` yetkisiyle `ARMED` (`STATE_LOCKED`) aşamasına geçer.
  - Tüm SVG diyagramları [generate_diagrams.py](file:///c:/YTU/turret-multimission/analysis/generate_diagrams.py) ile `v5.0` saf-RL mimarisine göre yeniden üretildi, CI test güvenlikleri eklendi ve tüm `165` test + `ruff check` hatasız geçirildi.
