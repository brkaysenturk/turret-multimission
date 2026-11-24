# STM32F401RE Gömülü Donanım ve Firmware Kılavuzu

Bu doküman; Turret FCS projesinin gömülü denetleyici katmanı olan **STM32F401RE Nucleo-64** kartının firmware mimarisini, STM32CubeIDE kurulumunu, derleme adımlarını, doğrulanmış donanımsal pin bağlantılarını ve çok katmanlı güvenlik sistemini açıklamaktadır.

---

## Donanım Özellikleri

- **Mikrodenetleyici:** STM32F401RET6 (ARM Cortex-M4 @ 84 MHz, FPU destekli)
- **Hafıza:** 512 KB Flash, 96 KB SRAM
- **İletişim:** 2x USART (PC ile 115200 Baud ikili protokol, TF-Luna LiDAR ile 115200 Baud UART)
- **Zamanlayıcılar (Timers):** 50 Hz Servo PWM (TIM3_CH1, TIM3_CH2)
- **Hata Güvenliği:** Donanımsal Bağımsız Bekçi Köpeği (IWDG - 800 ms) ve Kademeli PC İletişim Bekçisi (300 ms fırlatıcı E-stop + 2000 ms servo merkezleme)

---

## Pin Bağlantı Tablosu (Pinout)

| Fonksiyon | STM32 Pini | Donanım Modülü | Açıklama |
| :--- | :--- | :--- | :--- |
| **Pan Servo Sinyali** | `PB4` (TIM3_CH1) | MG996R | 50 Hz PWM, 0.57 - 2.47 ms darbe aralığı, 15.0° - 165.0° (±75° hareket alanı) |
| **Tilt Servo Sinyali** | `PB5` (TIM3_CH2) | MG996R | 50 Hz PWM, 0.57 - 2.47 ms darbe aralığı, 65.0° - 135.0° (-25°/+45° ortak donanım sınırı) |
| **Volan Sürücü (TB6612FNG)** | `PA9` (TIM1_CH2), `PB0` / `PA8` | TB6612FNG + Çift FF-180 | 20 kHz PWM hız kontrolü (`speed_pwm` 0..255) ve yön/fren kontrolü (LOCKED/FIRING durumunda aktif) |
| **Solenoid Tetikleme** | `PB1` (GPIO Output) | JF-0530B İtici | Optokuplör yalıtımlı solenoid darbe çıkışı (yazılımsal 80 ms itme + 150 ms geri çekilme) |
| **TF-Luna LiDAR RX** | `PA10` (USART1_RX) | Benewake TF-Luna | 100 Hz ToF mesafe telemetrisi alımı (115200 Baud UART) |
| **PC İletişim TX** | `PA2` (USART2_TX) | ST-Link VCP | PC'ye 10-baytlık durum ve LiDAR telemetrisi iletimi (`0x55` header) |
| **PC İletişim RX** | `PA3` (USART2_RX) | ST-Link VCP | PC'den 8-baytlık ikili komut paketi alımı (`0xAA` header + Pan + Tilt + Speed + State + CS) |
| **Kullanıcı Butonu (B1)** | `PC13` (GPIO Input) | Mavi Buton (B1) | Mandallı yazılım E-stop: ilk basışta volan/solenoid kesilir ve servolar merkeze iner; ikinci basışta mandal çözülür. Dahili pull-up + 250 ms debounce |
| **Durum LED'i (LD2)** | `PA5` (GPIO Output) | Yeşil LED (LD2) | Sistem hazır / ana döngü aktivite göstergesi |

---

## STM32CubeIDE ile Derleme ve Yükleme

1. **Projeyi İçe Aktarma (Import):**
   - STM32CubeIDE'yi açın: `File -> Import... -> General -> Existing Projects into Workspace`.
   - `Root Directory` olarak kök dizindeki birleşik `stm32/` klasörünü seçin ve `Finish` butonuna tıklayın.

2. **CubeMX Yapılandırması (.ioc):**
   - `turret_multimission.ioc` dosyası mikrodenetleyicinin saat frekansını (84 MHz PLL), zamanlayıcıları ve UART çevre birimlerini barındırır.
   - Değişiklik yapıldığında `Device Configuration Tool -> Code Generation` ile C kodları yeniden üretilebilir.

3. **Derleme (Build):**
   - `Project -> Build Project` (veya `Ctrl+B`) ile veya `venv\Scripts\python.exe stm32\build_firmware.py` betiğiyle tek birleşik `stm32/turret_multimission.bin` / `.hex` çıktısını üretin.
   - Tüm 3 görev (`turret_fcs`, `turret_basket`, `turret_dart`) aynı tek firmware'i paylaşır; yeniden flaşlama gerekmez. Devriye mikro-interpolasyonu yalnızca `PROTO_FLAG_SMOOTH` (`0x10`) biti set edildiğinde çalışır.

4. **Karta Yükleme (Flash):**
   - STM32 Nucleo kartını USB kablosuyla bilgisayara bağlayın.
   - `Run -> Run As -> STM32 Cortex-M C/C++ Application` seçin.
   - Dahili ST-Link programlayıcı kodu mikrodenetleyiciye flaşlayacak ve sistemi başlatacaktır.

### Debug ve Release Ne Demek?

- **Debug:** Kod `-O0` ile (optimizasyon kapalı) derlenir, `DEBUG` makrosu tanımlıdır. Değişkenleri ve adımları izlemek kolaydır; kesme noktasında beklerken IWDG dondurulur. Kod daha büyük ve yavaştır; geliştirme ve hata ayıklama içindir.
- **Release:** Kod `-Os` (boyut optimizasyonu) ve `-g0` ile derlenir, `DEBUG` tanımlı değildir. Daha küçük ve hızlıdır; sahada kullanılacak sürümdür. Optimizasyon zamanlamayı hafifçe değiştirebileceği için Release derlemesi de test edilmelidir.
- Bu projede iki yapılandırma da hazırdır: `Debug` (text 18048 B, data 20 B, bss 1948 B) ve `Release` (text 9960 B, data 20 B, bss 1948 B). STM32CubeIDE'de `Project -> Build Configurations -> Set Active -> Release` ile Release seçilebilir.

---

## 🛡️ Gömülü Güvenlik Katmanları (Fail-Safe Protections)

1. **Kademeli PC Heartbeat Watchdog (`main.c`):**
   - **300 ms Aşımı (`FCS_CMD_TIMEOUT_MS`):** PC komut akışı kesilirse `Launcher_EmergencyStop()` derhal çağrılır; volan motorları enerjisiz bırakılır ve solenoid bırakılır.
   - **2000 ms Aşımı (`SERVO_PARK_TIMEOUT_MS`):** PC kalıcı olarak kaybolursa servoların son konumda sürekli stall akımı çekip aşırı ısınmasını önlemek için taret `Servo_HomeStep()` fonksiyonu ile yumuşak adımlarla güvenli mekanik merkezine (90.0°, 90.0°) çekilir.

2. **800 ms Donanımsal Bağımsız Bekçi Köpeği (IWDG):**
   - STM32 dahili 32 kHz LSI osilatörü ve `/64` bölücüsü ile çalışan bağımsız IWDG bekçi köpeği aktiftir.
   - Firmware kilitlenirse veya ana döngü 800 ms aşarsa kart donanımsal reset atarak sistemi güvenli duruma döndürür.

3. **80 ms Yazılımsal Solenoid Durum Makinesi (`flywheel_solenoid.c`):**
   - Solenoid bobininin aşırı ısınıp yanmasını ve çift dart atılmasını önlemek için tetikleme `HAL_GetTick()` tabanlı durum makinesiyle (`PUSHING` 80 ms, `RELOADING` 150 ms) sınırlandırılmıştır.

4. **B1 Mavi Buton ile Mandallı E-stop (`main.c` / `stm32f4xx_it.c`):**
   - PC13/EXTI13, dahili pull-up ve 250 ms yazılımsal debounce ile okunur.
   - İlk basış: `Launcher_EmergencyStop()` çağrılır, `servos_park` açılır; mandal aktifken PC komutları yok sayılır ve taret `Servo_HomeStep()` ile merkeze iner.
   - İkinci basış: mandal çözülür, PC kontrolü yeniden devreye girer.
   - NVIC etkinleştirmesi ve `EXTI15_10_IRQHandler` USER CODE bloklarında tutulur; CubeMX yeniden üretiminde silinmez.

5. **Fiziksel Ateşleme Yetkilendirme Makrosu (`ENABLE_PHYSICAL_FIRE`):**
   - Üretim ve saha atışları için `stm32/Core/Src/main.c` içinde `#define ENABLE_PHYSICAL_FIRE 1` olarak tanımlıdır:

     ```c
     #ifndef ENABLE_PHYSICAL_FIRE
     #define ENABLE_PHYSICAL_FIRE 1
     #endif
     ```

   - Masaüstü kuru testlerde (dry-run) solenoidin fiziksel olarak enerjilenmesini yazılımsal olarak izole etmek için bu makro `0` yapılarak derlenebilir.
