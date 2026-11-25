/*
 * ==============================================================================
 * MODUL: PAN/TILT SERVO BASLIGI (MG996R)
 * ==============================================================================
 * Darbe genislikleri, guvenli aci sinirlari ve hiz siniri sabitleri buradadir.
 * Bu sabitler mekanik limitlerle birlikte degistirilmelidir; ayrinti:
 * servo_driver.c.
 * ==============================================================================
 */
#ifndef __SERVO_DRIVER_H
#define __SERVO_DRIVER_H

#include "main.h"
#include <stdbool.h>

// MG996R Darbe Genislikleri (Mikrosaniye - us)
#define SERVO_MIN_PULSE   570   // 0 derece
#define SERVO_MID_PULSE   1520  // 90 derece (Merkez)
#define SERVO_MAX_PULSE   2470  // 180 derece

// Guvenli Aci Sinirlari (Pan +-75 deg, Tilt -25/+45 deg super-elevasyon)
#define PAN_MIN_DEG       15.0f   // 90.0 - 75.0 deg
#define PAN_MAX_DEG       165.0f  // 90.0 + 75.0 deg
#define TILT_MIN_DEG      65.0f   // 90.0 - 25.0 deg (Mekanik kasa carpma ve disli siyirma korumasi)
#define TILT_MAX_DEG      135.0f  // 90.0 + 45.0 deg (Basket/Dart super-elevasyon ve FCS atis tavani)

// Donanim Koruma: Tek komutta Maksimum Aci Adimi (Delta Clamping)
// Not: Normal takipte PC (FCS/Basket/Dart) tilt adimini 0.75 deg ile sinirlar;
// atis rampalarinda ve super-elevasyonda 1.50 deg/kare (45 deg/s) serbesttir.
#define MAX_STEP_PAN_DEG  1.5f    // Tek pakette ani tork sokunu engeller
#define MAX_STEP_TILT_DEG 1.5f    // Atis rampasi ve super-elevasyon icin tavan (takip PC'de 0.75 deg)

// Zaman Tabanli Hiz Siniri (derece/saniye).
// PC kare basina delta gonderir; FPS artarsa ayni delta daha sik gelir ve
// efektif hiz artar. Bu sinir sozlesmeyi firmware tarafinda zorunlu kilar.
#define MAX_RATE_PAN_DPS   60.0f   // 1.50 deg/kare @ 30 FPS + 11 ms dongu jitter marji
#define MAX_RATE_TILT_DPS  60.0f   // 1.50 deg/kare @ 30 FPS + 11 ms dongu jitter marji (atis rampasi & super-elevasyon)

// Yumusak merkez (E-stop / PC baglantisi koptugunda)
#define SERVO_CENTER_DEG   90.0f
#define SERVO_HOME_TOL_DEG 0.15f

// Motor donus yonu yalnizca PC katmaninda (CONFIG.mount.pan_invert/tilt_invert) yonetilir.
// Firmware ham deltalari uygular; cift tersleme yapmaz.

void Servo_Init(void);
void Servo_SetPan(float angle_deg);
void Servo_SetTilt(float angle_deg);
void Servo_ApplyCorrection(float d_pan, float d_tilt);

// Devriye modu (TRACKING + speed_pwm=0) icin 100 Hz (10 ms) mikro-interpolator:
// 30 Hz PC adimini 3 esit 10 ms alt-adima bolerek 50 Hz PWM vuruntusunu yok eder.
// Aktif takip (Servo_ApplyCorrection) ise 0 ms gecikmeyle dogrudan uygulanir.
void Servo_QueueSmoothCorrection(float d_pan, float d_tilt);
void Servo_UpdateSmooth(void);

// E-stop ve link kaybi icin: merkeze dogru tek adim atar (hiz sinirli).
// Merkeze ulastiysa true doner.
bool Servo_HomeStep(void);

float Servo_GetPan(void);
float Servo_GetTilt(void);

#endif /* __SERVO_DRIVER_H */
