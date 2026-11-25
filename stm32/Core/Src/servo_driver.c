/*
 * ==============================================================================
 * MODUL: PAN/TILT SERVO SURUCUSU (MG996R, TIM3)
 * ==============================================================================
 * PB4/PB5 (TIM3_CH1/CH2) uzerinden 50 Hz PWM uretir.
 * TIM1 yalnizca flywheel_solenoid.c tarafindan 20 kHz volan PWM'i icin kullanilir.
 * 0..180 derece, 570..2470 us darbe araligina eslenir.
 *
 * GUVENLIK:
 * - Pan 15..165 derece, tilt 65..135 derece araligina kilitlidir.
 * - Her pakette adim siniri (MAX_STEP_DEG) ve zaman tabanli 60 derece/s
 *   hiz siniri birlikte uygulanir; PC FPS'i artarsa taret hizlanmaz.
 * - E-stop ve link kaybinda Servo_HomeStep() ile basamaksiz merkeze donulur.
 * ==============================================================================
 */
#include "servo_driver.h"

static TIM_HandleTypeDef htim3;

static float current_pan = 90.0f;
static float current_tilt = 90.0f;

// Devriye modu 100 Hz (10 ms) mikro-interpolator durumu (sadece devriyede aktif)
static float smooth_target_pan = 90.0f;
static float smooth_target_tilt = 90.0f;
static float smooth_step_pan = 0.0f;
static float smooth_step_tilt = 0.0f;
static bool smooth_active = false;
static uint32_t last_smooth_ms = 0;

// Zaman tabanli hiz siniri icin son komut ani
static uint32_t last_cmd_ms = 0;
static bool have_last_cmd = false;

static float ClampFloat(float v, float lo, float hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static uint32_t AngleToPulse(float angle)
{
    if (angle < 0.0f) angle = 0.0f;
    if (angle > 180.0f) angle = 180.0f;
    return (uint32_t)(SERVO_MIN_PULSE + (angle * (SERVO_MAX_PULSE - SERVO_MIN_PULSE) / 180.0f) + 0.5f);
}

static void WritePanHardware(float angle_deg)
{
    current_pan = ClampFloat(angle_deg, PAN_MIN_DEG, PAN_MAX_DEG);
    uint32_t pulse = AngleToPulse(current_pan);
    __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_1, (uint16_t)pulse); // D5
}

static void WriteTiltHardware(float angle_deg)
{
    current_tilt = ClampFloat(angle_deg, TILT_MIN_DEG, TILT_MAX_DEG);
    uint32_t pulse = AngleToPulse(current_tilt);
    __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_2, (uint16_t)pulse); // D4
}

void Servo_Init(void)
{
    // 1. TIM3: PB4 (D5) - PAN, PB5 (D4) - TILT
    __HAL_RCC_TIM3_CLK_ENABLE();
    __HAL_RCC_GPIOB_CLK_ENABLE();

    GPIO_InitTypeDef gpio = {0};
    gpio.Pin = GPIO_PIN_4 | GPIO_PIN_5;
    gpio.Mode = GPIO_MODE_AF_PP;
    gpio.Pull = GPIO_NOPULL;
    gpio.Speed = GPIO_SPEED_FREQ_LOW;
    gpio.Alternate = GPIO_AF2_TIM3;
    HAL_GPIO_Init(GPIOB, &gpio);

    htim3.Instance = TIM3;
    htim3.Init.Prescaler = 83; // 84 MHz / (83 + 1) = 1 MHz (1 us tick)
    htim3.Init.CounterMode = TIM_COUNTERMODE_UP;
    htim3.Init.Period = 19999; // 20 ms -> 50 Hz PWM
    htim3.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
    HAL_TIM_PWM_Init(&htim3);

    TIM_OC_InitTypeDef oc = {0};
    oc.OCMode = TIM_OCMODE_PWM1;
    oc.Pulse = SERVO_MID_PULSE; // 90 derece merkez
    oc.OCPolarity = TIM_OCPOLARITY_HIGH;
    oc.OCFastMode = TIM_OCFAST_DISABLE;
    HAL_TIM_PWM_ConfigChannel(&htim3, &oc, TIM_CHANNEL_1); // D5
    HAL_TIM_PWM_ConfigChannel(&htim3, &oc, TIM_CHANNEL_2); // D4

    HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_1);
    HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_2);


    Servo_SetPan(90.0f);
    Servo_SetTilt(90.0f);
}

void Servo_SetPan(float angle_deg)
{
    WritePanHardware(angle_deg);
    smooth_target_pan = current_pan;
    smooth_step_pan = 0.0f;
    smooth_active = false;
}

void Servo_SetTilt(float angle_deg)
{
    WriteTiltHardware(angle_deg);
    smooth_target_tilt = current_tilt;
    smooth_step_tilt = 0.0f;
    smooth_active = false;
}

void Servo_QueueSmoothCorrection(float d_pan, float d_tilt)
{
    // Devriye modunda 30 Hz PC paketini 3 x 10 ms alt-adima bol (0.1 deg adimlarda sifir vuruntu)
    d_pan = ClampFloat(d_pan, -MAX_STEP_PAN_DEG, MAX_STEP_PAN_DEG);
    d_tilt = ClampFloat(d_tilt, -MAX_STEP_TILT_DEG, MAX_STEP_TILT_DEG);

    if (!smooth_active)
    {
        smooth_target_pan = current_pan;
        smooth_target_tilt = current_tilt;
        last_smooth_ms = HAL_GetTick();
    }

    smooth_target_pan = ClampFloat(smooth_target_pan + d_pan, PAN_MIN_DEG, PAN_MAX_DEG);
    smooth_target_tilt = ClampFloat(smooth_target_tilt + d_tilt, TILT_MIN_DEG, TILT_MAX_DEG);

    // Anti-windup: hedef mevcut acinin en fazla 3.0 deg onunde olabilir
    smooth_target_pan = ClampFloat(smooth_target_pan, current_pan - 3.0f, current_pan + 3.0f);
    smooth_target_tilt = ClampFloat(smooth_target_tilt, current_tilt - 3.0f, current_tilt + 3.0f);

    // 30 ms (3 x 10 ms tick) icinde hedefe esit adimlarla ulas
    smooth_step_pan = (smooth_target_pan - current_pan) / 3.0f;
    smooth_step_tilt = (smooth_target_tilt - current_tilt) / 3.0f;
    smooth_active = true;

    // Aktif takibe donuldugunde ilk dt sicramasi olmamasi icin zaman damgasini guncelle
    last_cmd_ms = HAL_GetTick();
    have_last_cmd = true;
}

void Servo_UpdateSmooth(void)
{
    if (!smooth_active)
    {
        return;
    }

    uint32_t now = HAL_GetTick();
    uint32_t dt_ms = now - last_smooth_ms;
    if (dt_ms < 8u)
    {
        return;
    }
    last_smooth_ms = now;
    float dt_s = ClampFloat((float)dt_ms / 1000.0f, 0.008f, 0.040f);
    float max_p = MAX_RATE_PAN_DPS * dt_s;
    float max_t = MAX_RATE_TILT_DPS * dt_s;

    float rem_p = smooth_target_pan - current_pan;
    float rem_t = smooth_target_tilt - current_tilt;

    float step_p = smooth_step_pan * (dt_s / 0.010f);
    if (step_p > 0.0f && step_p > rem_p) step_p = rem_p;
    if (step_p < 0.0f && step_p < rem_p) step_p = rem_p;
    if (rem_p > -0.02f && rem_p < 0.02f) step_p = rem_p;
    step_p = ClampFloat(step_p, -max_p, max_p);

    float step_t = smooth_step_tilt * (dt_s / 0.010f);
    if (step_t > 0.0f && step_t > rem_t) step_t = rem_t;
    if (step_t < 0.0f && step_t < rem_t) step_t = rem_t;
    if (rem_t > -0.02f && rem_t < 0.02f) step_t = rem_t;
    step_t = ClampFloat(step_t, -max_t, max_t);

    WritePanHardware(current_pan + step_p);
    WriteTiltHardware(current_tilt + step_t);

    float left_p = smooth_target_pan - current_pan;
    float left_t = smooth_target_tilt - current_tilt;
    if (left_p > -0.01f && left_p < 0.01f && left_t > -0.01f && left_t < 0.01f)
    {
        smooth_active = false;
    }
}

void Servo_ApplyCorrection(float d_pan, float d_tilt)
{
    // 1. Zaman tabanli hiz siniri: PC kare basina delta gonderir. FPS artarsa
    // ayni delta daha sik gelir; burada gercek dt olculerek hiz sabitlenir.
    uint32_t now = HAL_GetTick();
    float dt_s = 0.033f; // ilk komutta nominal 30 FPS periyodu varsayimi
    if (have_last_cmd)
    {
        uint32_t dt_ms = now - last_cmd_ms;
        dt_s = (float)dt_ms / 1000.0f;
        if (dt_s < 0.005f) dt_s = 0.005f;  // 200 Hz ust sinir
        if (dt_s > 0.100f) dt_s = 0.100f;  // 10 Hz alt sinir
    }
    last_cmd_ms = now;
    have_last_cmd = true;

    // 2. Tek pakette mutlak adim siniri + zaman tabanli hiz siniri (kucuk olani)
    float limit_pan = MAX_RATE_PAN_DPS * dt_s;
    if (limit_pan > MAX_STEP_PAN_DEG) limit_pan = MAX_STEP_PAN_DEG;
    float limit_tilt = MAX_RATE_TILT_DPS * dt_s;
    if (limit_tilt > MAX_STEP_TILT_DEG) limit_tilt = MAX_STEP_TILT_DEG;

    if (d_pan > limit_pan) d_pan = limit_pan;
    if (d_pan < -limit_pan) d_pan = -limit_pan;
    if (d_tilt > limit_tilt) d_tilt = limit_tilt;
    if (d_tilt < -limit_tilt) d_tilt = -limit_tilt;

    // Kamera taretle birlikte dondugunden hata acisini mevcut aciya ekler.
    // Yon tersleme PC katmaninda yapilir; burada tekrar terslenmez.
    Servo_SetPan(current_pan + d_pan);
    Servo_SetTilt(current_tilt + d_tilt);
}

bool Servo_HomeStep(void)
{
    smooth_active = false;
    smooth_step_pan = 0.0f;
    smooth_step_tilt = 0.0f;
    smooth_target_pan = current_pan;
    smooth_target_tilt = current_tilt;

    float d_pan = SERVO_CENTER_DEG - current_pan;
    float d_tilt = SERVO_CENTER_DEG - current_tilt;

    if (d_pan < SERVO_HOME_TOL_DEG && d_pan > -SERVO_HOME_TOL_DEG &&
        d_tilt < SERVO_HOME_TOL_DEG && d_tilt > -SERVO_HOME_TOL_DEG)
    {
        return true;
    }

    // Ayni hiz sinirlayicisindan gecer: E-stop artik servo uzerinde basamak
    // olusturmaz, merkeze ~60 derece/s ile yumusak iner.
    Servo_ApplyCorrection(d_pan, d_tilt);
    return false;
}

float Servo_GetPan(void)
{
    return current_pan;
}

float Servo_GetTilt(void)
{
    return current_tilt;
}
