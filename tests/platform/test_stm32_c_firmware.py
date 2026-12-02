"""STM32F401RE C firmware modulleri (fcs_comm, flywheel_solenoid, servo_driver, luna_read) host gcc davranis testleri."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


_HAL_STUB_H = r"""
#ifndef __STM32F4xx_HAL_H
#define __STM32F4xx_HAL_H

#include <stdint.h>
#include <stdbool.h>

typedef enum {
    HAL_OK = 0x00U,
    HAL_ERROR = 0x01U,
} HAL_StatusTypeDef;

typedef enum {
    GPIO_PIN_RESET = 0U,
    GPIO_PIN_SET = 1U,
} GPIO_PinState;

typedef struct {
    volatile uint32_t CCR1;
    volatile uint32_t CCR2;
    volatile uint32_t CCER;
} TIM_TypeDef;

typedef struct {
    uint32_t dummy;
} GPIO_TypeDef;

typedef struct {
    uint32_t Instance;
} UART_HandleTypeDef;

typedef struct {
    uint32_t Prescaler;
    uint32_t CounterMode;
    uint32_t Period;
    uint32_t ClockDivision;
    uint32_t RepetitionCounter;
} TIM_Base_InitTypeDef;

typedef struct {
    TIM_TypeDef *Instance;
    TIM_Base_InitTypeDef Init;
} TIM_HandleTypeDef;

typedef struct {
    uint32_t Pin;
    uint32_t Mode;
    uint32_t Pull;
    uint32_t Speed;
    uint32_t Alternate;
} GPIO_InitTypeDef;

typedef struct {
    uint32_t OCMode;
    uint32_t Pulse;
    uint32_t OCPolarity;
    uint32_t OCNPolarity;
    uint32_t OCFastMode;
    uint32_t OCIdleState;
    uint32_t OCNIdleState;
} TIM_OC_InitTypeDef;

typedef struct {
    uint32_t OffStateRunMode;
    uint32_t OffStateIDLEMode;
    uint32_t AutomaticOutput;
} TIM_BreakDeadTimeConfigTypeDef;

extern TIM_TypeDef stub_tim1;
extern TIM_TypeDef stub_tim3;
extern GPIO_TypeDef stub_gpiob;
#define TIM1 (&stub_tim1)
#define TIM3 (&stub_tim3)
#define GPIOB (&stub_gpiob)
#define GPIOC (&stub_gpiob)
#define GPIOA (&stub_gpiob)

#define GPIO_PIN_0   0x0001u
#define GPIO_PIN_1   0x0002u
#define GPIO_PIN_2   0x0004u
#define GPIO_PIN_3   0x0008u
#define GPIO_PIN_4   0x0010u
#define GPIO_PIN_5   0x0020u
#define GPIO_PIN_13  0x2000u
#define GPIO_PIN_14  0x4000u
#define EXTI15_10_IRQn 40

#define GPIO_MODE_OUTPUT_PP 0u
#define GPIO_MODE_AF_PP     1u
#define GPIO_PULLDOWN       0u
#define GPIO_NOPULL         0u
#define GPIO_SPEED_FREQ_LOW 0u
#define GPIO_SPEED_FREQ_HIGH 1u
#define GPIO_AF1_TIM1       1u
#define GPIO_AF2_TIM3       2u

#define TIM_COUNTERMODE_UP        0u
#define TIM_CLOCKDIVISION_DIV1    0u
#define TIM_OCMODE_PWM1           0u
#define TIM_OCPOLARITY_HIGH       0u
#define TIM_OCNPOLARITY_HIGH      0u
#define TIM_OCFAST_DISABLE        0u
#define TIM_OCIDLESTATE_RESET     0u
#define TIM_OCNIDLESTATE_RESET    0u
#define TIM_OSSR_ENABLE           0u
#define TIM_OSSI_ENABLE           0u
#define TIM_AUTOMATICOUTPUT_DISABLE 0u
#define TIM_CCER_CC2E             0x0010u
#define TIM_CHANNEL_1             1u
#define TIM_CHANNEL_2             2u

#define __HAL_RCC_GPIOB_CLK_ENABLE() ((void)0)
#define __HAL_RCC_TIM1_CLK_ENABLE()  ((void)0)
#define __HAL_RCC_TIM3_CLK_ENABLE()  ((void)0)
#define __HAL_UART_CLEAR_OREFLAG(h)  ((void)(h))
#define __HAL_UART_CLEAR_NEFLAG(h)   ((void)(h))
#define __HAL_UART_CLEAR_FEFLAG(h)   ((void)(h))
#define __HAL_UART_CLEAR_PEFLAG(h)   ((void)(h))
#define __disable_irq()              ((void)0)
#define __enable_irq()               ((void)0)

uint32_t HAL_GetTick(void);
void HAL_GPIO_Init(GPIO_TypeDef *GPIOx, GPIO_InitTypeDef *GPIO_Init);
void HAL_GPIO_WritePin(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin, GPIO_PinState PinState);
HAL_StatusTypeDef HAL_TIM_PWM_Init(TIM_HandleTypeDef *htim);
HAL_StatusTypeDef HAL_TIM_PWM_ConfigChannel(TIM_HandleTypeDef *htim, TIM_OC_InitTypeDef *sConfig, uint32_t Channel);
HAL_StatusTypeDef HAL_TIMEx_ConfigBreakDeadTime(TIM_HandleTypeDef *htim, TIM_BreakDeadTimeConfigTypeDef *sBreakDeadTimeConfig);
HAL_StatusTypeDef HAL_TIMEx_PWMN_Start(TIM_HandleTypeDef *htim, uint32_t Channel);
HAL_StatusTypeDef HAL_TIM_PWM_Start(TIM_HandleTypeDef *htim, uint32_t Channel);
HAL_StatusTypeDef HAL_UART_Receive_IT(UART_HandleTypeDef *huart, uint8_t *pData, uint16_t Size);
HAL_StatusTypeDef HAL_UART_Transmit(UART_HandleTypeDef *huart, const uint8_t *pData, uint16_t Size, uint32_t Timeout);
void Stub_SetCompare(TIM_HandleTypeDef *htim, uint32_t channel, uint16_t val);
#define __HAL_TIM_SET_COMPARE(htim, ch, val) Stub_SetCompare((htim), (ch), (uint16_t)(val))

#endif
"""


_HARNESS_C = r"""
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "fcs_comm.h"
#include "flywheel_solenoid.h"
#include "luna_read.h"
#include "servo_driver.h"

TIM_TypeDef stub_tim1 = {0};
TIM_TypeDef stub_tim3 = {0};
GPIO_TypeDef stub_gpiob = {0};

static uint32_t stub_tick_ms = 0u;
static uint16_t last_tim1_ccr2 = 0u;
static uint16_t last_tim3_ccr1 = 0u;
static uint16_t last_tim3_ccr2 = 0u;
static GPIO_PinState last_solenoid_pin = GPIO_PIN_RESET;
static uint8_t *uart_rx_ptr = NULL;
static UART_HandleTypeDef *uart_rx_handle = NULL;
static uint8_t last_tx_buf[32];
static uint16_t last_tx_len = 0u;

uint32_t HAL_GetTick(void) { return stub_tick_ms; }
void HAL_GPIO_Init(GPIO_TypeDef *GPIOx, GPIO_InitTypeDef *GPIO_Init) { (void)GPIOx; (void)GPIO_Init; }
void HAL_GPIO_WritePin(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin, GPIO_PinState PinState) {
    (void)GPIOx;
    if (GPIO_Pin == SOLENOID_PIN) {
        last_solenoid_pin = PinState;
    }
}
HAL_StatusTypeDef HAL_TIM_PWM_Init(TIM_HandleTypeDef *htim) { (void)htim; return HAL_OK; }
HAL_StatusTypeDef HAL_TIM_PWM_ConfigChannel(TIM_HandleTypeDef *htim, TIM_OC_InitTypeDef *s, uint32_t ch) { (void)htim; (void)s; (void)ch; return HAL_OK; }
HAL_StatusTypeDef HAL_TIMEx_ConfigBreakDeadTime(TIM_HandleTypeDef *htim, TIM_BreakDeadTimeConfigTypeDef *b) { (void)htim; (void)b; return HAL_OK; }
HAL_StatusTypeDef HAL_TIMEx_PWMN_Start(TIM_HandleTypeDef *htim, uint32_t ch) { (void)htim; (void)ch; return HAL_OK; }
HAL_StatusTypeDef HAL_TIM_PWM_Start(TIM_HandleTypeDef *htim, uint32_t ch) { (void)htim; (void)ch; return HAL_OK; }
HAL_StatusTypeDef HAL_UART_Receive_IT(UART_HandleTypeDef *huart, uint8_t *pData, uint16_t Size) {
    (void)Size;
    uart_rx_handle = huart;
    uart_rx_ptr = pData;
    return HAL_OK;
}
HAL_StatusTypeDef HAL_UART_Transmit(UART_HandleTypeDef *huart, const uint8_t *pData, uint16_t Size, uint32_t Timeout) {
    (void)huart; (void)Timeout;
    last_tx_len = Size;
    memcpy(last_tx_buf, pData, Size < sizeof(last_tx_buf) ? Size : sizeof(last_tx_buf));
    return HAL_OK;
}
void Stub_SetCompare(TIM_HandleTypeDef *htim, uint32_t channel, uint16_t val) {
    if (htim->Instance == TIM1 && channel == TIM_CHANNEL_2) {
        last_tim1_ccr2 = val;
    } else if (htim->Instance == TIM3 && channel == TIM_CHANNEL_1) {
        last_tim3_ccr1 = val;
    } else if (htim->Instance == TIM3 && channel == TIM_CHANNEL_2) {
        last_tim3_ccr2 = val;
    }
}

static void build_fcs_pkt(uint8_t out[8], int16_t p_ticks, int16_t t_ticks, uint8_t spd, uint8_t state) {
    out[0] = PROTO_PC_TO_STM_HEADER;
    out[1] = (uint8_t)(p_ticks & 0xFF);
    out[2] = (uint8_t)((p_ticks >> 8) & 0xFF);
    out[3] = (uint8_t)(t_ticks & 0xFF);
    out[4] = (uint8_t)((t_ticks >> 8) & 0xFF);
    out[5] = spd;
    out[6] = state;
    uint8_t cs = 0;
    for (int i = 0; i < 7; i++) cs += out[i];
    out[7] = cs;
}

static void feed_fcs_bytes(UART_HandleTypeDef *h, const uint8_t *buf, int n) {
    for (int i = 0; i < n; i++) {
        *uart_rx_ptr = buf[i];
        FCS_Comm_RxCallback(h);
    }
}

static void feed_luna_bytes(UART_HandleTypeDef *h, const uint8_t *buf, int n) {
    for (int i = 0; i < n; i++) {
        *uart_rx_ptr = buf[i];
        Luna_RxCallback(h);
    }
}

int main(void) {
    UART_HandleTypeDef huart_fcs = {.Instance = 1};
    UART_HandleTypeDef huart_luna = {.Instance = 2};

    /* 1. fcs_comm.c: 2-frame E-Stop confirm, unread E-Stop latch, delta accum, FIRING lock, sliding resync */
    FCS_Comm_Init(&huart_fcs);
    uint8_t pkt[8];
    float gp = 0.0f, gt = 0.0f;
    uint8_t gspd = 0u, gst = 0u;

    /* Tek ESTOP paketi kabul edilmemeli */
    build_fcs_pkt(pkt, 0, 0, 0, PROTO_STATE_ESTOP);
    feed_fcs_bytes(&huart_fcs, pkt, 8);
    assert(!FCS_Comm_GetCommand(&gp, &gt, &gspd, &gst));

    /* 2. ESTOP paketi onaylar; okunmadan gelen TRACKING bunu ezemez */
    feed_fcs_bytes(&huart_fcs, pkt, 8);
    build_fcs_pkt(pkt, 10, 5, 100, PROTO_STATE_TRACKING);
    feed_fcs_bytes(&huart_fcs, pkt, 8);
    assert(FCS_Comm_GetCommand(&gp, &gt, &gspd, &gst));
    assert((gst & PROTO_STATE_MASK) == PROTO_STATE_ESTOP);

    /* Delta biriktirme + FIRING durumunun LOCKED tarafindan ezilmemesi */
    build_fcs_pkt(pkt, 5, 2, 200, PROTO_STATE_FIRING);
    feed_fcs_bytes(&huart_fcs, pkt, 8);
    build_fcs_pkt(pkt, 3, -1, 210, PROTO_STATE_LOCKED);
    feed_fcs_bytes(&huart_fcs, pkt, 8);
    assert(FCS_Comm_GetCommand(&gp, &gt, &gspd, &gst));
    assert(fabsf(gp - 0.8f) < 1e-4f);
    assert(fabsf(gt - 0.1f) < 1e-4f);
    assert((gst & PROTO_STATE_MASK) == PROTO_STATE_FIRING);

    /* Bozuk cerceve icindeki 0xAA'ya kayarak resync + gecersiz state (7) reddi */
    uint8_t bad_inv[8];
    build_fcs_pkt(bad_inv, 20, 0, 0, 7u);
    feed_fcs_bytes(&huart_fcs, bad_inv, 8);
    assert(!FCS_Comm_GetCommand(&gp, &gt, &gspd, &gst));

    uint8_t prefix_noise[4] = {PROTO_PC_TO_STM_HEADER, 0x01, 0x02, 0x03};
    uint8_t dummy_tail[4] = {0x04, 0x05, 0x06, 0xFF};
    build_fcs_pkt(pkt, 12, -4, 150, PROTO_STATE_TRACKING);
    feed_fcs_bytes(&huart_fcs, prefix_noise, 4);
    feed_fcs_bytes(&huart_fcs, pkt, 8);
    feed_fcs_bytes(&huart_fcs, dummy_tail, 4);
    assert(FCS_Comm_GetCommand(&gp, &gt, &gspd, &gst));
    assert(fabsf(gp - 1.2f) < 1e-4f && fabsf(gt - (-0.4f)) < 1e-4f);

    /* 2. flywheel_solenoid.c: stall korumasi, 150ms rampa, 80ms/150ms solenoid FSM, EmergencyStop */
    stub_tick_ms = 0u;
    Launcher_Init();
    assert(!Launcher_TriggerFire());  /* kapalı iken red */
    Launcher_Flywheel_Enable(true);
    assert(!Launcher_TriggerFire());  /* t=0'da devir yok -> red */

    stub_tick_ms = FLYWHEEL_SOFT_START_MS / 2u;
    Launcher_Update();
    assert(last_tim1_ccr2 > 0u && last_tim1_ccr2 < FLYWHEEL_DEFAULT_PULSE);

    stub_tick_ms = FLYWHEEL_SOFT_START_MS;
    Launcher_Update();
    assert(Launcher_IsFlywheelActive());
    Launcher_Flywheel_SetDuty(FLYWHEEL_MIN_FIRE_DUTY - 10u);
    stub_tick_ms += FLYWHEEL_SOFT_START_MS + 10u;
    Launcher_Update();
    assert(!Launcher_TriggerFire());  /* stall esigi altinda red */

    Launcher_Flywheel_SetDuty(FLYWHEEL_DEFAULT_DUTY_PCT);
    stub_tick_ms += FLYWHEEL_SOFT_START_MS + 10u;
    Launcher_Update();
    assert(Launcher_TriggerFire());
    assert(last_solenoid_pin == GPIO_PIN_SET && Launcher_IsFiring());

    stub_tick_ms += SOLENOID_PULSE_MS;
    Launcher_Update();
    assert(last_solenoid_pin == GPIO_PIN_RESET && Launcher_IsFiring());
    stub_tick_ms += SOLENOID_RELOAD_MS;
    Launcher_Update();
    assert(!Launcher_IsFiring());

    assert(Launcher_TriggerFire());
    Launcher_EmergencyStop();
    assert(last_tim1_ccr2 == 0u && last_solenoid_pin == GPIO_PIN_RESET && !Launcher_IsFiring());

    /* 3. servo_driver.c: ApplyCorrection hiz/adim & clamp, smooth +/-3.0 deg anti-windup, HomeStep */
    stub_tick_ms = 1000u;
    Servo_Init();
    Servo_ApplyCorrection(10.0f, -10.0f);  /* MAX_STEP = 1.5 */
    assert(fabsf(Servo_GetPan() - 91.5f) < 1e-4f);
    assert(fabsf(Servo_GetTilt() - 88.5f) < 1e-4f);
    Servo_SetPan(90.0f);
    Servo_SetTilt(90.0f);
    for (int i = 0; i < 6; i++) {
        stub_tick_ms += 10u;
        Servo_QueueSmoothCorrection(1.5f, 1.5f);
    }
    stub_tick_ms += 10u;
    Servo_UpdateSmooth();
    assert(Servo_GetPan() <= 93.05f && Servo_GetTilt() <= 93.05f);
    assert(!Servo_HomeStep());
    Servo_SetPan(90.05f);
    Servo_SetTilt(89.95f);
    assert(Servo_HomeStep());

    /* 4. luna_read.c: 0x59 0x59 resync ve LUNA_TIMEOUT_MS stale sifirlama */
    Luna_Init(&huart_luna);
    stub_tick_ms = 5000u;
    uint8_t luna_noise_and_pkt[12] = {PROTO_LUNA_HEADER, 0x11, PROTO_LUNA_HEADER, PROTO_LUNA_HEADER, 200u, 0u, 100u, 2u, 0u, 0u, 0u, 0u};
    uint8_t lcs = 0u;
    for (int i = 2; i < 10; i++) lcs += luna_noise_and_pkt[i];
    luna_noise_and_pkt[10] = lcs;
    feed_luna_bytes(&huart_luna, luna_noise_and_pkt, 11);

    uint16_t ld = 0u, ls = 0u;
    Luna_GetReading(&ld, &ls);
    assert(ld == 200u && ls == (100u | (2u << 8)));

    stub_tick_ms += LUNA_TIMEOUT_MS + 10u;
    Luna_GetReading(&ld, &ls);
    assert(ld == 0u && ls == 0u);
    (void)last_tim3_ccr1;
    (void)last_tim3_ccr2;

    printf("ALL_STM32_C_TESTS_PASSED\n");
    return 0;
}
"""


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc bulunamadi")
def test_stm32_c_firmware_behavior(tmp_path: Path) -> None:
    """Host gcc ile STM32 C modullerini derler ve protokol/guvenlik/servo/LiDAR davranislarini dogrular."""
    (tmp_path / "stm32f4xx_hal.h").write_text(_HAL_STUB_H, encoding="utf-8")
    harness_c = tmp_path / "harness.c"
    harness_c.write_text(_HARNESS_C, encoding="utf-8")
    exe_path = tmp_path / "stm32_harness.exe"

    src_dir = ROOT / "stm32" / "Core" / "Src"
    inc_dir = ROOT / "stm32" / "Core" / "Inc"
    sources = [
        str(harness_c),
        str(src_dir / "fcs_comm.c"),
        str(src_dir / "flywheel_solenoid.c"),
        str(src_dir / "servo_driver.c"),
        str(src_dir / "luna_read.c"),
    ]
    comp = subprocess.run(
        ["gcc", "-std=c11", "-Wall", "-I", str(tmp_path), "-I", str(inc_dir), *sources, "-lm", "-o", str(exe_path)],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, f"STM32 C derleme hatasi:\n{comp.stderr}"

    run = subprocess.run([str(exe_path)], capture_output=True, text=True)
    assert run.returncode == 0, f"STM32 C test hatasi:\n{run.stdout}\n{run.stderr}"
    assert "ALL_STM32_C_TESTS_PASSED" in run.stdout
