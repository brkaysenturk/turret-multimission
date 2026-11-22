/*
 * ==============================================================================
 * MODUL: TF-LUNA ToF LiDAR OKUYUCU (USART1, 115200 8N1)
 * ==============================================================================
 * 9 baytlik cerceve:
 *   [0x59][0x59][distL][distH][ampL][ampH][tempL][tempH][checksum]
 *
 * Mesafe ve sinyal gucu ayristirilir; sicaklik baytlari su an kullanilmaz
 * (PC telemetri semasinda karsiligi yok). checksum 8 bit toplamdir; hatali
 * cercevede son gecerli okuma korunur. UART hata kesmesinde parser sifirlanir.
 * ==============================================================================
 */
#include "luna_read.h"
#include <stddef.h>

static UART_HandleTypeDef *luna_huart = NULL;
static uint8_t luna_rx_byte = 0;
static uint8_t luna_buffer[PROTO_LUNA_FRAME_LEN];
static uint8_t luna_index = 0;

static volatile uint16_t distance_cm = 0;
static volatile uint16_t signal_strength = 0;
static volatile uint32_t last_luna_rx_ms = 0u;
static volatile bool luna_has_rx = false;

void Luna_Init(UART_HandleTypeDef *huart)
{
    luna_huart = huart;
    luna_index = 0;
    distance_cm = 0;
    signal_strength = 0;
    last_luna_rx_ms = 0u;
    luna_has_rx = false;
    if (luna_huart != NULL)
    {
        HAL_UART_Receive_IT(luna_huart, &luna_rx_byte, 1);
    }
}

void Luna_RxCallback(UART_HandleTypeDef *huart)
{
    if (huart != luna_huart) return;

    uint8_t byte = luna_rx_byte;
    if (luna_index == 0)
    {
        if (byte == PROTO_LUNA_HEADER)
            luna_buffer[luna_index++] = byte;
    }
    else if (luna_index == 1)
    {
        if (byte == PROTO_LUNA_HEADER)
            luna_buffer[luna_index++] = byte;
        else
            luna_index = 0;
    }
    else
    {
        luna_buffer[luna_index++] = byte;

        if (luna_index >= PROTO_LUNA_FRAME_LEN)
        {
            if (Proto_VerifyChecksum(luna_buffer, PROTO_LUNA_FRAME_LEN))
            {
                distance_cm = luna_buffer[2] | (luna_buffer[3] << 8);
                signal_strength = luna_buffer[4] | (luna_buffer[5] << 8);
                last_luna_rx_ms = HAL_GetTick();
                luna_has_rx = true;
                luna_index = 0;
            }
            else
            {
                /* Checksum hatali: tampon icinde sonraki 0x59 0x59 basligina kaydir */
                uint8_t resync_idx = PROTO_LUNA_FRAME_LEN;
                for (uint8_t i = 1u; i < (uint8_t)(PROTO_LUNA_FRAME_LEN - 1u); i++)
                {
                    if (luna_buffer[i] == PROTO_LUNA_HEADER && luna_buffer[i + 1u] == PROTO_LUNA_HEADER)
                    {
                        resync_idx = i;
                        break;
                    }
                }
                if (resync_idx < PROTO_LUNA_FRAME_LEN)
                {
                    uint8_t remaining = (uint8_t)(PROTO_LUNA_FRAME_LEN - resync_idx);
                    for (uint8_t j = 0u; j < remaining; j++)
                    {
                        luna_buffer[j] = luna_buffer[resync_idx + j];
                    }
                    luna_index = remaining;
                }
                else if (luna_buffer[PROTO_LUNA_FRAME_LEN - 1u] == PROTO_LUNA_HEADER)
                {
                    luna_buffer[0] = PROTO_LUNA_HEADER;
                    luna_index = 1u;
                }
                else
                {
                    luna_index = 0u;
                }
            }
        }
    }

    if (luna_huart != NULL)
    {
        HAL_UART_Receive_IT(luna_huart, &luna_rx_byte, 1);
    }
}

void Luna_HandleError(void)
{
    luna_index = 0;
    if (luna_huart != NULL)
    {
        __HAL_UART_CLEAR_OREFLAG(luna_huart);
        __HAL_UART_CLEAR_NEFLAG(luna_huart);
        __HAL_UART_CLEAR_FEFLAG(luna_huart);
        __HAL_UART_CLEAR_PEFLAG(luna_huart);
        HAL_UART_Receive_IT(luna_huart, &luna_rx_byte, 1);
    }
}

void Luna_GetReading(uint16_t *dist_out, uint16_t *strength_out)
{
    uint16_t d = 0u;
    uint16_t s = 0u;
    uint32_t rx_ms = 0u;
    bool has_rx = false;

    __disable_irq();
    d = distance_cm;
    s = signal_strength;
    rx_ms = last_luna_rx_ms;
    has_rx = luna_has_rx;
    __enable_irq();

    if (!has_rx || (HAL_GetTick() - rx_ms) > LUNA_TIMEOUT_MS)
    {
        d = 0u;
        s = 0u;
    }

    if (dist_out != NULL) *dist_out = d;
    if (strength_out != NULL) *strength_out = s;
}

uint16_t Luna_GetDistance(void)
{
    uint16_t d = 0u;
    Luna_GetReading(&d, NULL);
    return d;
}

uint16_t Luna_GetStrength(void)
{
    uint16_t s = 0u;
    Luna_GetReading(NULL, &s);
    return s;
}

