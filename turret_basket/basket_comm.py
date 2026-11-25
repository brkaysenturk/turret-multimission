"""
================================================================================
BASKET CHALLENGE: STM32 SERI PORT SURUCUSU (FCS COMMUNICATOR)
================================================================================
PC ile STM32F401RE arasindaki 100 Hz ikili (binary) iletisim katmani.
- ST-Link Sanal COM Portunu otomatik tanir.
- Pan ve Tilt servo komutlarini (0.1 derece cozunurluk) gonderir.
- 80 ms solenoid firlatma darbesini (STATE_FIRING) tetikler.
- TF-Luna LiDAR mesafe telemetrisini ve guncel servo acilarini okur.
================================================================================
"""

import math
import struct
import threading
import time

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    serial = None

from turret_basket.config import CONFIG
# Protokol Sabitleri (turret_basket.protocol - Tek Kaynak SSOT)
from turret_basket.protocol import (
    PC_TO_STM_HEADER,
    STM_TO_PC_HEADER,
    TLM_FRAME_LEN,
    ANGLE_SCALE,
    ANGLE_OFFSET_DEG,
    CMD_FORMAT,
    TLM_FORMAT,
    STATE_TRACKING,
    STATE_FIRING,
)


_ZERO_CMD_EPS = 1e-9
_INT16_STEP_LIMIT = 32000
_RX_BUFFER_MAX = 4096


class FCSCommunicator:
    """STM32 mikrodenetleyici ile ikili paket uzerinden konusan iletisim sinifi."""

    def __init__(self, port=None, baudrate=None, reconnect_interval=2.0, stale_timeout=0.3):
        self.port = port
        self.baudrate = CONFIG.hardware.baudrate if baudrate is None else baudrate
        self.reconnect_interval = reconnect_interval
        self.stale_timeout = stale_timeout

        self.last_reconnect_attempt = 0.0
        self.ser = None
        self._lock = threading.Lock()
        self._rx_buffer = bytearray()

        # Telemetri
        self.distance = 0       # cm (TF-Luna)
        self.strength = 0       # TF-Luna sinyal gucu
        self.pan_angle = 0.0    # Merkezden goreli derece (-75 .. +75)
        self.tilt_angle = 0.0   # Merkezden goreli derece (-25 .. +25)
        self.last_rx_time = -1e9

        # Kuantalama biriktiricisi
        self._accum_pan = 0.0
        self._accum_tilt = 0.0

        self.running = True
        self._connect()
        self.thread = threading.Thread(target=self._rx_worker, daemon=True)
        self.thread.start()

    def _find_port(self):
        """Windows COM portlarinda ST-Link veya guvenli USB-Serial donanimini 4 katmanli tarar."""
        if not serial:
            return None
        try:
            ports = list(serial.tools.list_ports.comports())
        except Exception:
            return None
        if not ports:
            return None

        # 1. Kullanici acikca port verdiyse yalnizca onu kullan (baska porta dusme)
        if self.port:
            for p in ports:
                if p.device.upper() == self.port.upper():
                    return p.device
            return None

        # 2. STMicroelectronics VID: 0483 veya ST-Link
        for p in ports:
            desc = (p.description or "").lower()
            hwid = (getattr(p, "hwid", "") or "").lower()
            if getattr(p, "vid", None) == 0x0483 or "0483:" in hwid or "stlink" in desc or "stm" in desc or "stmicroelectronics" in desc:
                return p.device

        # 3. Sistemde tek bir USB seri port varsa (anakart COM1 / Bluetooth haric)
        if len(ports) == 1:
            lone = ports[0]
            hwid_l = (getattr(lone, "hwid", "") or "").lower()
            if getattr(lone, "vid", None) is not None or "usb" in hwid_l:
                return lone.device

        # 4. Genel USB-Serial donusturuculer (rastgele COM1/Bluetooth secilmez)
        for p in ports:
            desc = (p.description or "").lower()
            if any(x in desc for x in ["ch340", "cp210", "ftdi", "usb serial", "usb-to-serial"]):
                return p.device
        return None

    def _connect(self):
        if not serial:
            return False
        now = time.monotonic()
        if now - self.last_reconnect_attempt < self.reconnect_interval:
            return False
        self.last_reconnect_attempt = now

        target_port = self._find_port()
        if not target_port:
            return False

        try:
            with self._lock:
                if self.ser and self.ser.is_open:
                    self.ser.close()
                self.ser = serial.Serial(target_port, self.baudrate, timeout=0.02, write_timeout=0.04)
                self.port = target_port
                self._rx_buffer.clear()
                self._accum_pan = 0.0
                self._accum_tilt = 0.0
            return True
        except Exception:
            with self._lock:
                self.ser = None
            return False

    def is_connected(self):
        with self._lock:
            return bool(self.ser and self.ser.is_open and (time.monotonic() - self.last_rx_time < self.stale_timeout))

    @property
    def is_port_open(self) -> bool:
        with self._lock:
            return bool(self.ser and self.ser.is_open)

    @property
    def is_luna_online(self) -> bool:
        with self._lock:
            return (
                bool(self.ser and self.ser.is_open)
                and (time.monotonic() - self.last_rx_time <= self.stale_timeout)
                and (self.distance > 0 or self.strength > 0)
            )

    def get_luna_data(self):
        """Kilitli ve tazelik kontrollu (dist_cm, strength) okur."""
        with self._lock:
            if not (self.ser and self.ser.is_open) or (time.monotonic() - self.last_rx_time > self.stale_timeout):
                return 0, 0
            return int(self.distance), int(self.strength)

    def get_servo_angles(self):
        """Kilitli ve tazelik kontrollu (pan_deg, tilt_deg) okur; bayatsa (None, None)."""
        with self._lock:
            if not (self.ser and self.ser.is_open) or (time.monotonic() - self.last_rx_time > self.stale_timeout):
                return None, None
            return float(self.pan_angle), float(self.tilt_angle)

    def send_command(
        self,
        delta_pan_deg: float,
        delta_tilt_deg: float,
        speed_pwm: float = 0.0,
        state: int = STATE_TRACKING,
    ):
        """STM32'ye 0.1 derece cozunurlukte goreli hareket, TB6612FNG PWM devri ve ates komutu yollar."""
        pan_val = float(delta_pan_deg)
        tilt_val = float(delta_tilt_deg)
        spd_val = float(speed_pwm)
        if not math.isfinite(pan_val):
            pan_val = 0.0
        if not math.isfinite(tilt_val):
            tilt_val = 0.0
        if not math.isfinite(spd_val):
            spd_val = 0.0

        with self._lock:
            if not self.ser or not self.ser.is_open:
                if abs(pan_val) < _ZERO_CMD_EPS:
                    self._accum_pan = 0.0
                if abs(tilt_val) < _ZERO_CMD_EPS:
                    self._accum_tilt = 0.0
                return False

            if abs(pan_val) < _ZERO_CMD_EPS:
                self._accum_pan = 0.0
                pan_ticks = 0
            else:
                self._accum_pan += pan_val
                pan_ticks = int(round(self._accum_pan * ANGLE_SCALE))
                self._accum_pan -= (pan_ticks / ANGLE_SCALE)
                pan_ticks = max(-_INT16_STEP_LIMIT, min(_INT16_STEP_LIMIT, pan_ticks))

            if abs(tilt_val) < _ZERO_CMD_EPS:
                self._accum_tilt = 0.0
                tilt_ticks = 0
            else:
                self._accum_tilt += tilt_val
                tilt_ticks = int(round(self._accum_tilt * ANGLE_SCALE))
                self._accum_tilt -= (tilt_ticks / ANGLE_SCALE)
                tilt_ticks = max(-_INT16_STEP_LIMIT, min(_INT16_STEP_LIMIT, tilt_ticks))

            spd_byte = int(max(0, min(255, round(spd_val)))) & 0xFF
            try:
                payload = struct.pack(CMD_FORMAT, PC_TO_STM_HEADER, pan_ticks, tilt_ticks, spd_byte, int(state) & 0xFF)
                checksum = sum(payload) & 0xFF
                packet = payload + bytes([checksum])
                self.ser.write(packet)
                return True
            except Exception:
                try:
                    if self.ser:
                        self.ser.close()
                except Exception:
                    pass
                self.ser = None
                self._rx_buffer.clear()
                self._accum_pan = 0.0
                self._accum_tilt = 0.0
                return False

    def trigger_fire(self):
        """80 ms solenoid darbesi ile dart firlatmasini tetikler."""
        return self.send_command(0.0, 0.0, state=STATE_FIRING)

    def _rx_worker(self):
        """Arka planda telemetri paketlerini (10 bayt) ayrıştıran thread."""
        while self.running:
            with self._lock:
                port_open = bool(self.ser and self.ser.is_open)
            if not port_open:
                self._connect()
                time.sleep(0.1)
                continue

            try:
                with self._lock:
                    if not self.ser or not self.ser.is_open:
                        raw = b""
                    else:
                        waiting = self.ser.in_waiting
                        raw = self.ser.read(waiting) if waiting > 0 else b""
                if not raw:
                    time.sleep(0.005)
                    continue

                with self._lock:
                    self._rx_buffer.extend(raw)
                    if len(self._rx_buffer) > _RX_BUFFER_MAX:
                        del self._rx_buffer[:-TLM_FRAME_LEN]
                    while len(self._rx_buffer) >= TLM_FRAME_LEN:
                        if self._rx_buffer[0] != STM_TO_PC_HEADER:
                            self._rx_buffer.pop(0)
                            continue

                        frame = self._rx_buffer[:TLM_FRAME_LEN]
                        payload = frame[:-1]
                        expected_cs = sum(payload) & 0xFF
                        actual_cs = frame[-1]

                        if expected_cs == actual_cs:
                            dist_raw, str_raw, p_raw, t_raw = struct.unpack_from(TLM_FORMAT, payload, 1)
                            self.distance = dist_raw
                            self.strength = str_raw
                            self.pan_angle = (p_raw / ANGLE_SCALE) - ANGLE_OFFSET_DEG
                            self.tilt_angle = (t_raw / ANGLE_SCALE) - ANGLE_OFFSET_DEG
                            self.last_rx_time = time.monotonic()
                            del self._rx_buffer[:TLM_FRAME_LEN]
                        else:
                            self._rx_buffer.pop(0)

            except Exception:
                with self._lock:
                    try:
                        if self.ser:
                            self.ser.close()
                    except Exception:
                        pass
                    self.ser = None
                time.sleep(0.1)

    def close(self):
        self.running = False
        with self._lock:
            if self.ser and self.ser.is_open:
                try:
                    self.ser.close()
                except Exception:
                    pass
            self.ser = None
