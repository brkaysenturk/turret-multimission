"""
================================================================================
MODUL: BIRLESIK STM32 SERI HABERLESME MOTORU (TURRET CORE COMM)
================================================================================
Uc gorev arasinda paylasilan 4 katmanli ST-Link/STM32 COM port taramasini,
8 baytlik komut cercevesi paketlemeyi, 10 baytlik telemetri cercevesi ayristirmayi,
birlesik `TurretCommunicator` / `ChallengeCommunicator` taban siniflarini ve
paylasilan sahiplik icin `SharedCommHandle` sarmalayicisini saglar.
================================================================================
"""

from __future__ import annotations

import math
import struct
import threading
import time
from typing import Any, Optional

try:
    import serial
    import serial.tools.list_ports
except ImportError:  # optional hardware dependency
    serial = None

from turret_core.protocol import (
    ANGLE_OFFSET_DEG,
    ANGLE_SCALE,
    CMD_FORMAT,
    PC_TO_STM_HEADER,
    STATE_FIRING,
    STATE_TRACKING,
    STM_TO_PC_HEADER,
    TLM_FORMAT,
    TLM_FRAME_LEN,
)

_ZERO_CMD_EPS = 1e-9
_INT16_STEP_LIMIT = 32000
_RX_BUFFER_MAX = 4096


def find_stm32_port(explicit_port: Optional[str] = None, serial_mod: Any = None) -> Optional[str]:
    """Mevcut seri portlari 4 katmanli oncelik sirasina gore tarar (ezber port yok)."""
    s_mod = serial if serial_mod is None else serial_mod
    if s_mod is None:
        return None
    try:
        available = list(s_mod.tools.list_ports.comports())
    except Exception:
        return None
    if not available:
        return None

    # 1. Kullanici acikca port verdiyse yalnizca onu kullan (baska porta dusme).
    if explicit_port:
        for p in available:
            if p.device.upper() == explicit_port.upper():
                return p.device
        return None

    # 2. ST-Link / STM32 USB VID (0483).
    for p in available:
        desc = (p.description or "").lower()
        hwid = (getattr(p, "hwid", "") or "").lower()
        if (
            getattr(p, "vid", None) == 0x0483
            or "0483:" in hwid
            or "stlink" in desc
            or "stm" in desc
            or "stmicroelectronics" in desc
        ):
            return p.device

    # 3. Sistemde tek bir USB seri port varsa (anakart COM1 / Bluetooth haric).
    if len(available) == 1:
        lone = available[0]
        hwid_l = (getattr(lone, "hwid", "") or "").lower()
        if getattr(lone, "vid", None) is not None or "usb" in hwid_l:
            return lone.device

    # 4. Genel USB-Serial donanimlari.
    for p in available:
        desc = (p.description or "").lower()
        if any(x in desc for x in ["ch340", "cp210", "ftdi", "usb serial", "usb-to-serial"]):
            return p.device
    return None


def pack_cmd_frame(pan_ticks: int, tilt_ticks: int, speed_byte: int, state_byte: int) -> bytes:
    """8 baytlik PC -> STM32 ikili komut cercevesini checksum dahil paketler."""
    payload = struct.pack(
        CMD_FORMAT,
        PC_TO_STM_HEADER,
        int(pan_ticks),
        int(tilt_ticks),
        int(speed_byte) & 0xFF,
        int(state_byte) & 0xFF,
    )
    checksum = sum(payload) & 0xFF
    return payload + bytes([checksum])


def parse_rx_frames(rx_buffer: bytearray) -> list[tuple[int, int, float, float]]:
    """
    Tampondaki tum gecerli 10 baytlik STM32 -> PC telemetri paketlerini ayiklar.
    Donus: [(dist_cm, strength, pan_deg, tilt_deg), ...]
    """
    parsed: list[tuple[int, int, float, float]] = []
    while len(rx_buffer) >= TLM_FRAME_LEN:
        header_index = rx_buffer.find(bytes([STM_TO_PC_HEADER]))
        if header_index < 0:
            rx_buffer.clear()
            break
        if header_index > 0:
            del rx_buffer[:header_index]
        if len(rx_buffer) < TLM_FRAME_LEN:
            break

        packet = rx_buffer[:TLM_FRAME_LEN]
        payload_end = TLM_FRAME_LEN - 1
        calc_csum = (STM_TO_PC_HEADER + sum(packet[1:payload_end])) & 0xFF
        if calc_csum != packet[payload_end]:
            del rx_buffer[0]
            continue

        dist, strength, p_raw, t_raw = struct.unpack(TLM_FORMAT, bytes(packet[1:payload_end]))
        pan_deg = (p_raw / ANGLE_SCALE) - ANGLE_OFFSET_DEG
        tilt_deg = (t_raw / ANGLE_SCALE) - ANGLE_OFFSET_DEG
        parsed.append((dist, strength, pan_deg, tilt_deg))
        del rx_buffer[:TLM_FRAME_LEN]
    return parsed


class SharedCommHandle:
    """
    Paylasilan `TurretCommunicator` ornegini `CommProtocol` sozlesmesiyle sunar;
    `close()` cagrisini etkisiz birakir (port yalnizca ana baslatici cikisinda kapanir).
    """

    def __init__(self, comm: Any):
        self._comm = comm

    @property
    def port(self) -> Optional[str]:
        return self._comm.port

    @property
    def is_port_open(self) -> bool:
        return bool(self._comm.is_port_open)

    def is_connected(self) -> bool:
        conn = getattr(self._comm, "is_connected", False)
        return bool(conn() if callable(conn) else conn)

    @property
    def is_luna_online(self) -> bool:
        return bool(self._comm.is_luna_online)

    @property
    def pan_angle(self) -> float:
        p, _ = self._comm.get_servo_angles()
        return 0.0 if p is None else float(p)

    @property
    def tilt_angle(self) -> float:
        _, t = self._comm.get_servo_angles()
        return 0.0 if t is None else float(t)

    def get_luna_data(self):
        return self._comm.get_luna_data()

    def get_servo_angles(self):
        return self._comm.get_servo_angles()

    def send_command(
        self,
        delta_pan_deg: float,
        delta_tilt_deg: float,
        speed_pwm: float = 0.0,
        state: int = STATE_TRACKING,
    ) -> bool:
        return bool(self._comm.send_command(delta_pan_deg, delta_tilt_deg, speed_pwm=speed_pwm, state=state))

    def send(self, pan_angle: float, tilt_angle: float, fcs_state: int, speed_pwm: int = 0) -> None:
        self._comm.send(pan_angle, tilt_angle, fcs_state, speed_pwm=speed_pwm)

    def trigger_fire(self) -> bool:
        return bool(self._comm.trigger_fire())

    def close(self) -> None:
        return None


class TurretCommunicator:
    """
    Birlesik STM32 ikili haberlesme taban sinifi (FCS semantigi + ortak CommProtocol metodlari).
    """

    @staticmethod
    def _serial_module():
        return serial

    def __init__(self, port=None, baudrate=115200, reconnect_interval=2.0, stale_timeout=0.3):
        self.port = port
        self.baudrate = baudrate
        self.reconnect_interval = reconnect_interval
        self.stale_timeout = stale_timeout

        self.last_reconnect_attempt = 0.0
        self.ser = None
        self._explicit_port = port
        self._connect_lock = threading.Lock()
        self._lock = threading.Lock()
        self._rx_buffer = bytearray()

        self.distance = 0
        self.strength = 0
        self.servo_pan_deg = 0.0
        self.servo_tilt_deg = 0.0
        self.has_servo_telemetry = False
        self.last_valid_time = -1e9
        self._tx_timeout_streak = 0

        self.residue_pan = 0.0
        self.residue_tilt = 0.0

        self.running = True
        self.connect()
        self.thread = threading.Thread(target=self._binary_reader_worker, daemon=True)
        self.thread.start()

    def _find_target_port(self):
        return find_stm32_port(
            explicit_port=getattr(self, "_explicit_port", None),
            serial_mod=self._serial_module(),
        )

    def connect(self):
        """Seri port baglantisini thread-guvenli baslatir."""
        s_mod = self._serial_module()
        with self._connect_lock:
            if self.is_connected:
                return True
            self.last_reconnect_attempt = time.monotonic()
            if s_mod is None:
                with self._lock:
                    self.ser = None
                return False
            target_port = self._find_target_port()
            if not target_port:
                with self._lock:
                    self.ser = None
                return False

            try:
                with self._lock:
                    if self.ser and self.ser.is_open:
                        self.ser.close()
                    self.ser = s_mod.Serial(
                        target_port,
                        self.baudrate,
                        timeout=0.04,
                        write_timeout=0.04,
                    )
                    self._rx_buffer.clear()
                    self.residue_pan = 0.0
                    self.residue_tilt = 0.0
                    self.has_servo_telemetry = False
                self.port = target_port
                return True
            except Exception as exc:
                ser_exc = getattr(s_mod, "SerialException", OSError)
                if not isinstance(exc, (ser_exc, OSError)):
                    raise
                with self._lock:
                    self.ser = None
                return False

    @property
    def is_connected(self):
        with self._lock:
            return self.ser is not None and self.ser.is_open

    @property
    def is_port_open(self) -> bool:
        with self._lock:
            return bool(self.ser and self.ser.is_open)

    @property
    def pan_angle(self) -> float:
        p, _ = self.get_servo_angles()
        return 0.0 if p is None else float(p)

    @property
    def tilt_angle(self) -> float:
        _, t = self.get_servo_angles()
        return 0.0 if t is None else float(t)

    @property
    def is_luna_online(self):
        """TF-Luna LiDAR'in STM32 uzerinden canli telemetri akitip akitmadigini dondurur."""
        with self._lock:
            connected = self.ser is not None and self.ser.is_open
            fresh = (time.monotonic() - self.last_valid_time) <= self.stale_timeout
            has_signal = self.distance > 0 or self.strength > 0
        return connected and fresh and has_signal

    def _disconnect_port(self):
        """Seri portu guvenlice sifirlar, worker thread'i calisir durumda tutar."""
        with self._lock:
            if self.ser:
                try:
                    if self.ser.is_open:
                        self.ser.close()
                except Exception:
                    pass
                finally:
                    self.ser = None
            self._rx_buffer.clear()
            self.residue_pan = 0.0
            self.residue_tilt = 0.0
            self.has_servo_telemetry = False

    def send(self, pan_angle: float, tilt_angle: float, fcs_state: int, speed_pwm: int = 0):
        """Taret hedef acilarini, motor hizini ve durumunu 8 baytlik binary paket olarak gonderir."""
        if not self.is_connected:
            return

        pan_val = float(pan_angle)
        tilt_val = float(tilt_angle)
        if not math.isfinite(pan_val):
            pan_val = 0.0
        if not math.isfinite(tilt_val):
            tilt_val = 0.0

        spd = max(0, min(255, int(speed_pwm)))
        state = int(fcs_state) & 0xFF
        s_mod = self._serial_module()
        try:
            with self._lock:
                if abs(pan_val) < _ZERO_CMD_EPS:
                    self.residue_pan = 0.0
                    p = 0
                else:
                    total_p = pan_val * ANGLE_SCALE + self.residue_pan
                    p_step = int(round(total_p))
                    self.residue_pan = total_p - p_step
                    p = max(-_INT16_STEP_LIMIT, min(_INT16_STEP_LIMIT, p_step))

                if abs(tilt_val) < _ZERO_CMD_EPS:
                    self.residue_tilt = 0.0
                    t = 0
                else:
                    total_t = tilt_val * ANGLE_SCALE + self.residue_tilt
                    t_step = int(round(total_t))
                    self.residue_tilt = total_t - t_step
                    t = max(-_INT16_STEP_LIMIT, min(_INT16_STEP_LIMIT, t_step))

                frame = pack_cmd_frame(p, t, spd, state)
                if self.ser and self.ser.is_open:
                    self.ser.write(frame)
                    self._tx_timeout_streak = 0
        except Exception as exc:
            timeout_exc = getattr(s_mod, "SerialTimeoutException", TimeoutError) if s_mod else TimeoutError
            ser_exc = getattr(s_mod, "SerialException", OSError) if s_mod else OSError
            if isinstance(exc, timeout_exc):
                streak = getattr(self, "_tx_timeout_streak", 0) + 1
                self._tx_timeout_streak = streak
                if streak >= 3:
                    self._tx_timeout_streak = 0
                    self._disconnect_port()
            elif isinstance(exc, (ser_exc, OSError)):
                self._tx_timeout_streak = 0
                self._disconnect_port()
            else:
                raise

    def send_command(
        self,
        delta_pan_deg: float,
        delta_tilt_deg: float,
        speed_pwm: float = 0.0,
        state: int = STATE_TRACKING,
    ) -> bool:
        """Birlesik `CommProtocol` uyumlu komut gonderim arayuzu."""
        if not self.is_connected:
            return False
        spd = int(max(0, min(255, round(float(speed_pwm)))))
        self.send(delta_pan_deg, delta_tilt_deg, int(state), speed_pwm=spd)
        return bool(self.is_connected)

    def trigger_fire(self) -> bool:
        """80 ms solenoid darbesi ile atisi tetikler."""
        return self.send_command(0.0, 0.0, speed_pwm=0.0, state=STATE_FIRING)

    def non_closing_view(self) -> SharedCommHandle:
        """Paylasilan sahiplik icin `close()` etkisiz gorunum dondurur."""
        return SharedCommHandle(self)

    def _consume_rx_buffer(self):
        """Biriken baytlardan gecerli 10 baytlik telemetri paketlerini thread-guvenli ayiklar."""
        with self._lock:
            frames = parse_rx_frames(self._rx_buffer)
            if frames:
                dist, strength, pan_deg, tilt_deg = frames[-1]
                self.distance = dist
                self.strength = strength
                self.servo_pan_deg = pan_deg
                self.servo_tilt_deg = tilt_deg
                self.has_servo_telemetry = True
                self.last_valid_time = time.monotonic()

    def _binary_reader_worker(self):
        """STM32'den gelen 10 baytlik ikili telemetri paketlerini okur."""
        s_mod = self._serial_module()
        ser_exc = getattr(s_mod, "SerialException", OSError) if s_mod else OSError
        while self.running:
            if not self.is_connected:
                now = time.monotonic()
                if (now - self.last_reconnect_attempt) > self.reconnect_interval:
                    self.connect()
                time.sleep(0.1)
                continue

            try:
                raw_bytes = b""
                with self._lock:
                    if not self.ser or not self.ser.is_open:
                        continue
                    waiting = self.ser.in_waiting
                    if waiting > 0:
                        raw_bytes = self.ser.read(waiting)
                        if raw_bytes:
                            self._rx_buffer.extend(raw_bytes)
                            if len(self._rx_buffer) > _RX_BUFFER_MAX:
                                del self._rx_buffer[:-TLM_FRAME_LEN]

                if raw_bytes:
                    self._consume_rx_buffer()
                else:
                    time.sleep(0.002)
            except (ser_exc, OSError):
                self._disconnect_port()
                time.sleep(0.1)
            except Exception:
                time.sleep(0.01)

    def get_luna_data(self):
        """(mesafe_cm, sinyal_gucu) dondurur. 0.3 sn veri gelmezse (0, 0) dondurur."""
        with self._lock:
            if time.monotonic() - self.last_valid_time > self.stale_timeout:
                return 0, 0
            return self.distance, self.strength

    def get_servo_angles(self):
        """STM32 servo acilarini (pan_deg, tilt_deg) dondurur; bayatsa (None, None)."""
        with self._lock:
            if not self.has_servo_telemetry or (time.monotonic() - self.last_valid_time > self.stale_timeout):
                return None, None
            return self.servo_pan_deg, self.servo_tilt_deg

    def close(self):
        """Seri portu ve okuma thread'ini guvenli kapatir."""
        self.running = False
        self._disconnect_port()
        try:
            if hasattr(self, "thread") and self.thread.is_alive():
                self.thread.join(timeout=0.2)
        except Exception:
            pass


class ChallengeCommunicator:
    """
    Basket ve Dart gorevleri icin birlesik STM32 ikili seri haberlesme tabani.
    Derece tabanli `_accum_pan` / `_accum_tilt` kalinti akumuasyonu, tazelik tabanli
    `is_connected()` metodu ve `send_command` / `trigger_fire` arayuzunu uygular.
    """

    _DEFAULT_BAUDRATE = 115200

    @staticmethod
    def _serial_module():
        return serial

    def __init__(self, port=None, baudrate=None, reconnect_interval=2.0, stale_timeout=0.3):
        self.port = port
        self._explicit_port = port
        self.baudrate = self._DEFAULT_BAUDRATE if baudrate is None else baudrate
        self.reconnect_interval = reconnect_interval
        self.stale_timeout = stale_timeout

        self.last_reconnect_attempt = 0.0
        self.ser = None
        self._lock = threading.Lock()
        self._rx_buffer = bytearray()

        self.distance = 0
        self.strength = 0
        self.pan_angle = 0.0
        self.tilt_angle = 0.0
        self.last_rx_time = -1e9

        self._accum_pan = 0.0
        self._accum_tilt = 0.0

        self.running = True
        self._connect()
        self.thread = threading.Thread(target=self._rx_worker, daemon=True)
        self.thread.start()

    def _find_port(self):
        return find_stm32_port(
            explicit_port=getattr(self, "_explicit_port", None),
            serial_mod=self._serial_module(),
        )

    def _connect(self):
        s_mod = self._serial_module()
        if not s_mod:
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
                self.ser = s_mod.Serial(target_port, self.baudrate, timeout=0.02, write_timeout=0.04)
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
        with self._lock:
            if not (self.ser and self.ser.is_open) or (time.monotonic() - self.last_rx_time > self.stale_timeout):
                return 0, 0
            return int(self.distance), int(self.strength)

    def get_servo_angles(self):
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
                self._accum_pan -= pan_ticks / ANGLE_SCALE
                pan_ticks = max(-_INT16_STEP_LIMIT, min(_INT16_STEP_LIMIT, pan_ticks))

            if abs(tilt_val) < _ZERO_CMD_EPS:
                self._accum_tilt = 0.0
                tilt_ticks = 0
            else:
                self._accum_tilt += tilt_val
                tilt_ticks = int(round(self._accum_tilt * ANGLE_SCALE))
                self._accum_tilt -= tilt_ticks / ANGLE_SCALE
                tilt_ticks = max(-_INT16_STEP_LIMIT, min(_INT16_STEP_LIMIT, tilt_ticks))

            spd_byte = int(max(0, min(255, round(spd_val)))) & 0xFF
            try:
                packet = pack_cmd_frame(pan_ticks, tilt_ticks, spd_byte, int(state) & 0xFF)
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

    def send(self, pan_angle: float, tilt_angle: float, fcs_state: int, speed_pwm: int = 0) -> None:
        self.send_command(pan_angle, tilt_angle, speed_pwm=float(speed_pwm), state=int(fcs_state))

    def trigger_fire(self):
        return self.send_command(0.0, 0.0, state=STATE_FIRING)

    def non_closing_view(self) -> SharedCommHandle:
        return SharedCommHandle(self)

    def _rx_worker(self):
        """Arka planda telemetri paketlerini (10 bayt) ayristiran thread."""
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
                    frames = parse_rx_frames(self._rx_buffer)
                    if frames:
                        dist_raw, str_raw, pan_deg, tilt_deg = frames[-1]
                        self.distance = dist_raw
                        self.strength = str_raw
                        self.pan_angle = pan_deg
                        self.tilt_angle = tilt_deg
                        self.last_rx_time = time.monotonic()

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
