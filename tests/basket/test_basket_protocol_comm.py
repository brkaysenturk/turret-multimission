"""
================================================================================
TEST KATEGORISI 1: BASKET KONFIGURASYON (SSOT), IKILI PROTOKOL VE HABERLESME
================================================================================
Kapsam:
- turret_basket.config (SSOT geometrik/fiziksel tutarlilik ve kare piksel kontrolu)
- turret_basket.protocol (0xAA komut, 0x55 telemetri, 0x59 TF-Luna cerceve sabitleri)
- turret_basket.basket_comm (100 Hz UART paketleme, checksum ve artik sifirlama)
================================================================================
"""

import struct

from turret_basket.config import CONFIG
from turret_basket.protocol import (
    PC_TO_STM_HEADER,
    STM_TO_PC_HEADER,
    LUNA_HEADER,
    CMD_FRAME_LEN,
    TLM_FRAME_LEN,
    LUNA_FRAME_LEN,
    ANGLE_SCALE,
    ANGLE_OFFSET_DEG,
    CMD_FORMAT,
    TLM_FORMAT,
    STATE_TRACKING,
    STATE_LOCKED,
    STATE_FIRING,
    STATE_ESTOP,
)
from turret_basket.basket_comm import FCSCommunicator
from turret_basket.rl_ballistics import RLBallistics
from turret_basket.engagement import BasketEngagement
from turret_basket.basket_manager import BasketManager


def test_basket_config_ssot():
    """turret_basket config degerlerinin geometrik ve fiziksel tutarliligini dogrular."""
    cam = CONFIG.camera
    assert cam.width == 1280
    assert cam.height == 720
    assert cam.fps == 30
    assert cam.fx > 0 and cam.fy > 0
    # Square pixel dogrulamasi (v_fov_deg = 28.6 ile fx ~= fy)
    assert abs(cam.fx - cam.fy) / cam.fx < 0.01

    hw = CONFIG.hardware
    assert hw.pan_min_deg < hw.pan_center_deg < hw.pan_max_deg
    assert hw.tilt_min_deg < hw.tilt_center_deg < hw.tilt_max_deg

    cup = CONFIG.cup
    assert cup.target_distance_min_m < cup.target_distance_max_m
    assert cup.mouth_diameter_m > 0

    ballistics = CONFIG.ballistics
    assert ballistics.firing_pulse_s == 0.080
    assert ballistics.spinup_time_s == 0.50
    assert ballistics.settle_time_s == 0.25
    assert ballistics.recovery_time_s == 0.50
    assert ballistics.parallax_pitch_margin_deg == 0.00  # Model 2 dogrudan cozer (paralaks 0)

    # Alt bilesenlerin CONFIG SSOT varsayilanlarini dogrulama
    eng = BasketEngagement()
    assert eng.spinup_time_s == ballistics.spinup_time_s
    assert eng.settle_time_s == ballistics.settle_time_s
    assert eng.firing_pulse_s == ballistics.firing_pulse_s
    assert eng.recovery_time_s == ballistics.recovery_time_s

    mgr = BasketManager(comm=None)
    assert mgr.MAX_LOCK_FRAMES == cup.lock_threshold_frames
    assert mgr.last_valid_dist_m == cup.nominal_distance_m

    b_ai = RLBallistics()
    assert b_ai.default_parallax_margin_deg == ballistics.parallax_pitch_margin_deg

    comm = FCSCommunicator(port=None)
    assert comm.baudrate == hw.baudrate


def test_basket_protocol_constants():
    """turret_basket.protocol ikili protokol sozlesmesini dogrular."""
    assert PC_TO_STM_HEADER == 0xAA
    assert STM_TO_PC_HEADER == 0x55
    assert LUNA_HEADER == 0x59

    assert CMD_FRAME_LEN == 8
    assert TLM_FRAME_LEN == 10
    assert LUNA_FRAME_LEN == 9

    assert ANGLE_SCALE == 10.0
    assert ANGLE_OFFSET_DEG == 90.0

    assert STATE_TRACKING == 0
    assert STATE_LOCKED == 1
    assert STATE_FIRING == 2
    assert STATE_ESTOP == 3


def test_basket_comm_packet_serialization_and_checksum():
    """STM32 ile gercek FCSCommunicator uzerinden TX paketleme, artik birikimi ve split RX cozumlemeyi dogrular."""
    import threading
    import time

    class FakeSerial:
        def __init__(self, rx_chunks=None):
            self.is_open = True
            self.written = bytearray()
            self.rx_chunks = list(rx_chunks or [])

        @property
        def in_waiting(self):
            return len(self.rx_chunks[0]) if self.rx_chunks else 0

        def read(self, n):
            if not self.rx_chunks:
                return b""
            chunk = self.rx_chunks.pop(0)
            return chunk

        def write(self, data):
            self.written.extend(data)
            return len(data)

        def close(self):
            self.is_open = False

    comm = FCSCommunicator(port=None)
    fake_ser = FakeSerial()
    comm.ser = fake_ser

    # 1. Gercek send_command uzerinden 8 bayt TX paketleme ve checksum dogrulamasi
    assert comm.send_command(2.5, -1.5, speed_pwm=190, state=STATE_LOCKED) is True
    assert len(fake_ser.written) == CMD_FRAME_LEN
    pkt = bytes(fake_ser.written)
    hdr, p_ticks, t_ticks, spd_b, st_b = struct.unpack(CMD_FORMAT, pkt[:-1])
    assert hdr == PC_TO_STM_HEADER
    assert p_ticks == 25 and t_ticks == -15
    assert spd_b == 190 and st_b == STATE_LOCKED
    assert (sum(pkt[:-1]) & 0xFF) == pkt[-1]

    # 2. Kuantalama artik biriktirici: 0.04 + 0.04 = 0.08 -> 1 tick (0.1 deg), sifirda temizlenir
    fake_ser.written.clear()
    comm.send_command(0.04, 0.0, state=STATE_TRACKING)
    _, p1, _, _, _ = struct.unpack(CMD_FORMAT, bytes(fake_ser.written[:-1]))
    assert p1 == 0
    fake_ser.written.clear()
    comm.send_command(0.04, 0.0, state=STATE_TRACKING)
    _, p2, _, _, _ = struct.unpack(CMD_FORMAT, bytes(fake_ser.written[:-1]))
    assert p2 == 1

    comm.send_command(0.0, 0.0)
    assert comm._accum_pan == 0.0
    assert comm._accum_tilt == 0.0

    # 3. Parcali (split) + basinda gurultulu 10 baytlik telemetri cercevesini _rx_worker ile ayiklama
    tlm_payload = bytes([STM_TO_PC_HEADER]) + struct.pack(TLM_FORMAT, 180, 80, 950, 850)
    tlm_packet = tlm_payload + bytes([sum(tlm_payload) & 0xFF])
    bad_cs_packet = tlm_payload + bytes([(tlm_packet[-1] + 1) & 0xFF])
    fake_ser.rx_chunks = [b"\xFF\x00" + bad_cs_packet[:4], bad_cs_packet[4:] + tlm_packet[:5], tlm_packet[5:]]

    comm.running = True
    t = threading.Thread(target=comm._rx_worker, daemon=True)
    t.start()
    deadline = time.monotonic() + 1.0
    while fake_ser.rx_chunks and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    comm.close()
    t.join(timeout=1.0)

    assert comm.distance == 180
    assert comm.strength == 80
    assert abs(comm.pan_angle - 5.0) < 1e-3
    assert abs(comm.tilt_angle - (-5.0)) < 1e-3

