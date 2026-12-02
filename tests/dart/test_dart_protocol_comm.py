"""Dart Kategori 1: Config SSOT, Ikili Protokol & UART Haberlesme Testleri."""
import struct
from unittest.mock import patch

from turret_dart.camera_thread import CameraThread
from turret_dart.config import CONFIG
from turret_dart.dart_comm import FCSCommunicator
from turret_dart.protocol import (
    ANGLE_OFFSET_DEG,
    ANGLE_SCALE,
    CMD_FORMAT,
    CMD_FRAME_LEN,
    FLAG_SMOOTH,
    LUNA_FRAME_LEN,
    LUNA_HEADER,
    PC_TO_STM_HEADER,
    STATE_ESTOP,
    STATE_FIRING,
    STATE_LOCKED,
    STATE_MASK,
    STATE_TRACKING,
    STM_TO_PC_HEADER,
    TLM_FORMAT,
    TLM_FRAME_LEN,
)


def test_dart_config_ssot_and_protocol():
    cam = CONFIG.camera
    assert cam.width == 1280
    assert cam.height == 720
    assert cam.fps == 30
    assert abs(cam.fx - cam.fy) / cam.fx < 0.01

    hw = CONFIG.hardware
    assert hw.pan_min_deg < hw.pan_center_deg < hw.pan_max_deg
    assert hw.tilt_min_deg < hw.tilt_center_deg < hw.tilt_max_deg

    b = CONFIG.board
    assert b.board_diameter_m == 0.380
    assert b.board_radius_m == 0.190
    assert 0 < b.bullseye_radius_m < b.outer_bull_radius_m < b.triple_ring_radius_m < b.double_ring_radius_m < b.board_radius_m
    assert 0 not in b.target_classes  # Insan (COCO class 0) asla hedef sinifi olmamali
    assert CONFIG.hardware.manual_port is None

    # turret_dart.protocol ikili protokol sabitleri ve paket cerceve boyutlari
    assert PC_TO_STM_HEADER == 0xAA
    assert STM_TO_PC_HEADER == 0x55
    assert LUNA_HEADER == 0x59
    assert CMD_FRAME_LEN == 8
    assert TLM_FRAME_LEN == 10
    assert LUNA_FRAME_LEN == 9
    assert struct.calcsize(CMD_FORMAT) + 1 == CMD_FRAME_LEN
    assert struct.calcsize(TLM_FORMAT) + 2 == TLM_FRAME_LEN
    assert ANGLE_SCALE == 10.0
    assert ANGLE_OFFSET_DEG == 90.0
    assert (STATE_TRACKING, STATE_LOCKED, STATE_FIRING, STATE_ESTOP) == (0, 1, 2, 3)
    assert STATE_MASK == 0x0F
    assert FLAG_SMOOTH == 0x10


def test_dart_comm_serialization_and_residue_reset():
    class FakeSerial:
        def __init__(self, rx_chunks=None):
            self.is_open = True
            self.written = bytearray()
            self.rx_chunks = list(rx_chunks or [])

        @property
        def in_waiting(self):
            return len(self.rx_chunks[0]) if self.rx_chunks else 0

        def read(self, n):
            return self.rx_chunks.pop(0) if self.rx_chunks else b""

        def write(self, data):
            self.written.extend(data)
            return len(data)

        def close(self):
            self.is_open = False

    comm = FCSCommunicator(port=None)
    fake_ser = FakeSerial()
    comm.ser = fake_ser
    assert comm.send_command(2.5, -1.5, speed_pwm=200, state=STATE_LOCKED) is True
    pkt = bytes(fake_ser.written)
    assert len(pkt) == CMD_FRAME_LEN
    assert (sum(pkt[:-1]) & 0xFF) == pkt[-1]
    assert struct.unpack(CMD_FORMAT, pkt[:-1]) == (PC_TO_STM_HEADER, 25, -15, 200, STATE_LOCKED)

    comm._accum_pan = 0.07
    comm._accum_tilt = -0.06
    comm.send_command(0.0, 0.0)
    assert comm._accum_pan == 0.0
    assert comm._accum_tilt == 0.0
    comm.close()

    # Cift backend kamera tespiti ve 4 katmanli COM tarama sozlesmesi (mocklu donanim)
    with patch.object(CameraThread, "_list_msmf_devices", return_value=["USB Camera", "IR Camera", "Logitech C270"]), \
         patch.object(CameraThread, "_list_dshow_devices", return_value=["HD Pro C270", "USB Camera"]):
        msmf_idx, msmf_name = CameraThread.detect_camera(backend="msmf")
        dshow_idx, dshow_name = CameraThread.detect_camera(backend="dshow")
    assert (msmf_idx, msmf_name) == (2, "Logitech C270")
    assert (dshow_idx, dshow_name) == (0, "HD Pro C270")


def test_dart_comm_rx_worker_timeouts_and_auto_port_reconnect(monkeypatch):
    """Dart _rx_worker ayrıştırma, bayat telemetri timeout, NaN/hata kopma ve COM degisiminde reconnect dogrular."""
    import threading
    import time
    from types import SimpleNamespace
    import serial
    import serial.tools.list_ports

    class _FakeSer:
        def __init__(self, rx_chunks=None, fail_write=False):
            self.is_open = True
            self.rx_chunks = list(rx_chunks or [])
            self.written = bytearray()
            self.fail_write = fail_write

        @property
        def in_waiting(self):
            return len(self.rx_chunks[0]) if self.rx_chunks else 0

        def read(self, n):
            return self.rx_chunks.pop(0) if self.rx_chunks else b""

        def write(self, data):
            if self.fail_write:
                raise OSError("usb unplugged")
            self.written.extend(data)
            return len(data)

        def close(self):
            self.is_open = False

    tlm_payload = bytes([STM_TO_PC_HEADER]) + struct.pack(TLM_FORMAT, 195, 950, 940, 875)
    tlm_pkt = tlm_payload + bytes([sum(tlm_payload) & 0xFF])
    bad_pkt = tlm_payload + bytes([(tlm_pkt[-1] + 1) & 0xFF])

    comm = FCSCommunicator(port=None, stale_timeout=0.3, reconnect_interval=0.0)
    comm._explicit_port = None
    fake_ser = _FakeSer(rx_chunks=[b"\x00\xFF" + bad_pkt, tlm_pkt[:4], tlm_pkt[4:]])
    comm.ser = fake_ser

    comm.running = True
    th = threading.Thread(target=comm._rx_worker, daemon=True)
    th.start()
    deadline = time.monotonic() + 1.0
    while fake_ser.rx_chunks and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    comm.close()
    th.join(timeout=1.0)

    assert comm.distance == 195
    assert comm.strength == 950
    assert abs(comm.pan_angle - 4.0) < 1e-3
    assert abs(comm.tilt_angle - (-2.5)) < 1e-3

    # Timeout sonrasi get_luna_data / get_servo_angles / is_connected guvenli donmeli
    comm.ser = _FakeSer()
    comm.last_rx_time = time.monotonic() - 1.0
    assert comm.is_connected() is False
    assert comm.is_luna_online is False
    assert comm.get_luna_data() == (0, 0)
    assert comm.get_servo_angles() == (None, None)

    # NaN sanitizasyon + write hatasinda False
    assert comm.send_command(float("nan"), float("inf"), speed_pwm=float("inf"), state=STATE_TRACKING) is True
    assert struct.unpack(CMD_FORMAT, bytes(comm.ser.written[:-1])) == (PC_TO_STM_HEADER, 0, 0, 0, STATE_TRACKING)
    comm.ser.fail_write = True
    assert comm.send_command(1.0, 0.0) is False
    assert comm.ser is None

    # port=None ile COM4 acildiktan sonra USB port COM8'e tasinirsa reconnect bulmali
    monkeypatch.setattr(
        serial.tools.list_ports,
        "comports",
        lambda: [SimpleNamespace(device="COM4", description="STLink Virtual COM", hwid="VID:0483", vid=0x0483)],
    )
    monkeypatch.setattr(serial, "Serial", lambda p, *a, **kw: _FakeSer())
    assert comm._connect() is True
    assert comm.port == "COM4"

    comm.ser = None
    monkeypatch.setattr(
        serial.tools.list_ports,
        "comports",
        lambda: [SimpleNamespace(device="COM8", description="STLink Virtual COM", hwid="VID:0483", vid=0x0483)],
    )
    assert comm._connect() is True
    assert comm.port == "COM8"
