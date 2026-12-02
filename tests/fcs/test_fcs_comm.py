"""FCS UART paket iletisimi ve kalinti (residue) akumuasyon birim testleri."""
import struct
import threading
from types import SimpleNamespace

import pytest

from turret_fcs import fcs_comm as fcs_comm_mod
from turret_fcs.fcs_comm import FCSCommunicator
from turret_fcs.protocol import ANGLE_SCALE, STM_TO_PC_HEADER, TLM_FORMAT


def _packet(distance_cm, strength, pan_deg, tilt_deg):
    p = int(pan_deg * ANGLE_SCALE)
    t = int(tilt_deg * ANGLE_SCALE)
    payload = struct.pack(TLM_FORMAT, distance_cm, strength, p, t)
    payload = bytes([STM_TO_PC_HEADER]) + payload
    checksum = sum(payload) & 0xFF
    return payload + bytes([checksum])


def test_uart_communication_rx_and_tx(monkeypatch):
    """UART paket ayristirma (gurultu/parcalanma) ve eksen basina kalinti (residue) gonderimini dogrular."""
    # 1. RX paket cozumu ve bozuk veri ayiklama
    comm = object.__new__(FCSCommunicator)
    comm._lock = threading.Lock()
    comm._rx_buffer = bytearray()
    comm.distance = 0
    comm.strength = 0
    comm.servo_pan_deg = 0.0
    comm.servo_tilt_deg = 0.0
    comm.has_servo_telemetry = False
    comm.last_valid_time = 0.0

    pkt1 = _packet(250, 1200, 100.5, 86.8)
    pkt2 = _packet(180, 900, 85.9, 92.0)

    # Parcali ve gurultulu veri
    comm._rx_buffer.extend(b"\x00\x13" + pkt1[:5])
    comm._consume_rx_buffer()
    assert comm.has_servo_telemetry is False

    # Kalan kisim ve 2. tam paket eklendiginde son gecerli paket okunmali
    comm._rx_buffer.extend(pkt1[5:] + pkt2)
    comm._consume_rx_buffer()
    assert comm.distance == 180
    assert comm.strength == 900
    assert comm.servo_pan_deg == pytest.approx(-4.1)
    assert comm.servo_tilt_deg == pytest.approx(2.0)
    assert comm.has_servo_telemetry is True

    # 2. TX eksen basina kalinti akumulasyonu ve 8 bayt paket yapisi
    comm.reconnect_interval = 999.0
    comm.last_reconnect_attempt = 0.0
    comm.residue_pan = 0.0
    comm.residue_tilt = 0.0

    sent_payloads = []

    class _Serial:
        is_open = True

        def write(self, payload):
            sent_payloads.append(payload)

    comm.ser = _Serial()
    comm._lock = threading.Lock()

    # 0.05 derece gonderilince 0.5 kalinti birikmeli, 8 bayt paket gitmeli
    comm.send(0.05, 0.0, 0, speed_pwm=75)
    assert comm.residue_pan == pytest.approx(0.5)
    assert comm.residue_tilt == 0.0
    assert len(sent_payloads) == 1
    assert len(sent_payloads[0]) == 8
    # [header, pan_l, pan_h, tilt_l, tilt_h, speed, state, checksum]
    assert sent_payloads[0][0] == 0xAA
    assert sent_payloads[0][5] == 75
    assert sent_payloads[0][6] == 0
    assert (sum(sent_payloads[0][:7]) & 0xFF) == sent_payloads[0][7]

    # Tekrar 0.05 gonderilince 1 tam birim tamamlanip kalinti sifirlanmali
    comm.send(0.05, 0.0, 0, speed_pwm=75)
    assert comm.residue_pan == pytest.approx(0.0)
    assert comm.residue_tilt == 0.0

    # 3. Explicit port baska porta dusmemeli; bagli degilken send() senkron connect() cagirmamali ve disconnect artiklari sifirlamali
    assert fcs_comm_mod.serial is not None, "pyserial yuklu olmali; acik port testi sessizce atlanamaz"
    fake_ports = [SimpleNamespace(device="COM3", description="STMicroelectronics STLink", hwid="VID:PID=0483:374B")]
    monkeypatch.setattr(fcs_comm_mod.serial.tools.list_ports, "comports", lambda: fake_ports)
    comm_exp = object.__new__(fcs_comm_mod.FCSCommunicator)
    comm_exp._explicit_port = "COM99"
    comm_exp.port = "COM99"
    assert comm_exp._find_target_port() is None

    comm_off = object.__new__(fcs_comm_mod.FCSCommunicator)
    comm_off._lock = threading.Lock()
    comm_off._connect_lock = threading.Lock()
    comm_off.ser = None
    comm_off.last_reconnect_attempt = 0.0
    comm_off.reconnect_interval = 2.0
    comm_off._rx_buffer = bytearray(b"123")
    comm_off.residue_pan = 0.4
    comm_off.residue_tilt = -0.3
    comm_off.has_servo_telemetry = True
    called_connect = []
    monkeypatch.setattr(comm_off, "connect", lambda: called_connect.append(True))
    comm_off.send(1.0, 1.0, 0)
    assert called_connect == []
    comm_off._disconnect_port()
    assert len(comm_off._rx_buffer) == 0
    assert comm_off.residue_pan == 0.0
    assert comm_off.residue_tilt == 0.0
    assert comm_off.has_servo_telemetry is False


def test_fcs_comm_error_sanitization_timeouts_and_resync(monkeypatch):
    """NaN/Inf temizligi, int16 siniri, 3-timeout kopma, bayat telemetri ve RX taşma/resync dogrulanir."""
    import serial
    import time

    comm = object.__new__(FCSCommunicator)
    comm._lock = threading.Lock()
    comm._rx_buffer = bytearray()
    comm.distance = 180
    comm.strength = 800
    comm.servo_pan_deg = 1.5
    comm.servo_tilt_deg = -2.0
    comm.has_servo_telemetry = True
    comm.stale_timeout = 0.3
    comm.last_valid_time = time.monotonic() - 1.0
    comm.residue_pan = 0.2
    comm.residue_tilt = -0.2
    comm._tx_timeout_streak = 0

    sent_pkts = []

    class _MockSer:
        is_open = True

        def write(self, data):
            sent_pkts.append(data)

        def close(self):
            self.is_open = False

    comm.ser = _MockSer()

    # 1. Bayat telemetri timeout sonrasi guvenli varsayilanlar
    assert comm.get_luna_data() == (0, 0)
    assert comm.get_servo_angles() == (None, None)
    assert comm.is_luna_online is False

    # 2. NaN/Inf -> 0 paketlemesi ve int16 32000 kirpmasi
    comm.send(float("nan"), float("inf"), 0, speed_pwm=0)
    pan_raw, tilt_raw = struct.unpack("<hh", sent_pkts[-1][1:5])
    assert (pan_raw, tilt_raw) == (0, 0)

    comm.send(5000.0, -5000.0, 0, speed_pwm=0)
    pan_raw2, tilt_raw2 = struct.unpack("<hh", sent_pkts[-1][1:5])
    assert pan_raw2 == 32000 and tilt_raw2 == -32000

    # 3. 3 ardışık SerialTimeoutException -> _disconnect_port; SerialException -> aninda kopma
    class _TimeoutSer:
        is_open = True

        def write(self, data):
            raise serial.SerialTimeoutException("write timed out")

        def close(self):
            self.is_open = False

    comm.ser = _TimeoutSer()
    comm.send(1.0, 0.0, 0)
    assert comm.is_connected is True and comm._tx_timeout_streak == 1
    comm.send(1.0, 0.0, 0)
    assert comm.is_connected is True and comm._tx_timeout_streak == 2
    comm.send(1.0, 0.0, 0)
    assert comm.is_connected is False and comm._tx_timeout_streak == 0

    class _ErrSer:
        is_open = True

        def write(self, data):
            raise serial.SerialException("device vanished")

        def close(self):
            self.is_open = False

    comm.ser = _ErrSer()
    comm.send(1.0, 0.0, 0)
    assert comm.is_connected is False

    # 4. Checksum hatasinda paketin icindeki ikinci 0x55 basligina kayarak resync
    good_pkt = _packet(222, 1111, 93.0, 88.5)
    # Ilk bayt 0x55 ancak checksum bozuk; paketin icinde yeni STM_TO_PC_HEADER yer aliyor
    corrupted = bytearray([STM_TO_PC_HEADER, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0xFF])
    comm._rx_buffer = corrupted + good_pkt
    comm._consume_rx_buffer()
    assert comm.distance == 222
    assert comm.strength == 1111
    assert comm.servo_pan_deg == pytest.approx(3.0)
    assert comm.servo_tilt_deg == pytest.approx(-1.5)
