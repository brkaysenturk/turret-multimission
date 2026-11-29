"""Hedef secici histerezisi, UART paket iletisimi ve simulasyon algoritmalari konsolide testleri."""
import struct
import threading

import numpy as np
import pytest

from turret_fcs.fcs_comm import FCSCommunicator
from turret_fcs.protocol import ANGLE_SCALE, STM_TO_PC_HEADER, TLM_FORMAT
from turret_fcs.rl.turret_env import TurretEnv
from turret_fcs.target_selector import TargetSelector


class _Tensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self.value)


class _Box:
    def __init__(self, coords, conf=0.9, track_id=1):
        self.xyxy = [_Tensor(coords)]
        self.conf = [_Tensor(conf)]
        self.id = [_Tensor(track_id)] if track_id is not None else None


def _packet(distance_cm, strength, pan_deg, tilt_deg):
    p = int(pan_deg * ANGLE_SCALE)
    t = int(tilt_deg * ANGLE_SCALE)
    payload = struct.pack(TLM_FORMAT, distance_cm, strength, p, t)
    payload = bytes([STM_TO_PC_HEADER]) + payload
    checksum = sum(payload) & 0xFF
    return payload + bytes([checksum])


def test_target_selector_tracking_and_spatial_gating():
    """TargetSelector kisa sureli hedef kaybi histerezisi, mekansal kapi ve guven agirlikli secimi dogrular."""
    # 1. Histerezis ve kisa sureli kayip toleransi
    sel = TargetSelector(
        min_conf=0.28, track_min_conf=0.16, max_lost_frames=3, spatial_gate_px=250, acquisition_frames=1
    )
    first = sel.select_best_target([_Box([600, 340, 640, 380], track_id=1)], 640, 360)
    assert first == (600, 340, 640, 380)
    assert sel.min_conf == 0.16

    # 1 kare kayip: hala takip modunda kalmali
    sel.select_best_target([], 640, 360)
    assert sel.is_tracking is True
    assert sel.min_conf == 0.16

    # 4 kare kayip: arama moduna geri donmeli
    for _ in range(4):
        sel.select_best_target([], 640, 360)
    assert sel.is_tracking is False
    assert sel.min_conf == 0.28

    # 2. Mekansal kapilama: ayni ID uzakta, yeni ID son konumun yaninda ise mekansal aday secilmeli
    sel.select_best_target([_Box([600, 340, 640, 380], track_id=1)], 640, 360)
    chosen = sel.select_best_target(
        [
            _Box([980, 340, 1020, 380], track_id=1),
            _Box([610, 342, 650, 382], track_id=2),
        ],
        640,
        360,
    )
    assert chosen == (610, 342, 650, 382)
    assert sel.locked_track_id == 2

    # 3. Guven agirlikli secim: merkeze cok az daha yakin ama dusuk guvenli (0.30) sahte kutu yerine
    #    hemen yanindaki yuksek guvenli (0.95) gercek hedef secilmeli
    sel_conf = TargetSelector(min_conf=0.28, acquisition_frames=1)
    best_conf = sel_conf.select_best_target(
        [
            _Box([720, 340, 760, 380], conf=0.30, track_id=10),  # dx = 100 px, score = 10000 / 0.30 = 33333
            _Box([735, 340, 775, 380], conf=0.95, track_id=11),  # dx = 115 px, score = 13225 / 0.95 = 13921
        ],
        640,
        360,
    )
    assert best_conf == (735, 340, 775, 380)
    assert sel_conf.locked_track_id == 11

    # 4. 4:3 cozunurlukte en-boy orani piksel geometrisinden hesaplanmali (sx/sy carpiltmamali)
    sel_ar = TargetSelector(min_conf=0.28, min_aspect_ratio=0.75, max_aspect_ratio=1.35, acquisition_frames=1)
    # 640x480 goruntude 80x80 kare kutu (gercek en-boy = 1.0); eski kodda sx=0.5, sy=0.667 -> 1.333'e yaklasirdi
    # 76x90 kutu (gercek AR=0.844 -> gecerli; sx/sy carpmasi ile 152/135=1.126 veya 90x76 -> AR=1.18 ama sx/sy=1.57 reddedilirdi!)
    box_ar = sel_ar.select_best_target([_Box([275, 202, 365, 278], conf=0.90, track_id=3)], 320, 240)
    assert box_ar == (275, 202, 365, 278)

    # 5. Varsayilan 2-kare onay kapisi: tek karelik sahte tespit reddedilmeli, 2 tutarli kare onaylanmali (track_id None -> ID gecisi dahil)
    sel_acq = TargetSelector()
    assert sel_acq.acquisition_frames == 2
    assert sel_acq.select_best_target([_Box([600, 340, 640, 380], conf=0.85, track_id=None)], 640, 360) is None
    confirmed = sel_acq.select_best_target([_Box([602, 341, 642, 381], conf=0.88, track_id=7)], 640, 360)
    assert confirmed == (602, 341, 642, 381)
    assert sel_acq.locked_track_id == 7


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
    from types import SimpleNamespace
    from turret_fcs import fcs_comm as fcs_comm_mod

    fake_ports = [SimpleNamespace(device="COM3", description="STMicroelectronics STLink", hwid="VID:PID=0483:374B")]
    if fcs_comm_mod.serial is not None:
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


def test_turret_env_backlash_does_not_eat_deadband():
    """Simulasyon ortaminda backlash tam genisligini, sifir baslangic turevini ve aci sinirini dogrular."""
    env = TurretEnv(enable_randomization=False, backlash_deg=1.20)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    # Ilk sifirlama aninda kuyruktaki d_err bilesenleri 0.0 olmali (turev sicramasi yok)
    assert obs[2] == pytest.approx(0.0, abs=1e-6)
    assert obs[3] == pytest.approx(0.0, abs=1e-6)

    # Merkezlenmis play operatoru: toplam bosluk tam 1.20 deg (yarim bant 0.60 deg)
    assert env._apply_backlash(0.55, 0.0) == pytest.approx(0.0)
    fwd = env._apply_backlash(2.00, 0.0)
    assert fwd == pytest.approx(1.40)  # 2.00 - 0.60
    assert env._apply_backlash(0.85, fwd) == pytest.approx(1.40)  # 1.20 deg ters bosluk icinde sabit
    assert env._apply_backlash(0.20, fwd) == pytest.approx(0.80)  # 0.20 + 0.60 -> tam cikis

    env.cmd_pan_deg = 0.0
    env.servo_lag_pan_deg = 0.0
    env.backlash_pan_out = 0.0
    env.turret_pan = 0.0
    env.actual_pan_step = 0.0
    env.last_action = np.zeros(2, dtype=np.float32)

    # Yarim backlash (0.60 deg) asilana kadar cikis sabit kalmali
    env.step(np.array([0.4, 0.0], dtype=np.float32))
    assert env.servo_lag_pan_deg < 0.60
    assert env.turret_pan == pytest.approx(0.0)

    # Bosluk tukenince gercek donus baslamali
    for _ in range(3):
        obs_step, _, _, _, _ = env.step(np.array([1.0, 0.0], dtype=np.float32))
        assert env.observation_space.contains(obs_step)
    assert env.turret_pan > 0.0

    # >90 deg yan hedef tekilliginde (tan) hedef yanlis tarafa isinlanmamali
    env.turret_pan = -45.0
    env.target_pos_3d = np.array([2.0, 0.0, 0.5], dtype=np.float32)
    s_obs = env._get_sensor_obs()
    assert s_obs[0] == pytest.approx(1.5)


def test_kalman_vff_physics_and_balloon_profile_json():
    """Kalman VFF yumusak hiz olu bolgesini, isaret konvansiyonunu, tavan kirpmasini ve FCSManager entegrasyonunu dogrular."""
    import json
    import math
    from pathlib import Path
    from turret_fcs.velocity_ff import VelocityFeedforward
    from turret_fcs.fcs_manager import FCSManager

    # 1. balloon_profile.json gecerli JSON olmali
    profile_path = Path(__file__).resolve().parents[2] / "webots" / "balloon_profile.json"
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    assert "active_profile" in data and len(data["profiles"]) >= 9

    fx = fy = 1411.0
    dt = 0.032

    # 2. VFF kapaliyken sifir adim donmeli; olu bolge altinda da sifir kalmali
    vff = VelocityFeedforward(
        enabled=False, gain=0.85, deadband_low_deg_s=2.5, deadband_high_deg_s=6.5, max_speed_deg_s=30.0
    )
    assert vff.compute(300.0, -200.0, fx, fy, dt) == (0.0, 0.0)
    assert vff.set_enabled(True) is True

    # ~2.0 deg/s (< 2.5 deg/s) olu bolge icinde sifir kalmali
    vx_small = math.radians(2.0) * fx
    assert vff.compute(vx_small, 0.0, fx, fy, dt) == (0.0, 0.0)

    # 3. Pan/Tilt isaret konvansiyonu: +vx -> +pan, -vy (yukari) -> +tilt
    vx_fast = math.radians(10.0) * fx
    vy_up = -math.radians(10.0) * fy
    dp, dt_cmd = vff.compute(vx_fast, vy_up, fx, fy, dt)
    assert dp == pytest.approx(10.0 * 0.85 * dt, rel=1e-4)
    assert dt_cmd == pytest.approx(10.0 * 0.85 * dt, rel=1e-4)

    # 4. Maksimum hiz siniri ve dt olceklemesi
    vx_huge = math.radians(100.0) * fx
    dp_cap, _ = vff.compute(vx_huge, 0.0, fx, fy, dt)
    assert dp_cap == pytest.approx(30.0 * dt, rel=1e-4)
    assert vff.set_enabled(False) is False
    assert vff.last_vff_pan_deg_s == 0.0

    # 5. FCSManager entegrasyonu: sabit hedefte VFF acikken ve kapaliyken tutarli calismali
    fcs = FCSManager(control_mode="P")
    fcs.vff.set_enabled(True)
    for _ in range(8):
        fcs.update([630, 350, 650, 370], 640, 360, fx, fy, dt, dist_cm=250)
    assert abs(fcs.vff.last_vff_pan_deg_s) < 1e-6

    fcs.vff.set_enabled(False)
    dp_no_vff, _ = fcs.update([700, 350, 720, 370], 640, 360, fx, fy, dt, dist_cm=250)
    assert fcs.p_controller.cmd_hist_pan_1 == pytest.approx(dp_no_vff)
