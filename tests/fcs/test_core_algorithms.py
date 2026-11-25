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


def test_uart_communication_rx_and_tx():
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


def test_dob_type1_physics_and_balloon_profile_json():
    """DOB'un gecikmeli bozucuyu telafi ettigini, dt degisince bozulmadigini ve slew'dan etkilenmedigini dogrular."""
    import json
    from pathlib import Path
    from turret_fcs.dob import DisturbanceObserver
    from turret_fcs.fcs_manager import FCSManager

    # 1. balloon_profile.json gecerli JSON olmali
    profile_path = Path(__file__).resolve().parents[2] / "webots" / "balloon_profile.json"
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    assert "active_profile" in data and len(data["profiles"]) >= 9

    # 2. DOB ilk karede sifir donmeli (derivative kick yok)
    dob = DisturbanceObserver(
        enabled=True, gain=1.0, tau_s=0.10, max_speed_deg_s=20.0,
        delay_frames=1, deadband_low_deg_s=0.0, deadband_high_deg_s=0.1,
    )
    assert dob.update(10.0, -5.0, 1.0, -0.5, dt=0.033) == (0.0, 0.0)

    # 3. Sabit hedefte taret +1.0 deg hareket edip hatayi 10.0 -> 9.0 deg dusururse bozucu 0.0 olmali
    comp_p, comp_t = dob.update(9.0, -4.5, 0.9, -0.45, dt=0.033)
    assert comp_p == pytest.approx(0.0, abs=1e-6)
    assert comp_t == pytest.approx(0.0, abs=1e-6)

    # 4. Hareketli bozucu (+6 deg/s) anlamli pozitif kompanzasyon uretmeli ve dt degisiminde tutarli olmali
    dob_vel = DisturbanceObserver(
        enabled=True, gain=0.8, tau_s=0.10, max_speed_deg_s=20.0,
        delay_frames=2, deadband_low_deg_s=1.0, deadband_high_deg_s=2.0,
    )
    dob_vel.estimate(0.0, 0.0, dt=0.033)
    dob_vel.record_applied(0.33, 0.0, dt=0.033)  # 10 deg/s
    dob_vel.estimate(0.0, 0.0, dt=0.033)
    dob_vel.record_applied(0.66, 0.0, dt=0.066)  # ayni 10 deg/s ama farkli dt
    cp_track, _ = dob_vel.estimate(0.20, 0.0, dt=0.033)  # err degisimi +6 deg/s + 10 deg/s
    assert cp_track > 0.0

    # 5. 3-kare gecikme hizalamasi ve yumusak hiz olu bolgesi testi
    dob3 = DisturbanceObserver(
        enabled=True, gain=0.5, tau_s=0.20, max_speed_deg_s=15.0,
        delay_frames=3, deadband_low_deg_s=3.0, deadband_high_deg_s=6.0,
    )
    dob3.update(0.0, 0.0, 0.0, 0.0, dt=0.032)
    cp, ct = dob3.update(0.05, -0.05, 0.0, 0.0, dt=0.032)
    assert cp == 0.0 and ct == 0.0

    # 6. FCSManager entegrasyonu: sabit hedefte 3-kare gecikmeli kapali cevrimde slew rampasi DOB'da sahte bozucu uretmemeli
    from collections import deque

    fcs = FCSManager(control_mode="P")
    fcs.dob.enabled = True
    turret_hist = deque([0.0] * fcs.dob.delay_frames, maxlen=fcs.dob.delay_frames)
    for slew in (0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0):
        cam_tilt_deg = -turret_hist[0]
        by = 360.0 - float(np.tan(np.radians(cam_tilt_deg))) * 1411.0
        fcs.update(
            [630, int(round(by)) - 10, 650, int(round(by)) + 10],
            640, 360, 1411.0, 1411.0, 0.033,
            is_firing=True, dist_cm=250, slew_factor=slew,
        )
        turret_hist.append(fcs.turret_tilt_deg)
    assert abs(fcs.dob.d_hat_tilt) < fcs.dob.deadband_low_deg_s

    fcs.dob.enabled = False
    dp_no_dob, _ = fcs.update([700, 350, 720, 370], 640, 360, 1411.0, 1411.0, 0.033, dist_cm=250)
    assert fcs.p_controller.cmd_hist_pan_1 == pytest.approx(dp_no_dob)
