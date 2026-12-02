"""FCSManager kapali-cevrim entegrasyon, cift-durum poz, devriye, RTB ve atis egim adimi testleri."""
import math

import numpy as np
import pytest

from turret_fcs.config import CONFIG
from turret_fcs.fcs_manager import FCSManager


@pytest.mark.integration
def test_fcs_lifecycle_tracking_and_lock_recovery():
    fcs = FCSManager(control_mode="P")
    assert fcs.control_mode in ("P", "RL")
    assert fcs.PAN_LIMIT_MIN < fcs.PAN_LIMIT_MAX
    assert (fcs.target_velocity[0], fcs.target_velocity[1]) == (0.0, 0.0)

    # Taret aci senkronizasyonu
    fcs.sync_turret_pose(15.5, -5.2)
    assert (fcs.turret_pan_deg, fcs.turret_tilt_deg) == pytest.approx((15.5, -5.2))

    # Tekil hedef guncelleme ve komut sinirlandirma
    pan_cmd, tilt_cmd = fcs.update(
        [620, 340, 660, 380], 640, 360, 1100.0, 1100.0, 0.033,
        is_firing=False, dist_cm=200,
    )
    assert abs(pan_cmd) <= CONFIG.control.max_output_deg
    assert abs(tilt_cmd) <= CONFIG.control.max_output_deg

    # Kararli takip ile kilitlenme (lock hysteresis)
    box = [630, 350, 650, 370]
    for _ in range(15):
        fcs.update(box, 640, 360, 1100.0, 1100.0, 0.033, is_firing=False, dist_cm=250)
    assert fcs.is_locked is True

    # Atis sirasinda kilit korunumu
    fcs.update(box, 640, 360, 1100.0, 1100.0, 0.033, is_firing=True, dist_cm=250)
    assert fcs.is_locked is True

    # Hedef kaybi ve kilidin dusmesi
    fcs.update(None, 640, 360, 1100.0, 1100.0, 0.033)
    assert fcs.frames_since_lost > 0

    for _ in range(fcs.max_lost_frames + 2):
        fcs.update(None, 640, 360, 1100.0, 1100.0, 0.033)
    assert fcs.is_locked is False


@pytest.mark.integration
def test_fcs_ballistic_slew_and_lead():
    fcs = FCSManager(control_mode="P")
    fx = fy = 1100.0
    box = [620, 340, 660, 380]

    # Balistik super-elevasyon ve slew factor etkisi
    fcs.update(box, 640, 360, fx, fy, 0.033, dist_cm=300, slew_factor=0.0)
    assert fcs.prev_applied_lead_tilt == 0.0
    _, tilt_cmd = fcs.update(box, 640, 360, fx, fy, 0.033, is_firing=True, dist_cm=300, slew_factor=0.3)
    assert fcs.prev_applied_lead_tilt > 0.0
    assert tilt_cmd > 0.0

    # Hareketli hedef (6.0 deg/s sabit dunya acisal hizi) ve Kalman onleme kestirimi
    fcs = FCSManager(control_mode="P")
    for i in range(30):
        world_pan_deg = 6.0 * 0.033 * i
        bx = 640.0 + float(np.tan(np.radians(world_pan_deg - fcs.ego_model.observed[0]))) * 1411.0
        target_box = [bx - 20, 340, bx + 20, 380]
        fcs.update(target_box, 640, 360, 1411.0, 1411.0, 0.033, dist_cm=200)

    measured_x = (target_box[0] + target_box[2]) / 2.0
    measured_y = (target_box[1] + target_box[3]) / 2.0
    expected_vx = math.radians(6.0) * 1411.0
    assert fcs.target_velocity[0] == pytest.approx(expected_vx, rel=0.12)
    assert abs(fcs.target_velocity[1]) < 5.0
    assert fcs.lead_time > 0.1
    assert fcs.pred_center[0] - measured_x > 10.0
    assert abs(fcs.pred_center[1] - measured_y) < 5.0

    # Kisa sureli (3 kare) hedef kaybinda gercek coasting komutu uretilmeli ve yeniden yakalamada hiz sicramamali
    vel_before_dropout = float(fcs.target_velocity[0])
    coast_cmds = []
    for _ in range(1, 4):
        dp_c, _ = fcs.update(None, 640, 360, 1411.0, 1411.0, 0.033, dist_cm=200)
        coast_cmds.append(dp_c)
        assert fcs.is_coasting is True
        assert fcs.patrol_status == "COASTING"
    assert any(abs(c) > 0.0 for c in coast_cmds)
    world_pan_reacq = 6.0 * 0.033 * 33
    bx_reacquired = 640.0 + float(np.tan(np.radians(world_pan_reacq - fcs.ego_model.observed[0]))) * 1411.0
    fcs.update([bx_reacquired - 20, 340, bx_reacquired + 20, 380], 640, 360, 1411.0, 1411.0, 0.033, dist_cm=200)
    assert fcs.is_coasting is False
    assert fcs.target_velocity[0] == pytest.approx(vel_before_dropout, rel=0.08)

    # Mekanik sinirda _integrate_command kirpilmis adimi dondurmeli
    fcs.sync_turret_pose(fcs.PAN_LIMIT_MAX - 0.25, 0.0, force=True)
    p_app, _ = fcs._integrate_command(1.20, 0.0)
    assert p_app == pytest.approx(0.25, abs=1e-6)
    assert fcs.last_cmd_pan == pytest.approx(0.25, abs=1e-6)


@pytest.mark.integration
def test_dual_state_pose_architecture():
    """Cift Durum Poz Mimarisi (Commanded Pose vs Sensed HW Pose) dogrulamasi."""
    fcs = FCSManager(control_mode="P")

    # 1. Ilk acilista senkronizasyon (Initial Sync)
    fcs.sync_turret_pose(10.0, 5.0)
    assert fcs.turret_pan_deg == pytest.approx(10.0)
    assert fcs.turret_tilt_deg == pytest.approx(5.0)
    assert fcs.hw_pan_deg == pytest.approx(10.0)
    assert fcs.hw_tilt_deg == pytest.approx(5.0)
    assert not fcs.is_stalled

    # 2. Komut uygulandiginda komut pozisyonu ilerler
    fcs._integrate_command(1.5, 0.5)
    assert fcs.turret_pan_deg == pytest.approx(11.5)
    assert fcs.turret_tilt_deg == pytest.approx(5.5)

    # 3. Gecikmeli donanim telemetrisi komut pozisyonunu ezmez
    fcs.sync_turret_pose(10.2, 5.1)
    assert fcs.hw_pan_deg == pytest.approx(10.2)
    assert fcs.hw_tilt_deg == pytest.approx(5.1)
    # turret_pan_deg komut edilen 11.5'te kalir (ezilmez!)
    assert fcs.turret_pan_deg == pytest.approx(11.5)
    assert fcs.tracking_lag_deg == pytest.approx(np.hypot(1.3, 0.4), abs=1e-3)
    assert not fcs.is_stalled

    # 4. Asiri farkta (> 8.0 deg) Stall korumasi devreye girer
    fcs.sync_turret_pose(0.0, 0.0)
    assert fcs.tracking_lag_deg > 8.0
    assert fcs.is_stalled

    # 5. force=True ile zorunlu donanim senkronizasyonu
    fcs.sync_turret_pose(0.0, 0.0, force=True)
    assert fcs.turret_pan_deg == pytest.approx(0.0)
    assert fcs.turret_tilt_deg == pytest.approx(0.0)
    assert not fcs.is_stalled


@pytest.mark.integration
def test_patrol_continuous_return_dt_slew_and_transient_immunity():
    """Devriye modunda kesintisiz merkeze donus, dt-olcekli slew ve sahte tespit bagisikligini dogrular."""
    fcs = FCSManager(control_mode="P", patrol_enabled=True)
    fcs.sync_turret_pose(12.0, -4.0, force=True)

    # 1. 1.5s HOLDING sonrasi RETURNING asamasinda her karede 0.0 olmadan kesintisiz adim uretilmeli
    for _ in range(46):
        fcs.update(None, 640, 360, 1100.0, 1100.0, 1.0 / 30.0)
    assert fcs.patrol.state == "RETURNING"

    steps_pan = []
    for _ in range(6):
        dp, _ = fcs.update(None, 640, 360, 1100.0, 1100.0, 1.0 / 30.0)
        steps_pan.append(dp)
    assert all(dp < -0.5 for dp in steps_pan), "RETURNING adimlari dur-kalk (0.0) yapmadan kesintisiz olmali"

    # 2. SCANNING asamasinda kisa dt (8 ms) geldiginde adim STM32 hiz siniriyla (45 deg/s * dt) olceklenmeli
    fcs.patrol.state = "SCANNING"
    fcs.patrol.scan_time = 2.0
    dp_short, dt_short, _ = fcs.patrol.update(0.008, current_pan=0.0, current_tilt=0.0)
    expected_limit = 1.5 * (0.008 / CONFIG.rl.nominal_dt_s)
    expected_tilt_limit = CONFIG.actuator.max_step_tilt_deg * (0.008 / CONFIG.rl.nominal_dt_s)
    assert abs(dp_short) == pytest.approx(expected_limit, rel=1e-3)
    assert abs(dt_short) <= expected_tilt_limit + 1e-6

    # Nominal 30 FPS'te patrol tilt adimi donanim siniri olan max_step_tilt_deg (0.75 deg) ile sinirlanmali
    fcs.patrol.scan_time = 2.0
    _, dt_nom, _ = fcs.patrol.update(CONFIG.rl.nominal_dt_s, current_pan=0.0, current_tilt=-10.0)
    assert abs(dt_nom) == pytest.approx(CONFIG.actuator.max_step_tilt_deg, abs=1e-6)

    # 3. SCANNING sirasinda 1-2 karelik gecici (sahte) tespit taramayi WAITING (1.5s donma) durumuna dusurmemeli
    saved_scan_time = fcs.patrol.scan_time
    box = [630, 350, 650, 370]
    fcs.update(box, 640, 360, 1100.0, 1100.0, 1.0 / 30.0, dist_cm=200)
    fcs.update(box, 640, 360, 1100.0, 1100.0, 1.0 / 30.0, dist_cm=200)
    assert fcs.patrol.state == "SCANNING"
    assert fcs.patrol.scan_time == pytest.approx(saved_scan_time)

    # Sahte tespit kayboldugunda 1.5s HOLDING'e girmeden dogrudan FIGURE-8 SCAN devam etmeli
    fcs.update(None, 640, 360, 1100.0, 1100.0, 1.0 / 30.0)
    assert fcs.patrol.state == "SCANNING"
    assert "FIGURE-8 SCAN" in fcs.patrol_status

    # 4. Gercek hedef (3+ ardisik kare) yakalandiginda ise devriye WAITING durumuna sifirlanmali
    for _ in range(3):
        fcs.update(box, 640, 360, 1100.0, 1100.0, 1.0 / 30.0, dist_cm=200)
    assert fcs.patrol.state == "WAITING"


@pytest.mark.integration
def test_post_shot_return_to_center():
    """Balon atisi sonrasi hedef kaybolunca (0, 0) merkeze donusu ve diger senaryolari dogrular."""
    dt = 1.0 / 30.0
    box = [630, 350, 650, 370]

    # 1. FIRING/RECOVER sonrasi hedef kaybi -> (0, 0) merkeze donus (dongude fire_phase=None iken yeniden kurulmamali)
    fcs = FCSManager(control_mode="P", patrol_enabled=False)
    fcs.sync_turret_pose(12.0, 6.0, force=True)
    fcs.update(box, 640, 360, 1100.0, 1100.0, dt, is_firing=True, dist_cm=200, fire_phase="FIRING")
    fcs.update(box, 640, 360, 1100.0, 1100.0, dt, is_firing=True, dist_cm=200, fire_phase="RECOVER")

    saw_rtb = False
    for _ in range(90):
        fcs.update(None, 640, 360, 1100.0, 1100.0, dt, is_firing=False, dist_cm=200, fire_phase=None)
        if fcs.is_returning_to_center:
            saw_rtb = True
    assert saw_rtb is True
    assert fcs.is_returning_to_center is False
    assert fcs.turret_pan_deg == pytest.approx(0.0, abs=1e-6)
    assert fcs.turret_tilt_deg == pytest.approx(0.0, abs=1e-6)

    # Varistan sonra ek bos karelerde RTB tekrar tetiklenmemeli
    for _ in range(5):
        fcs.update(None, 640, 360, 1100.0, 1100.0, dt, is_firing=False, dist_cm=200, fire_phase=None)
    assert fcs.is_returning_to_center is False
    assert fcs.turret_pan_deg == pytest.approx(0.0, abs=1e-6)
    assert fcs.turret_tilt_deg == pytest.approx(0.0, abs=1e-6)

    # 2. Iska atis: hedef EVAL sonrasinda gorunur kalmaya devam ederse RTB silinmeli
    fcs_miss = FCSManager(control_mode="P", patrol_enabled=False)
    fcs_miss.sync_turret_pose(10.0, 4.0, force=True)
    fcs_miss.update(box, 640, 360, 1100.0, 1100.0, dt, is_firing=True, dist_cm=200, fire_phase="FIRING")
    fcs_miss.update(box, 640, 360, 1100.0, 1100.0, dt, is_firing=False, dist_cm=200, fire_phase="EVAL")
    fcs_miss.update(box, 640, 360, 1100.0, 1100.0, dt, is_firing=False, dist_cm=200, fire_phase=None)
    for _ in range(fcs_miss.max_lost_frames + 3):
        fcs_miss.update(None, 640, 360, 1100.0, 1100.0, dt, is_firing=False, dist_cm=200)
    assert fcs_miss.is_returning_to_center is False
    assert fcs_miss.turret_pan_deg != pytest.approx(0.0, abs=1.0)

    # 3. Atis oncesi SPINUP iptali RTB kurmamali
    fcs_abort = FCSManager(control_mode="P", patrol_enabled=False)
    fcs_abort.sync_turret_pose(10.0, 4.0, force=True)
    fcs_abort.update(box, 640, 360, 1100.0, 1100.0, dt, is_firing=True, dist_cm=200, fire_phase="SPINUP")
    for _ in range(fcs_abort.max_lost_frames + 3):
        fcs_abort.update(None, 640, 360, 1100.0, 1100.0, dt, is_firing=False, dist_cm=200)
    assert fcs_abort.is_returning_to_center is False

    # 4. Merkeze donerken yeni hedef cikarsa RTB iptal edilip hemen takibe gecilmeli
    fcs_reacq = FCSManager(control_mode="P", patrol_enabled=False)
    fcs_reacq.sync_turret_pose(12.0, 6.0, force=True)
    fcs_reacq.update(box, 640, 360, 1100.0, 1100.0, dt, is_firing=True, dist_cm=200, fire_phase="FIRING")
    for _ in range(fcs_reacq.max_lost_frames + 3):
        fcs_reacq.update(None, 640, 360, 1100.0, 1100.0, dt, is_firing=False, dist_cm=200)
    assert fcs_reacq.is_returning_to_center is True
    fcs_reacq.update(box, 640, 360, 1100.0, 1100.0, dt, is_firing=False, dist_cm=200)
    assert fcs_reacq.is_returning_to_center is False


@pytest.mark.integration
def test_fcs_manager_allows_150_tilt_step_only_during_firing_ramp():
    dt = CONFIG.rl.nominal_dt_s

    # 1. P modu: ivme rampasi acildiktan sonra takipte (slew_factor=0.0) 0.75 deg sinirina takilir,
    #    atis rampasinda (slew_factor>0.0) ise 1.50 deg/kare tavanina kadar cikabilir.
    fcs_track = FCSManager(control_mode="P")
    track_steps = []
    for _ in range(6):
        _, t_cmd = fcs_track._select_control_command(
            bx=640.0, by=100.0, center_x=640.0, center_y=360.0,
            fx=1400.0, fy=1400.0, pan_deg=0.0, tilt_deg=20.0,
            d_m=2.0, dt=dt, slew_factor=0.0,
        )
        track_steps.append(t_cmd)
    assert math.isclose(max(track_steps), 0.75, abs_tol=1e-4)

    fcs_fire = FCSManager(control_mode="P")
    fcs_fire.gravity_comp_deg = 12.0
    fire_steps = []
    for s in (0.2, 0.4, 0.6, 0.8, 1.0, 1.0):
        _, t_cmd = fcs_fire._select_control_command(
            bx=640.0, by=100.0, center_x=640.0, center_y=360.0,
            fx=1400.0, fy=1400.0, pan_deg=0.0, tilt_deg=15.0,
            d_m=2.0, dt=dt, slew_factor=s,
        )
        fire_steps.append(t_cmd)
    assert max(fire_steps) > 0.75
    assert max(fire_steps) <= 1.50 + 1e-6

    # 2. RL modu: normal takipte 0.75 deg tavanina uyar, atis rampasinda 1.50 deg/kare acilir
    fcs_rl = FCSManager(control_mode="RL")
    fcs_rl._init_rl()
    if fcs_rl.rl_controller is not None and fcs_rl.rl_controller.is_loaded:
        rl_track = []
        for _ in range(6):
            _, t_cmd = fcs_rl._select_control_command(
                bx=640.0, by=80.0, center_x=640.0, center_y=360.0,
                fx=1400.0, fy=1400.0, pan_deg=0.0, tilt_deg=20.0,
                d_m=2.0, dt=dt, slew_factor=0.0,
            )
            rl_track.append(t_cmd)
        assert max(abs(v) for v in rl_track) <= 0.75 + 1e-6

        fcs_rl.reset()
        fcs_rl.gravity_comp_deg = 12.0
        rl_fire = []
        for s in (0.2, 0.4, 0.6, 0.8, 1.0, 1.0):
            _, t_cmd = fcs_rl._select_control_command(
                bx=640.0, by=100.0, center_x=640.0, center_y=360.0,
                fx=1400.0, fy=1400.0, pan_deg=0.0, tilt_deg=15.0,
                d_m=2.0, dt=dt, slew_factor=s,
            )
            rl_fire.append(t_cmd)
        assert max(rl_fire) > 0.75
        assert max(rl_fire) <= 1.50 + 1e-6


@pytest.mark.integration
def test_fcs_manager_edge_branches():
    """FCSManager ego hazırlık, RTB->SCANNING, RL->P düşüş, LiDAR durumları ve sync_turret_pose dallarını doğrular."""
    dt = CONFIG.rl.nominal_dt_s

    class _T:
        def __init__(self, v):
            self._v = np.asarray(v)

        def cpu(self):
            return self

        def numpy(self):
            return self._v

    # 1. select_best_target -> _ego_prepared uretimi ve update() ile tuketimi + RTB -> SCANNING gecisi
    fcs = FCSManager(control_mode="P", patrol_enabled=True)
    box_obj = type(
        "_B",
        (),
        {
            "xyxy": [_T([620.0, 340.0, 660.0, 380.0])],
            "conf": [_T(0.92)],
            "id": [_T(1)],
        },
    )()
    fcs.selector.acquisition_frames = 1
    chosen = fcs.select_best_target([box_obj], 640, 360, dt=dt, allowed_class_ids=None)
    assert chosen == (620.0, 340.0, 660.0, 380.0)
    assert fcs._ego_prepared is True
    fcs.update(chosen, 640, 360, 1411.0, 1411.0, dt, dist_cm=200)
    assert fcs._ego_prepared is False

    # Devriye acikken RTB tamamlandiginda SCANNING'e gecmeli
    fcs.is_returning_to_center = True
    fcs.sync_turret_pose(0.01, -0.01, force=True)
    fcs._step_return_to_center(dt)
    assert fcs.is_returning_to_center is False
    assert fcs.patrol.state == "SCANNING"

    # 2. RL modu yuklenemediginde PController yedeğine düşmeli (sıfır değil!)
    fcs_fb = FCSManager(control_mode="RL")
    fcs_fb.rl_controller = type("UnloadedRL", (), {"is_loaded": False})()
    dp_fb, _ = fcs_fb._select_control_command(
        bx=760.0, by=360.0, center_x=640.0, center_y=360.0,
        fx=1411.0, fy=1411.0, pan_deg=4.8, tilt_deg=0.0, d_m=2.0, dt=dt, slew_factor=0.0,
    )
    assert dp_fb > 0.0

    # 3. _update_lidar_range invalid / out_of_range / unstable window dallari
    fcs_lr = FCSManager(control_mode="P")
    fcs_lr._update_lidar_range(0, False, (40, 40), 1411.0, 1411.0, box_center=(640, 360), frame_center=(640, 360))
    assert fcs_lr.range_status == "invalid" and fcs_lr.range_valid is False

    fcs_lr._update_lidar_range(5000, False, (40, 40), 1411.0, 1411.0, box_center=(640, 360), frame_center=(640, 360))
    assert fcs_lr.range_status == "out_of_range" and fcs_lr.range_valid is False

    # Tek okuma stability_window'u doldurmadigi icin valid=True ama stable=False olur
    fcs_lr._update_lidar_range(200, False, (40, 40), 1411.0, 1411.0, box_center=(640, 360), frame_center=(640, 360))
    assert fcs_lr.range_valid is True and fcs_lr.range_stable is False and fcs_lr.range_status == "valid"

    # 4. sync_turret_pose(None, None) no-op ve duragan halde -0.15*err kayma telafisi
    fcs_sync = FCSManager(control_mode="P")
    fcs_sync.sync_turret_pose(10.0, 2.0, force=True)
    fcs_sync.sync_turret_pose(None, None)
    assert fcs_sync.hw_pan_deg == pytest.approx(10.0)
    fcs_sync.last_cmd_pan = 0.0
    fcs_sync.last_cmd_tilt = 0.0
    fcs_sync.sync_turret_pose(8.0, 2.0)  # err_p = 2.0 -> turret_pan_deg -= 0.30
    assert fcs_sync.turret_pan_deg == pytest.approx(9.7, abs=1e-6)
