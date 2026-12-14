"""
================================================================================
TEST KATEGORISI 4: ANGAJMAN DURUM MAKINESI (FSM) VE BASKET MANAGER ORKESTRATORU
================================================================================
Kapsam:
- turret_basket.engagement (IDLE -> PRE_AIM -> READY -> ARMED -> FIRING -> RECOVER)
- STM32 donanim guvenligi: PRE_AIM ve READY fazlarinda STATE_TRACKING & speed_pwm=0
- turret_basket.basket_manager (otomatik PRE_AIM, erken [Y], [N] iptal geri sarmasi
  + 0.75s bekleme, menzil mandali, LiDAR kapilama ve E-Stop)
================================================================================
"""

import dataclasses
import math
from unittest.mock import patch
import numpy as np
import pytest

from turret_basket.config import CONFIG
from turret_basket.protocol import STATE_TRACKING, STATE_LOCKED, STATE_FIRING, STATE_ESTOP
from turret_basket.engagement import BasketEngagement
from turret_basket.basket_manager import BasketManager, BasketStatus
from turret_basket.yolo.cup_detector import CupDetector, CupDetection


def test_basket_engagement_fsm():
    """BasketEngagement PRE_AIM -> READY -> ARMED -> FIRING -> RECOVER durum makinesini dogrular."""
    eng = BasketEngagement(spinup_time_s=0.50, settle_time_s=0.25, firing_pulse_s=0.08, recovery_time_s=0.50)

    # 1. Baslangic: Bostayken
    step = eng.update(now=10.0, current_tilt=0.0)
    assert step.is_active is False
    assert step.phase is None
    assert step.cmd_state == STATE_TRACKING

    # 2. Otomatik PRE_AIM (t = 10.0) -> volan kapali (STATE_TRACKING)
    ok, _ = eng.begin_pre_aim(now=10.0, tilt_at_lock=5.0, fire_speed=4.5, fire_tilt=21.0, super_elevation=21.8)
    assert ok is True
    assert eng.is_active is True

    step = eng.update(now=10.10, current_tilt=10.0)
    assert step.is_active is True
    assert step.phase == "PRE_AIM"
    assert step.cmd_state == STATE_TRACKING
    assert step.step_tilt > 0.0
    assert step.is_ready is False and step.is_armed is False

    # 3. Balistik aciya ulasinca otomatik READY (volan hala kapali!)
    step = eng.update(now=10.40, current_tilt=21.8)
    assert step.is_active is True
    assert step.phase == "READY"
    assert step.cmd_state == STATE_TRACKING
    assert step.is_ready is True and step.step_tilt == 0.0 and step.step_pan == 0.0

    # 4. Operator [Y] -> ARMED (STATE_LOCKED, namlu sabit, volan devirlenme)
    ok_arm, _ = eng.arm(now=10.50)
    assert ok_arm is True
    step_arm = eng.update(now=10.75, current_tilt=21.8)
    assert step_arm.phase == "ARMED" and step_arm.cmd_state == STATE_LOCKED
    assert step_arm.is_armed is True and step_arm.step_tilt == 0.0 and step_arm.step_pan == 0.0

    # 5. Solenoid Darbe Asamasi (t = 11.02s)
    step = eng.update(now=11.02, current_tilt=21.8)
    assert step.is_active is True
    assert step.phase == "FIRING"
    assert step.cmd_state == STATE_FIRING
    assert step.just_fired is True

    step2 = eng.update(now=11.05, current_tilt=21.8)
    assert step2.just_fired is False

    # 6. Toparlama Asamasi (t = 11.20s) -> volan kapali (STATE_TRACKING)
    step = eng.update(now=11.20, current_tilt=15.0)
    assert step.is_active is True
    assert step.phase == "RECOVER"
    assert step.cmd_state == STATE_TRACKING

    # 7. Tamamlanma (t = 11.70s)
    step = eng.update(now=11.70, current_tilt=5.0)
    assert step.is_active is False
    assert step.is_finished is True
    assert eng.is_active is False

    # 8. Erken [Y] (PRE_AIM bitmeden arm): kalan super-elevasyon tamamlanmadan FIRING olmamali
    eng_early = BasketEngagement(spinup_time_s=0.50, settle_time_s=0.25, firing_pulse_s=0.08, recovery_time_s=0.50)
    eng_early.begin_pre_aim(now=10.0, tilt_at_lock=5.0, fire_speed=4.5, fire_tilt=21.0, super_elevation=22.0)
    assert eng_early.update(now=10.05, current_tilt=8.0).phase == "PRE_AIM"
    assert eng_early.arm(now=10.06)[0] is True
    st_mid = eng_early.update(now=10.60, current_tilt=15.0)
    assert st_mid.phase == "ARMED" and st_mid.cmd_state == STATE_LOCKED and st_mid.step_tilt > 0.0
    assert eng_early.update(now=10.70, current_tilt=22.0).phase == "ARMED"
    assert eng_early.update(now=10.96, current_tilt=22.0).phase == "FIRING"

    # 9. now=0.0 acik-cevrim (has_tilt_feedback=False) tam sekans
    eng_zero = BasketEngagement(spinup_time_s=0.10, settle_time_s=0.10, firing_pulse_s=0.08, recovery_time_s=0.20)
    ok_zero, _ = eng_zero.begin_pre_aim(now=0.0, tilt_at_lock=0.0, fire_speed=6.0, fire_tilt=22.0, super_elevation=22.0)
    assert ok_zero is True
    t_ol = 0.0
    for _ in range(30):
        t_ol += 0.033
        st_ol = eng_zero.update(now=t_ol, current_tilt=0.0, dt=0.033, has_tilt_feedback=False)
        if st_ol.phase == "READY":
            break
    assert eng_zero.phase == "READY"
    assert eng_zero.arm(now=t_ol)[0] is True
    assert eng_zero.update(now=t_ol + 0.12, current_tilt=0.0, dt=0.033, has_tilt_feedback=False).phase == "FIRING"
    st_rec = eng_zero.update(now=t_ol + 0.22, current_tilt=0.0, dt=0.033, has_tilt_feedback=False)
    assert st_rec.phase == "RECOVER" and st_rec.step_tilt < 0.0


def test_basket_manager_lifecycle():
    """BasketManager orkestratorunun cevrim adimini, E-Stop ve delta_z geometrisini dogrular."""
    manager = BasketManager(comm=None)
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    status = manager.step(frame=dummy_frame, dt=0.033, now=1.0)
    assert isinstance(status, BasketStatus)
    assert status.is_estop is False
    assert status.firing is False
    assert status.eng_phase == "IDLE"

    assert manager.toggle_estop() is True
    assert manager.is_estop is True
    assert manager.toggle_estop() is False
    assert manager.is_estop is False

    class MockCommTilt:
        tilt_angle = -15.0
        distance = 200.0

        def send_command(self, *args, **kwargs):
            pass

    tilt_mgr = BasketManager(comm=MockCommTilt())
    tilt_mgr.detector.detect = lambda f, *args, **kwargs: CupDetection(
        detected=True, bbox=(300, 220, 340, 260), center_px=(320, 240), confidence=0.9, err_pan_deg=0.0, err_tilt_deg=0.0
    )
    tilt_mgr.last_valid_dist_m = 2.0
    tilt_mgr.dist_m = 2.0
    captured = {}

    orig_launch = tilt_mgr.ballistics.compute_launch_parameters

    def _spy_launch(dist_m, delta_z_m=0.0, **kwargs):
        captured["horiz_dist_m"] = dist_m
        captured["delta_z_m"] = delta_z_m
        return orig_launch(dist_m, delta_z_m=delta_z_m)

    with patch.object(tilt_mgr.ballistics, "compute_launch_parameters", side_effect=_spy_launch):
        tilt_mgr.step(dummy_frame, dt=0.033, now=1.2)

    assert 1.94 <= captured["horiz_dist_m"] <= 1.98
    assert captured["horiz_dist_m"] < 2.10
    assert -0.64 <= captured["delta_z_m"] <= -0.59


def test_basket_manager_range_latch_on_lock():
    """Kilit aninda hedefin mesafesinin donduruldugunu ve gurultuden etkilenmedigini dogrular."""
    manager = BasketManager(comm=None)
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    mock_det = CupDetection(
        detected=True,
        bbox=(300, 220, 340, 260),
        center_px=(320, 240),
        confidence=0.92,
        err_pan_deg=0.1,
        err_tilt_deg=0.1,
    )
    manager.detector.detect = lambda f, *args, **kwargs: mock_det

    manager.dist_m = 1.56
    manager.last_valid_dist_m = 1.56

    for _ in range(CONFIG.cup.lock_threshold_frames):
        manager.step(dummy_frame, dt=0.033, now=1.0)

    assert manager.is_locked is True
    assert manager.locked_dist_m == 1.56

    manager.last_valid_dist_m = 1.35
    manager.step(dummy_frame, dt=0.033, now=1.033)
    assert manager.dist_m == 1.56
    assert manager.locked_dist_m == 1.56

    manager.reset()
    assert manager.is_locked is False
    assert manager.locked_dist_m is None


def test_basket_manager_auto_pre_aim_ready_arm_and_cancel():
    """Otomatik PRE_AIM -> READY, volan guvenligi, [Y] ARM ve [N] iptal geri sarmasi + cooldown akisini dogrular."""
    class DummyDetector(CupDetector):
        def __init__(self):
            super().__init__(model_path=None)
            self.mock_det = CupDetection(
                detected=True,
                bbox=(280, 200, 360, 280),
                center_px=(320, 240),
                confidence=0.90,
                err_pan_deg=0.95,
                err_tilt_deg=0.20,
            )

        def detect(self, frame, tilt_deg=0.0):
            return self.mock_det

    class RecordingComm:
        def __init__(self):
            self.tilt_angle = 0.0
            self.distance = 150.0
            self.strength = 950
            self.is_port_open = False
            self.cmds = []

        def get_servo_angles(self):
            return (0.0, self.tilt_angle)

        def get_luna_data(self):
            return (self.distance, self.strength)

        def send_command(self, d_pan, d_tilt, speed_pwm=0.0, state=STATE_TRACKING):
            self.cmds.append((float(d_pan), float(d_tilt), float(speed_pwm), int(state)))
            return True

    det = DummyDetector()
    mgr = BasketManager(comm=None, detector=det)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 1. Uzak mesafede kilit toleransi olceklemesi
    mgr.dist_m = 1.45
    mgr.last_valid_dist_m = 1.45
    mgr.step(frame, dt=0.033, now=1.0)
    assert mgr.lock_counter == 1

    mgr.dist_m = 2.30
    mgr.last_valid_dist_m = 2.30
    mgr.step(frame, dt=0.033, now=1.033)
    assert mgr.lock_counter == 0

    # 2. Hedef kaybi histerezisi
    mgr.tracker.rl.act_hist_1 = np.array([0.4, -0.3], dtype=np.float32)
    det.mock_det = CupDetection(detected=False, bbox=None, center_px=None, confidence=0.0, err_pan_deg=0.0, err_tilt_deg=0.0)
    for i in range(9):
        mgr.step(frame, dt=0.033, now=2.0 + i * 0.033)
    assert not np.allclose(mgr.tracker.rl.act_hist_1, 0.0)
    mgr.step(frame, dt=0.033, now=2.35)
    assert np.allclose(mgr.tracker.rl.act_hist_1, 0.0)

    # 3. Kilit + gecerli LiDAR -> otomatik PRE_AIM -> READY (volan KESINLIKLE kapali!)
    comm = RecordingComm()
    mgr = BasketManager(comm=comm, detector=det)
    det.mock_det = CupDetection(
        detected=True,
        bbox=(280, 200, 360, 280),
        center_px=(325, 240),
        confidence=0.92,
        err_pan_deg=0.60,
        err_tilt_deg=0.10,
    )
    comm.cmds.clear()
    t_now = 3.0
    for _ in range(mgr.MAX_LOCK_FRAMES + 20):
        t_now += 0.033
        st = mgr.step(frame, dt=0.033, now=t_now)
        if mgr.engagement.is_active and not st.is_ready:
            comm.tilt_angle = mgr.engagement.applied_super_elevation
        if st.is_ready:
            break
    assert st.eng_phase == "READY" and st.is_ready is True and st.firing is False
    assert all(c[2] == 0.0 and c[3] == STATE_TRACKING for c in comm.cmds)

    # [N] Iptal -> volan kapali, geri sarma ve 0.75s cooldown
    comm.cmds.clear()
    mgr.abort_throw(now=t_now)
    assert mgr.is_locked is False and mgr.lock_counter == 0
    assert comm.cmds[-1][2] == 0.0 and comm.cmds[-1][3] == STATE_TRACKING
    st_rec = mgr.step(frame, dt=0.033, now=t_now + 0.05)
    assert st_rec.eng_phase == "RECOVER" and st_rec.firing is False
    comm.tilt_angle = 0.0
    mgr.step(frame, dt=0.033, now=t_now + 0.25)
    assert mgr.engagement.is_active is False
    # Cooldown icinde snap-back olmamali
    for k in range(mgr.MAX_LOCK_FRAMES):
        mgr.step(frame, dt=0.033, now=t_now + 0.30 + k * 0.01)
    assert mgr.engagement.is_active is False

    # Cooldown sonrasinda yeniden kilit -> PRE_AIM -> READY -> [Y] ARM -> FIRING -> RECOVER
    t_now += 1.0
    for _ in range(mgr.MAX_LOCK_FRAMES + 20):
        t_now += 0.033
        st = mgr.step(frame, dt=0.033, now=t_now)
        if mgr.engagement.is_active and not st.is_ready:
            comm.tilt_angle = mgr.engagement.applied_super_elevation
        if st.is_ready:
            break
    assert st.eng_phase == "READY"
    assert mgr.trigger_throw(now=t_now) is True
    st_arm = mgr.step(frame, dt=0.033, now=t_now + 0.10)
    assert st_arm.eng_phase == "ARMED" and st_arm.is_armed is True and st_arm.firing is True
    assert comm.cmds[-1][2] > 0.0 and comm.cmds[-1][3] == STATE_LOCKED

    st_fire = mgr.step(frame, dt=0.033, now=t_now + 0.55)
    assert st_fire.eng_phase == "FIRING" and comm.cmds[-1][3] == STATE_FIRING
    comm.tilt_angle = 0.0
    mgr.step(frame, dt=0.033, now=t_now + 1.30)
    mgr.step(frame, dt=0.033, now=t_now + 1.34)
    assert mgr.engagement.is_active is False and mgr.is_locked is False

    # E-Stop aninda ust uste 2 paket STATE_ESTOP gonderilmeli
    comm.cmds.clear()
    assert mgr.toggle_estop() is True
    assert [c[3] for c in comm.cmds] == [STATE_ESTOP, STATE_ESTOP]


def test_basket_lidar_pan_gate_and_median():
    """Pan >= 1.15 deg iken arka plan LiDAR sicramasini reddedip merkezde 3-kare medyan aldigini dogrular."""
    class MockComm:
        def __init__(self):
            self.tilt_angle = 0.0
            self.distance = 140.0

        def send_command(self, d_pan, d_tilt, speed_pwm=0.0, state=STATE_TRACKING):
            pass

    class MutableDetector(CupDetector):
        def __init__(self):
            super().__init__(model_path=None)
            self.err_pan = 0.2

        def detect(self, frame, tilt_deg=0.0):
            return CupDetection(
                detected=True,
                bbox=(300, 220, 340, 260),
                center_px=(320, 240),
                confidence=0.90,
                err_pan_deg=self.err_pan,
                err_tilt_deg=0.0,
            )

    comm = MockComm()
    det = MutableDetector()
    mgr = BasketManager(comm=comm, detector=det)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    for raw_cm in (140.0, 280.0, 142.0):
        comm.distance = raw_cm
        mgr.step(frame, dt=0.033, now=1.0)
    assert math.isclose(mgr.dist_m, 1.52, abs_tol=1e-4)

    det.err_pan = 5.0
    comm.distance = 310.0
    mgr.step(frame, dt=0.033, now=1.1)
    assert math.isclose(mgr.dist_m, 1.52, abs_tol=1e-4)


def test_basket_manager_relocation_updates_distance():
    """1.61m'den 2.15m'ye relocation sonrasinda gercek BasketManager menzil penceresinin guncellenmesini dogrular."""
    class _RelocComm:
        tilt_angle = 0.0
        distance = 151.0  # + 0.10m cup_center_offset_m = 1.61m

        def send_command(self, *args, **kwargs):
            pass

    class _RelocDet(CupDetector):
        def __init__(self):
            super().__init__(model_path=None)

        def detect(self, frame, tilt_deg=None):
            return CupDetection(
                detected=True, bbox=(280, 200, 360, 280), center_px=(320, 240), confidence=0.9, err_pan_deg=0.1, err_tilt_deg=0.0
            )

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    rel_comm = _RelocComm()
    rel_mgr = BasketManager(comm=rel_comm, detector=_RelocDet())
    for _ in range(3):
        rel_mgr.step(dummy_frame, dt=0.033, now=1.0)
    assert math.isclose(rel_mgr.dist_m, 1.61, abs_tol=1e-4)

    rel_comm.distance = 205.0  # + 0.10m = 2.15m
    for _ in range(3):
        rel_mgr.step(dummy_frame, dt=0.033, now=1.2)
    assert math.isclose(rel_mgr.dist_m, 2.15, abs_tol=1e-4)


def test_basket_open_loop_fsm_timeouts_and_manager_guards(monkeypatch):
    """Acik-cevrim FSM, timeout kacislari, E-Stop/backlash/PWM sinirlari, invert ve coasting izolasyonunu dogrular."""
    eng_ol = BasketEngagement()
    ok1, _ = eng_ol.begin_pre_aim(now=0.0, tilt_at_lock=0.0, fire_speed=5.2, fire_tilt=20.0, super_elevation=22.0)
    assert ok1 is True
    ok2, msg2 = eng_ol.begin_pre_aim(now=0.01, tilt_at_lock=0.0, fire_speed=5.2, fire_tilt=20.0, super_elevation=22.0)
    assert ok2 is False and "ALREADY" in msg2

    # PRE_AIM -> READY (open-loop)
    t_ol = 0.0
    for _ in range(35):
        t_ol += 0.033
        st_ol = eng_ol.update(now=t_ol, current_tilt=0.0, dt=0.033, has_tilt_feedback=False)
        if st_ol.phase == "READY":
            break
    assert st_ol.phase == "READY" and st_ol.cmd_state == STATE_TRACKING
    assert eng_ol.arm(now=t_ol)[0] is True
    st_fire = eng_ol.update(now=t_ol + eng_ol.spinup_time_s + 0.01, current_tilt=0.0, dt=0.033, has_tilt_feedback=False)
    assert st_fire.phase == "FIRING" and st_fire.just_fired is True and st_fire.cmd_state == STATE_FIRING
    st_rec = eng_ol.update(now=t_ol + eng_ol.spinup_time_s + eng_ol.firing_pulse_s + 0.05, current_tilt=0.0, dt=0.033, has_tilt_feedback=False)
    assert st_rec.phase == "RECOVER"

    # Kapali-cevrim sikisan servo timeout kacislari
    eng_to = BasketEngagement()
    eng_to.begin_pre_aim(now=0.0, tilt_at_lock=0.0, fire_speed=5.0, fire_tilt=20.0, super_elevation=25.0)
    eng_to.update(now=0.50, current_tilt=0.0, dt=0.033, has_tilt_feedback=True)
    assert eng_to.phase == "PRE_AIM"
    eng_to.update(now=eng_to.max_elevate_timeout_s + 0.05, current_tilt=0.0, dt=0.033, has_tilt_feedback=True)
    assert eng_to.phase == "READY"
    eng_to.phase = "RECOVER"
    eng_to.phase_start_time = 10.0
    st_rec_to = eng_to.update(
        now=10.0 + eng_to.max_recover_timeout_s + 0.05, current_tilt=15.0, dt=0.033, has_tilt_feedback=True
    )
    assert st_rec_to.is_finished is True

    # BasketManager PWM clamp, E-Stop trigger reddi, backlash pre-comp, invert ve coasting izolasyonu
    sent = []

    class _CmdComm:
        tilt_angle = 0.0
        distance = 145.0
        strength = 900

        def get_servo_angles(self):
            return (0.0, self.tilt_angle)

        def get_luna_data(self):
            return (self.distance, self.strength)

        def send_command(self, dp, dt, speed_pwm=0.0, state=STATE_TRACKING):
            sent.append((dp, dt, speed_pwm, state))
            return True

    mgr = BasketManager(comm=_CmdComm())
    assert mgr.compute_flywheel_pwm(0.1) == pytest.approx(80.0)
    assert mgr.compute_flywheel_pwm(99.0) == pytest.approx(255.0)

    mgr.is_locked = True
    mgr.lidar_valid = True
    mgr.is_estop = True
    logs = []
    assert mgr.trigger_throw(now=1.0, log_cb=lambda m, c: logs.append(m)) is False
    assert any("E-STOP" in m for m in logs)

    mgr.is_estop = False
    import turret_basket.basket_manager as bm_mod
    monkeypatch.setattr(
        bm_mod,
        "CONFIG",
        dataclasses.replace(
            CONFIG,
            hardware=dataclasses.replace(CONFIG.hardware, backlash_deg=2.0, pan_invert=True, tilt_invert=True),
        ),
    )
    mgr.target_tilt_offset = 20.0
    mgr.last_err_pan_deg = 1.0
    assert mgr.trigger_throw(now=2.0) is True
    assert mgr.engagement.applied_super_elevation == pytest.approx(
        mgr.ballistics.compute_super_elevation(20.0) + 1.0
    )

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    mgr.step(frame, dt=0.033, now=2.1)
    assert sent[-1][0] < 0.0
    assert sent[-1][1] < 0.0
    assert sent[-1][3] == STATE_LOCKED

    mgr.abort_throw(now=2.2)
    mgr.reset()
    mgr._lidar_window.clear()
    mgr.detector.detect = lambda f, tilt_deg=0.0: CupDetection(
        detected=True, bbox=(300, 220, 340, 260), center_px=(320, 240), confidence=0.5,
        err_pan_deg=0.0, err_tilt_deg=0.0, is_coasting=True,
    )
    mgr.step(frame, dt=0.033, now=3.0)
    assert len(mgr._lidar_window) == 0
    assert mgr.lock_counter == 0
    mgr.is_estop = True
    mgr.step(frame, dt=0.033, now=3.1)
    assert sent[-1][3] == STATE_ESTOP

    # 40.0 deg super-elevasyonda +half_bl backlash telafisi kirpilmamali ve +0.2 deg farkta aktif olmali
    mgr.is_estop = False
    monkeypatch.setattr(
        bm_mod,
        "CONFIG",
        dataclasses.replace(
            CONFIG,
            hardware=dataclasses.replace(CONFIG.hardware, backlash_deg=1.61, pan_invert=False, tilt_invert=False),
        ),
    )
    monkeypatch.setattr(mgr.ballistics, "compute_super_elevation", lambda off: 40.0)
    _, elev_high = mgr._prepare_ballistic_targets(0.0, 39.8)
    assert math.isclose(elev_high, 40.805, abs_tol=1e-4)


def test_basket_causal_backlash_observer_and_webots_symmetry():
    """BasketManager kismi geri-sarmada tam backlash asimi eklememeli ve webots_turret_basket apply_centered_backlash kullanmali."""
    from pathlib import Path
    from turret_core.geometry import apply_centered_backlash

    bl = float(CONFIG.hardware.backlash_deg)
    half_bl = 0.5 * bl

    mgr = BasketManager(comm=None, detector=CupDetector(model_path=None))
    mgr.target_tilt_offset = 22.0
    mgr.last_err_pan_deg = 0.30
    mgr._sync_backlash_observer(-4.0, 1.0)
    assert math.isclose(mgr._est_pan_out, -4.0 + half_bl, abs_tol=1e-6)
    mgr._sync_backlash_observer(-3.4, 1.0)
    assert math.isclose(mgr._est_pan_out, -4.0 + half_bl, abs_tol=1e-6)

    pan_trim, _ = mgr._prepare_ballistic_targets(current_pan=-3.4, current_tilt=1.0)
    desired_shift = 0.85 * 0.30
    expected_trim = (mgr._est_pan_out + desired_shift + half_bl) - (-3.4)
    assert math.isclose(pan_trim, expected_trim, abs_tol=1e-4)
    assert pan_trim < desired_shift + bl - 0.45
    new_out = apply_centered_backlash(-3.4 + pan_trim, mgr._est_pan_out, bl)
    assert math.isclose(new_out - mgr._est_pan_out, desired_shift, abs_tol=1e-4)

    wb_path = Path(__file__).resolve().parents[2] / "webots" / "controllers" / "webots_turret_basket" / "webots_turret_basket.py"
    wb_src = wb_path.read_text(encoding="utf-8")
    assert "apply_centered_backlash" in wb_src
    assert "pan_dir_sign" not in wb_src
