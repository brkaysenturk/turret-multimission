"""Dart Kategori 4: Otomatik PRE_AIM->READY, ARM->RL FIRE Angajman FSM ve DartManager Orkestrator Testleri."""
import dataclasses
import math
import cv2
import numpy as np

from turret_dart.config import CONFIG
from turret_dart.dart_manager import DartManager, DartStatus
from turret_dart.engagement import DartEngagement
from turret_dart.protocol import STATE_ESTOP, STATE_FIRING, STATE_LOCKED, STATE_TRACKING
from turret_dart.rl_ballistics import RLBallistics
from turret_dart.yolo.dart_detector import DartDetection, DartDetector


def test_dart_engagement_and_manager_lifecycle(make_dartboard):
    """DartEngagement tam yasam dongusunu (PRE_AIM->READY->ARMED->FIRING->RECOVER) ve manager akisini dogrular."""
    # 1. Kapali-cevrim PRE_AIM -> READY -> ARMED -> FIRING -> RECOVER
    eng = DartEngagement(spinup_time_s=0.50, settle_time_s=0.25, firing_pulse_s=0.08, recovery_time_s=0.50)
    ok, _ = eng.begin_pre_aim(now=10.0, tilt_at_lock=1.0, fire_speed=10.0, fire_tilt=3.0, super_elevation=3.0)
    assert ok is True
    st_pre = eng.update(now=10.03, current_tilt=1.0)
    assert st_pre.phase == "PRE_AIM"
    assert st_pre.cmd_state == STATE_TRACKING
    assert st_pre.is_ready is False and st_pre.is_armed is False

    st_ready = eng.update(now=10.10, current_tilt=3.0)
    assert st_ready.phase == "READY"
    assert st_ready.cmd_state == STATE_TRACKING
    assert st_ready.is_ready is True and st_ready.step_tilt == 0.0 and st_ready.step_pan == 0.0

    ok_arm, _ = eng.arm(now=10.20)
    assert ok_arm is True
    st_arm = eng.update(now=10.40, current_tilt=3.0)
    assert st_arm.phase == "ARMED"
    assert st_arm.cmd_state == STATE_LOCKED
    assert st_arm.is_armed is True and st_arm.step_tilt == 0.0

    st_fire = eng.update(now=10.75, current_tilt=3.0)
    assert st_fire.phase == "FIRING" and st_fire.just_fired is True and st_fire.cmd_state == STATE_FIRING

    st_rec = eng.update(now=10.90, current_tilt=2.0)
    assert st_rec.phase == "RECOVER" and st_rec.cmd_state == STATE_TRACKING
    assert eng.update(now=11.45, current_tilt=1.0).is_finished is True

    # 2. Erken [Y] (PRE_AIM sirasinda arm): kalan elevasyon tamamlanmadan FIRING'e gecmemeli
    eng_early = DartEngagement(spinup_time_s=0.50, settle_time_s=0.25, firing_pulse_s=0.08, recovery_time_s=0.50)
    eng_early.begin_pre_aim(
        now=10.0, tilt_at_lock=0.0, fire_speed=10.0, fire_tilt=8.0, super_elevation=8.0, pan_trim_deg=2.0
    )
    assert eng_early.update(now=10.03, current_tilt=0.5).phase == "PRE_AIM"
    assert eng_early.arm(now=10.05)[0] is True
    # spinup_time_s dolsa bile hedef aciya varmadiysa ARMED'de kalmali ve kalan trimi surmali
    st_slew = eng_early.update(now=10.60, current_tilt=2.0)
    assert st_slew.phase == "ARMED" and st_slew.cmd_state == STATE_LOCKED
    assert st_slew.step_tilt > 0.0 and st_slew.step_pan > 0.0
    # Hedef aciya vardiktan sonra settle_time_s beklenmeli
    assert eng_early.update(now=10.70, current_tilt=8.0).phase == "ARMED"
    assert eng_early.update(now=10.96, current_tilt=8.0).phase == "FIRING"

    # 3. now=0.0 acik-cevrim (has_tilt_feedback=False) PRE_AIM -> READY -> ARM -> RECOVER
    eng_zero = DartEngagement(spinup_time_s=0.10, settle_time_s=0.10, firing_pulse_s=0.08, recovery_time_s=0.20)
    ok_zero, _ = eng_zero.begin_pre_aim(now=0.0, tilt_at_lock=0.0, fire_speed=10.0, fire_tilt=3.0, super_elevation=3.0)
    assert ok_zero is True
    t_sim = 0.0
    for _ in range(25):
        t_sim += 0.033
        st_ol = eng_zero.update(now=t_sim, current_tilt=0.0, dt=0.033, has_tilt_feedback=False)
        if st_ol.phase == "READY":
            break
    assert eng_zero.phase == "READY"
    assert eng_zero.arm(now=t_sim)[0] is True
    assert eng_zero.update(now=t_sim + 0.15, current_tilt=0.0, dt=0.033, has_tilt_feedback=False).phase == "FIRING"
    st_rec_ol = eng_zero.update(now=t_sim + 0.25, current_tilt=0.0, dt=0.033, has_tilt_feedback=False)
    assert st_rec_ol.phase == "RECOVER" and st_rec_ol.step_tilt < 0.0

    # 4. DartManager tam yasam dongusu + LiDAR kapilama + darbe okuma + post-impact bekleme korumasi
    det = DartDetector(model_path=None)
    mgr = DartManager(comm=None, detector=det)
    pre_frame = make_dartboard(cx=320, cy=240, board_r=150)

    # lidar_valid=False iken kilitlense bile PRE_AIM baslamamali ve trigger_throw reddedilmeli
    for i in range(CONFIG.board.lock_threshold_frames):
        status = mgr.step(pre_frame, dt=0.033, now=1.0 + i * 0.033)
    assert isinstance(status, DartStatus)
    assert mgr.is_locked is True
    assert mgr.engagement.is_active is False
    assert status.eng_phase == "IDLE" and status.is_ready is False
    assert mgr.trigger_throw(now=5.0) is False

    # LiDAR gecerli olunca otomatik PRE_AIM -> READY -> ARM -> FIRING -> RECOVER
    mgr.lidar_valid = True
    t_now = 5.0
    for _ in range(30):
        t_now += 0.033
        st = mgr.step(pre_frame, dt=0.033, now=t_now)
        if st.is_ready:
            break
    assert st.eng_phase == "READY" and st.is_ready is True and st.firing is False
    assert mgr.pre_shot_frame is not None and mgr.pre_shot_bbox is not None

    # [Y] ile ARMED -> FIRING -> RECOVER
    assert mgr.trigger_throw(now=t_now) is True
    for _ in range(45):
        t_now += 0.033
        st = mgr.step(pre_frame, dt=0.033, now=t_now)
        if not mgr.engagement.is_active:
            break
    assert mgr.engagement.is_active is False
    assert mgr._post_impact_ready_time is not None

    # Post-impact +0.15 s bitene kadar yeni kilit/PRE_AIM baslamamali
    post_frame = pre_frame.copy()
    cv2.circle(post_frame, (320, 240), 6, (250, 120, 20), -1)
    scores = []
    st_wait = mgr.step(post_frame, dt=0.033, now=t_now + 0.05, on_shot_cb=lambda s, r: scores.append((s, r)))
    assert st_wait.eng_phase == "IDLE" and mgr.lock_counter == 0
    status_end = mgr.step(post_frame, dt=0.033, now=t_now + 0.20, on_shot_cb=lambda s, r: scores.append((s, r)))
    assert status_end.total_score == 50
    assert scores == [(50, "BULLSEYE")]


def test_dart_estop_double_send_and_no_prespin_before_arm(make_dartboard):
    """PRE_AIM ve READY sirasinda volanin kapali (STATE_TRACKING, pwm=0), ARMED'de acik ve E-Stop'un 2 paket oldugunu dogrular."""
    class RecordingComm:
        def __init__(self):
            self.tilt_angle = 0.0
            self.distance = 165.0
            self.strength = 950
            self.is_port_open = False
            self.cmds = []

        def get_servo_angles(self):
            return (0.0, self.tilt_angle)

        def get_luna_data(self):
            return (self.distance, self.strength)

        def send_command(self, d_pan, d_tilt, speed_pwm=0.0, state=STATE_TRACKING):
            self.cmds.append((float(d_pan), float(d_tilt), float(speed_pwm), int(state)))

    comm = RecordingComm()
    det = DartDetector(model_path=None)
    mgr = DartManager(comm=comm, detector=det)
    pre_frame = make_dartboard(cx=320, cy=240, board_r=150)

    # Kilitlenme + otomatik PRE_AIM -> READY (tum bu surecte STATE_TRACKING ve speed_pwm == 0.0 olmali!)
    comm.cmds.clear()
    t_now = 1.0
    for _ in range(CONFIG.board.lock_threshold_frames + 20):
        t_now += 0.033
        st = mgr.step(pre_frame, dt=0.033, now=t_now)
        comm.tilt_angle += st.is_ready * 0.0  # kapali cevrimde aci guncelle
        if mgr.engagement.is_active and not st.is_ready:
            comm.tilt_angle = mgr.engagement.applied_super_elevation
        if st.is_ready:
            break
    assert st.eng_phase == "READY"
    assert st.firing is False
    assert all(c[2] == 0.0 and c[3] == STATE_TRACKING for c in comm.cmds)

    # [Y] ile ARMED -> STATE_LOCKED ve pozitif speed_pwm
    assert mgr.trigger_throw(now=t_now) is True
    st_arm = mgr.step(pre_frame, dt=0.033, now=t_now + 0.05)
    assert st_arm.eng_phase == "ARMED" and st_arm.is_armed is True and st_arm.firing is True
    assert comm.cmds[-1][2] > 0.0
    assert comm.cmds[-1][3] == STATE_LOCKED

    comm.cmds.clear()
    assert mgr.toggle_estop() is True
    assert [c[3] for c in comm.cmds] == [STATE_ESTOP, STATE_ESTOP]
    assert mgr.engagement.is_active is False


def test_dart_moving_mode_virtual_reticle_and_rl_fire(monkeypatch):
    """Hareketli/donen hedefte sanal nisangah ofset donusumunu ve RLTracker.predict_fire() ile ateslemeyi dogrular."""
    class _StubComm:
        def __init__(self):
            self.tilt_angle = 0.0
            self.distance = 165.0
            self.cmds = []

        def get_servo_angles(self):
            return (0.0, self.tilt_angle)

        def get_luna_data(self):
            return (self.distance, 900)

        def send_command(self, dp, dt_cmd, speed_pwm=0.0, state=STATE_TRACKING):
            self.cmds.append((dp, dt_cmd, speed_pwm, state))

    class _MovingDet(DartDetector):
        def __init__(self):
            super().__init__(model_path=None)
            self.err_pan = 0.6
            self.err_tilt = 0.0

        def detect(self, frame, tilt_deg=0.0):
            return DartDetection(
                detected=True,
                bbox=(170, 90, 470, 390),
                center_px=(320, 240),
                confidence=0.95,
                err_pan_deg=self.err_pan,
                err_tilt_deg=self.err_tilt,
                board_radius_px=150.0,
            )

    comm = _StubComm()
    det = _MovingDet()
    mgr = DartManager(comm=comm, detector=det, moving_target_mode=True)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    fire_gate = {"ready": False}
    captured_cx = []
    orig_compute = mgr.tracker.compute

    def _spy_compute(**kwargs):
        captured_cx.append((kwargs["cx"], kwargs["cy"]))
        return orig_compute(**kwargs)

    monkeypatch.setattr(mgr.tracker, "compute", _spy_compute)
    monkeypatch.setattr(mgr.tracker, "predict_fire", lambda: (fire_gate["ready"], 0.91 if fire_gate["ready"] else 0.12))

    # Kilitlen + PRE_AIM -> READY
    t_now = 1.0
    for _ in range(CONFIG.board.lock_threshold_frames + 10):
        t_now += 0.033
        st = mgr.step(frame, dt=0.033, now=t_now)
        if mgr.engagement.phase == "PRE_AIM":
            comm.tilt_angle = mgr.engagement.applied_super_elevation
        if st.is_ready:
            break
    assert st.eng_phase == "READY"

    # Moving modda kilit anindaki statik fine_pan (0.85 * 0.6) pan_trim_deg'e eklenmemeli
    expected_wind_trim = mgr.ballistics.compute_pan_trim_deg(
        mgr._last_horiz_dist_m, mgr.target_speed_mps, external_wind_mps=mgr.wind_mps
    )
    assert math.isclose(mgr.engagement.target_pan_trim_deg, expected_wind_trim, abs_tol=1e-4)

    # Balistik ofset uygulandiginda optik hata -ballistic_off iken sanal nisangah merkeze (320, 240) donusmeli
    # (fiziksel namlu+kamera acisi backlash sonrasi active_fire_tilt'tir; applied_super_elevation ile +0.805 deg kaymaz!)
    assert mgr.engagement.applied_super_elevation > mgr.engagement.active_fire_tilt + 0.1
    ballistic_tilt_off = mgr.engagement.active_fire_tilt - mgr.los_tilt_at_lock
    det.err_tilt = -ballistic_tilt_off
    det.err_pan = -mgr.engagement._applied_pan_trim_deg
    captured_cx.clear()
    mgr.step(frame, dt=0.033, now=t_now + 0.033)
    assert len(captured_cx) == 1
    assert abs(captured_cx[0][0] - 320.0) < 1.5
    assert abs(captured_cx[0][1] - 240.0) < 1.5

    # [Y] ile ARMED -> donen hedef 0.5 deg'den fazla uzaklassa bile ARMED track_step_tilt'i ezmemeli!
    assert mgr.trigger_throw(now=t_now + 0.05) is True
    comm.tilt_angle = mgr.engagement.applied_super_elevation + 2.5
    monkeypatch.setattr(mgr.tracker, "compute", lambda **kw: (0.25, 0.35, True))
    comm.cmds.clear()
    st_hold = mgr.step(frame, dt=0.033, now=t_now + 0.65)
    assert st_hold.eng_phase == "ARMED" and comm.cmds[-1][3] == STATE_LOCKED
    expected_pan_cmd = -0.25 if CONFIG.hardware.pan_invert else 0.25
    expected_tilt_cmd = -0.35 if CONFIG.hardware.tilt_invert else 0.35
    assert math.isclose(comm.cmds[-1][0], expected_pan_cmd, abs_tol=1e-4)
    assert math.isclose(comm.cmds[-1][1], expected_tilt_cmd, abs_tol=1e-4)

    # predict_fire() True olunca hemen FIRING'e gecmeli
    fire_gate["ready"] = True
    st_fire = mgr.step(frame, dt=0.033, now=t_now + 0.70)
    assert st_fire.eng_phase == "FIRING" and comm.cmds[-1][3] == STATE_FIRING


def test_dart_cancel_unwind_cooldown_trim_and_t20_feedback(make_dartboard, monkeypatch):
    """[N] iptal geri sarmasi + 0.75s bekleme, cok-kareli pan trim, T20 feedback ve LiDAR kapilamasini dogrular."""
    import turret_dart.dart_manager as dart_mgr_mod

    class _Comm:
        def __init__(self):
            self.tilt_angle = 0.0
            self.distance = 160.0
            self.cmds = []

        def get_servo_angles(self):
            return (0.0, self.tilt_angle)

        def get_luna_data(self):
            return (self.distance, 900)

        def send_command(self, dp, dt_cmd, speed_pwm=0.0, state=STATE_TRACKING):
            self.cmds.append((dp, dt_cmd, speed_pwm, state))
            return True

    comm = _Comm()
    det = DartDetector(model_path=None)
    mgr = DartManager(comm=comm, detector=det)
    monkeypatch.setattr(
        dart_mgr_mod,
        "CONFIG",
        dataclasses.replace(
            CONFIG,
            hardware=dataclasses.replace(CONFIG.hardware, pan_invert=False, tilt_invert=False),
        ),
    )
    pre_frame = make_dartboard(cx=320, cy=240, board_r=150)

    for _ in range(3):
        mgr.step(pre_frame, dt=0.033, now=1.0)
    assert math.isclose(mgr.dist_m, 1.60 + CONFIG.board.board_surface_offset_m, abs_tol=1e-4)

    # 1. [N] Iptal -> volan kapali, aci geri sarma, kilit sifirlama ve 0.75s cooldown
    mgr.is_locked = True
    mgr.lidar_valid = True
    assert mgr.engagement.begin_pre_aim(
        now=2.0, tilt_at_lock=0.0, fire_speed=9.0, fire_tilt=4.0, super_elevation=6.0, pan_trim_deg=2.5
    )[0] is True
    mgr.step(pre_frame, dt=0.033, now=2.05)
    comm.tilt_angle = 4.0
    comm.cmds.clear()
    mgr.abort_throw(now=2.10)
    assert mgr.is_locked is False and mgr.lock_counter == 0
    assert comm.cmds[-1][2] == 0.0 and comm.cmds[-1][3] == STATE_TRACKING
    st_unw = mgr.step(pre_frame, dt=0.033, now=2.15)
    assert st_unw.eng_phase == "RECOVER" and st_unw.firing is False
    assert comm.cmds[-1][0] < 0.0 and comm.cmds[-1][1] < 0.0 and comm.cmds[-1][2] == 0.0

    # Cooldown suresi (2.10 + 0.75 = 2.85) icinde PRE_AIM geri tetiklenmemeli
    comm.tilt_angle = 0.0
    mgr.step(pre_frame, dt=0.033, now=2.40)
    assert mgr.engagement.is_active is False
    for k in range(CONFIG.board.lock_threshold_frames):
        mgr.step(pre_frame, dt=0.033, now=2.50 + k * 0.01)
    assert mgr.engagement.is_active is False

    # 2. T20 hedefi secilip cok-kareli pan trim ile atis -> vurus T20 merkezinde ise RL trim ~0 kalmali
    mgr.engagement.clear_cooldown()
    assert mgr.set_target_spec("T20") is True
    mgr.wind_mps = 2.0
    mgr.is_locked = True
    mgr.lidar_valid = True
    assert mgr.trigger_throw(now=4.0) is True
    mgr.pending_pan_trim_deg = 2.5
    comm.cmds.clear()
    mgr.step(pre_frame, dt=0.033, now=4.05)
    mgr.step(pre_frame, dt=0.033, now=4.09)
    assert math.isclose(mgr._applied_pan_trim_deg, 2.5, abs_tol=1e-4)
    assert comm.cmds[0][0] > 0.0 and comm.cmds[1][0] > 0.0

    # RECOVER sirasinda _applied_pan_trim_deg negatif pan komutuyla geri toplanmali
    mgr.engagement.phase = "RECOVER"
    mgr.engagement.phase_start_time = 5.0
    comm.cmds.clear()
    mgr.step(pre_frame, dt=0.033, now=5.05)
    assert comm.cmds[-1][0] < 0.0

    # RECOVER bitince T20 darbesi RL geri bildirimine dogru ofsetle aktarilmali
    tilt_trim_before = mgr.ballistics.feedback_tilt_trim_deg
    mgr.engagement.abort()
    mgr._post_impact_ready_time = 6.0
    mgr.pre_shot_frame = pre_frame.copy()
    mgr.pre_shot_bbox = (170, 90, 470, 390)
    post_t20 = pre_frame.copy()
    from turret_dart.dartboard_targets import target_offset_to_pixel
    px_t20 = target_offset_to_pixel(mgr.pre_shot_bbox, (320, 240), mgr.target_spec.dx_m, mgr.target_spec.dz_m)
    cv2.circle(post_t20, px_t20, 6, (250, 120, 20), -1)
    scores = []
    mgr.step(post_t20, dt=0.033, now=6.10, on_shot_cb=lambda s, r: scores.append((s, r)))
    assert scores == [(60, "T20")]
    assert abs(mgr.ballistics.feedback_tilt_trim_deg - tilt_trim_before) < 0.35
    assert isinstance(np.zeros(1), np.ndarray)


def test_pre_aim_tight_tolerance_and_target_switch_reset():
    """PRE_AIM 0.15 deg hassas toleransini ve hedef degisiminde balistik + READY sifirlamasini dogrular."""
    eng = DartEngagement()
    ok, _ = eng.begin_pre_aim(now=1.0, tilt_at_lock=2.0, fire_speed=11.8, fire_tilt=3.6, super_elevation=3.6)
    assert ok is True
    # 0.40 deg kalmisken READY'ye atlamamali, PRE_AIM surmeye devam etmeli
    st = eng.update(now=1.03, current_tilt=3.20, dt=0.032, has_tilt_feedback=True)
    assert st.phase == "PRE_AIM" and st.step_tilt > 0.0
    # 0.15 deg icine girince READY'ye gecmeli
    st_r = eng.update(now=1.10, current_tilt=3.50, dt=0.032, has_tilt_feedback=True)
    assert st_r.phase == "READY" and st_r.is_ready is True

    mgr = DartManager(
        comm=None,
        detector=DartDetector(model_path=None),
        ballistics=RLBallistics(),
        engagement=DartEngagement(),
    )
    mgr.ballistics.shot_idx = 2
    mgr.engagement.begin_pre_aim(now=2.0, tilt_at_lock=2.0, fire_speed=11.8, fire_tilt=3.6, super_elevation=3.6)
    mgr.engagement.update(now=2.05, current_tilt=3.6, dt=0.032, has_tilt_feedback=True)
    assert mgr.engagement.phase == "READY"

    assert mgr.set_target_spec("T20", now=2.10) is True
    assert mgr.ballistics.shot_idx == 0
    assert mgr.engagement.phase == "RECOVER" and mgr.engagement.is_cancelling is True
    assert mgr.is_locked is False
    # RECOVER geri sarmasi tamamlaninca is_active False olur
    t_unw = 2.10
    for _ in range(30):
        t_unw += 0.033
        st_u = mgr.engagement.update(now=t_unw, current_tilt=2.0, dt=0.033, has_tilt_feedback=True)
        if st_u.is_finished:
            break
    assert mgr.engagement.is_active is False


def test_dart_fsm_safety_delayed_pre_aim_feedback_drop_and_guards(make_dartboard):
    """Hareketli timeout kor atesleme onleme, gecikmeli PRE_AIM 0-overshoot, feedback dususu ve FIRING korumalari."""
    from collections import deque

    # 1. Hareketli modda ARMED timeout (rl_fire=False/None) kor atesleme yapmamali -> RECOVER
    eng_to = DartEngagement(spinup_time_s=0.25, max_arm_wait_s=1.0, recovery_time_s=0.40)
    assert eng_to.begin_pre_aim(now=0.0, tilt_at_lock=0.0, fire_speed=10.0, fire_tilt=2.0, super_elevation=2.0, moving_mode=True)[0]
    eng_to.update(now=0.10, current_tilt=2.0, dt=0.033, has_tilt_feedback=True)
    assert eng_to.phase == "READY"
    assert eng_to.arm(now=0.20)[0] is True
    st_hold = eng_to.update(now=0.80, current_tilt=2.0, dt=0.033, has_tilt_feedback=True, rl_fire=False)
    assert st_hold.phase == "ARMED" and st_hold.cmd_state == STATE_LOCKED
    st_cancel = eng_to.update(now=1.25, current_tilt=2.0, dt=0.033, has_tilt_feedback=True, rl_fire=None)
    assert st_cancel.phase == "RECOVER" and st_cancel.cmd_state == STATE_TRACKING and st_cancel.just_fired is False

    # 2. 0/1/2/3 kare gecikmeli + 0.1 deg kuantalamali STM32 geri beslemesinde PRE_AIM 0 yon degisimi / 0 asim
    for delay in (0, 1, 2, 3):
        eng_d = DartEngagement()
        tgt = 18.4
        eng_d.begin_pre_aim(now=0.0, tilt_at_lock=0.0, fire_speed=11.0, fire_tilt=tgt, super_elevation=tgt)
        cmd_acc = 0.0
        residue = 0.0
        stm_tilt = 0.0
        fb_q = deque([0.0] * (delay + 1), maxlen=delay + 1)
        prev_step = 0.0
        t_s = 0.0
        for _ in range(80):
            t_s += 0.033
            st_d = eng_d.update(now=t_s, current_tilt=fb_q[0], dt=0.033, has_tilt_feedback=True)
            if st_d.phase == "READY":
                break
            if abs(st_d.step_tilt) > 1e-6:
                assert prev_step == 0.0 or (st_d.step_tilt * prev_step >= 0.0)
                prev_step = st_d.step_tilt
            cmd_acc += st_d.step_tilt + residue
            q_step = round(cmd_acc / 0.1) * 0.1
            residue = cmd_acc - q_step
            cmd_acc = 0.0
            stm_tilt += q_step
            assert stm_tilt <= tgt + 0.15
            fb_q.append(stm_tilt)
        assert eng_d.phase == "READY"
        assert abs(stm_tilt - tgt) <= 0.15

    # 3. READY/ARMED/RECOVER sirasinda has_tilt_feedback True -> False dususu isinlanma/unwind atlamasi yapmamali
    eng_fb = DartEngagement(spinup_time_s=0.10, settle_time_s=0.05, firing_pulse_s=0.05, recovery_time_s=0.30)
    eng_fb.begin_pre_aim(now=0.0, tilt_at_lock=2.0, fire_speed=10.0, fire_tilt=12.0, super_elevation=12.8)
    for k in range(1, 20):
        st_f = eng_fb.update(now=k * 0.033, current_tilt=2.0 + min(10.8, k * 1.4), dt=0.033, has_tilt_feedback=True)
        if st_f.phase == "READY":
            break
    assert eng_fb.phase == "READY"
    eng_fb.arm(now=0.70)
    eng_fb.update(now=0.80, current_tilt=12.8, dt=0.033, has_tilt_feedback=True)
    # Feedback koptu -> FIRING -> RECOVER gecisinde aci 12.8'den 2.0'a tam geri sarmali (negatif adim)
    eng_fb.update(now=0.90, current_tilt=0.0, dt=0.033, has_tilt_feedback=False)
    st_r1 = eng_fb.update(now=1.00, current_tilt=0.0, dt=0.033, has_tilt_feedback=False)
    assert st_r1.phase == "RECOVER" and st_r1.step_tilt < 0.0
    t_rec = 1.00
    for _ in range(30):
        t_rec += 0.033
        st_end = eng_fb.update(now=t_rec, current_tilt=0.0, dt=0.033, has_tilt_feedback=False)
        if st_end.is_finished:
            break
    assert abs(eng_fb._cmd_tilt) <= 1e-6 and eng_fb.is_active is False

    # 4. [N] iptal cooldown'u RECOVER tamamlandiktan sonra full relock_cooldown_s kadar surmeli
    eng_cd = DartEngagement(relock_cooldown_s=0.75)
    eng_cd.begin_pre_aim(now=1.0, tilt_at_lock=0.0, fire_speed=10.0, fire_tilt=12.0, super_elevation=12.0)
    eng_cd.update(now=1.2, current_tilt=12.0, dt=0.033, has_tilt_feedback=True)
    eng_cd.cancel(now=1.30)
    eng_cd.update(now=1.60, current_tilt=6.0, dt=0.033, has_tilt_feedback=True)
    st_cd_fin = eng_cd.update(now=2.20, current_tilt=0.0, dt=0.033, has_tilt_feedback=True)
    assert st_cd_fin.is_finished is True
    assert eng_cd.is_in_cooldown(2.90) is True
    assert eng_cd.is_in_cooldown(2.96) is False

    # 5. FIRING sirasinda set_target_spec ve set_wind reddedilmeli; READY'de cancel baslatmali
    mgr = DartManager(comm=None, detector=DartDetector(model_path=None))
    mgr.engagement.begin_pre_aim(now=5.0, tilt_at_lock=0.0, fire_speed=11.0, fire_tilt=4.0, super_elevation=4.8)
    mgr.engagement.phase = "FIRING"
    assert mgr.set_target_spec("T20", now=5.1) is False
    assert mgr.set_wind(2.0, now=5.1) is False
    mgr.engagement.phase = "READY"
    assert mgr.set_wind(1.5, now=5.2) is True
    assert mgr.wind_mps == 1.5 and mgr.engagement.phase == "RECOVER" and mgr.engagement.is_cancelling is True


def test_causal_backlash_observer_and_webots_no_dart_ode_collision():
    """Nedensel backlash gozlemcisi kismi geri-sarmada tam bosluk asimi eklememeli ve Webots ucus dartinda boundingObject olmamali."""
    from pathlib import Path
    from turret_core.geometry import apply_centered_backlash

    bl = float(CONFIG.hardware.backlash_deg)
    half_bl = 0.5 * bl

    mgr = DartManager(
        comm=None,
        detector=DartDetector(model_path=None),
        ballistics=RLBallistics(),
        engagement=DartEngagement(),
    )
    mgr.wind_mps = 0.0
    mgr.target_tilt_offset = 4.0
    mgr.last_err_pan_deg = 0.30  # istenen cikis degisimi: +0.255 deg sag
    # Sol yonde -3.0 deg ilerleyip sonra -2.5 deg konumuna +0.5 deg kismi geri sarmis olsun (orta boslukta)
    mgr._sync_backlash_observer(-3.0, 0.0)
    assert math.isclose(mgr._est_pan_out, -3.0 + half_bl, abs_tol=1e-6)
    mgr._sync_backlash_observer(-2.5, 0.0)
    # Hala bosluk icinde oldugu icin fiziksel cikis hareket etmemistir
    assert math.isclose(mgr._est_pan_out, -3.0 + half_bl, abs_tol=1e-6)

    pan_trim, _ = mgr._prepare_ballistic_targets(current_pan=-2.5, current_tilt=0.0, err_tilt_deg=0.0)
    wind_pan_trim = mgr.ballistics.compute_pan_trim_deg(
        dist_m=mgr._last_horiz_dist_m,
        speed_mps=mgr.target_speed_mps,
        external_wind_mps=0.0,
    )
    desired_shift = 0.85 * 0.30 + wind_pan_trim
    expected_needed_cmd = (mgr._est_pan_out + desired_shift) + half_bl
    expected_trim = expected_needed_cmd - (-2.5)
    assert math.isclose(pan_trim, expected_trim, abs_tol=1e-4)
    # Tam backlash kadar asiri telafi (0.255 + 1.61 = 1.865) OLMAMALI
    assert pan_trim < desired_shift + bl - 0.35
    # Bu trim komutu uygulandiginda fiziksel cikis tam olarak +desired_shift ilerlemeli
    new_out = apply_centered_backlash(-2.5 + pan_trim, mgr._est_pan_out, bl)
    assert math.isclose(new_out - mgr._est_pan_out, desired_shift, abs_tol=1e-4)

    ctrl_path = Path(__file__).resolve().parents[2] / "webots" / "controllers" / "webots_turret_dart" / "webots_turret_dart.py"
    ctrl_src = ctrl_path.read_text(encoding="utf-8")
    assert "boundingObject USE DART_SHAPE" not in ctrl_src
    assert "plant.backlash_tilt_out" not in ctrl_src
