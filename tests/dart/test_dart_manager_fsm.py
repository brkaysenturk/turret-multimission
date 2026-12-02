"""Dart Kategori 4: Angajman FSM ve DartManager Orkestrator Testleri."""
import cv2

from turret_dart.config import CONFIG
from turret_dart.dart_manager import DartManager, DartStatus
from turret_dart.engagement import DartEngagement
from turret_dart.protocol import STATE_ESTOP, STATE_LOCKED, STATE_TRACKING
from turret_dart.yolo.dart_detector import DartDetector


def test_dart_engagement_and_manager_lifecycle(make_dartboard):
    eng = DartEngagement(spinup_time_s=0.50, settle_time_s=0.25, firing_pulse_s=0.08, recovery_time_s=0.50)
    ok, _ = eng.trigger(now=10.0, tilt_at_lock=1.0, fire_speed=10.0, fire_tilt=3.0, super_elevation=3.0)
    assert ok is True
    assert eng.update(now=10.30, current_tilt=1.0).phase == "SPINUP_ELEVATE"
    assert eng.update(now=10.60, current_tilt=3.0).phase == "SETTLE"
    s_fire = eng.update(now=10.78, current_tilt=3.0)
    assert s_fire.phase == "FIRING" and s_fire.just_fired is True
    assert eng.update(now=11.00, current_tilt=2.0).phase == "RECOVER"
    assert eng.update(now=11.40, current_tilt=1.0).is_finished is True

    # Kapali-cevrim erisim bekleme testi
    eng_cl = DartEngagement(spinup_time_s=0.50, settle_time_s=0.25, firing_pulse_s=0.08, recovery_time_s=0.50)
    eng_cl.trigger(now=10.0, tilt_at_lock=1.0, fire_speed=10.0, fire_tilt=3.0, super_elevation=8.0)
    assert eng_cl.update(now=10.60, current_tilt=2.0).phase == "SPINUP_ELEVATE"
    assert eng_cl.update(now=10.80, current_tilt=8.0).phase == "SETTLE"
    assert eng_cl.update(now=11.06, current_tilt=8.0).phase == "FIRING"
    assert eng_cl.update(now=11.70, current_tilt=4.0).phase == "RECOVER"
    assert eng_cl.update(now=11.75, current_tilt=1.0).is_finished is True

    # now=0.0 guvenligi ve acik-cevrim RECOVER
    eng_zero = DartEngagement(spinup_time_s=0.10, settle_time_s=0.10, firing_pulse_s=0.08, recovery_time_s=0.20)
    ok_zero, _ = eng_zero.trigger(now=0.0, tilt_at_lock=0.0, fire_speed=10.0, fire_tilt=3.0, super_elevation=3.0)
    assert ok_zero is True
    assert eng_zero.update(now=0.25, current_tilt=3.0).phase == "FIRING"
    st_rec = eng_zero.update(now=0.35, current_tilt=3.0)
    assert st_rec.phase == "RECOVER"
    assert st_rec.step_tilt < 0.0

    det = DartDetector(model_path=None)
    mgr = DartManager(comm=None, detector=det)
    pre_frame = make_dartboard(cx=320, cy=240, board_r=150)

    # Kilitlenme + menzil mandali
    for i in range(CONFIG.board.lock_threshold_frames):
        status = mgr.step(pre_frame, dt=0.033, now=1.0 + i * 0.033)
    assert isinstance(status, DartStatus)
    assert mgr.is_locked is True

    assert mgr.trigger_throw(now=5.0) is False  # lidar_valid=False iken reddedilmeli
    mgr.lidar_valid = True
    assert mgr.trigger_throw(now=5.0) is True
    mgr.step(pre_frame, dt=0.033, now=5.30)

    # RECOVER tamamlanip +0.15 s yerlesme suresi gecince dart yapismis post kare ile skor okunmali
    post_frame = pre_frame.copy()
    cv2.circle(post_frame, (320, 240), 6, (250, 120, 20), -1)
    scores = []
    mgr.step(post_frame, dt=0.033, now=6.40, on_shot_cb=lambda s, r: scores.append((s, r)))
    status_end = mgr.step(post_frame, dt=0.033, now=6.60, on_shot_cb=lambda s, r: scores.append((s, r)))
    assert status_end.total_score == 50
    assert scores == [(50, "BULLSEYE")]


def test_dart_estop_double_send_and_no_prespin_before_trigger(make_dartboard):
    """DartManager icin E-Stop 2-paket ve [Y] oncesi volan kilitleme dogrulamasi."""
    class RecordingComm:
        def __init__(self):
            self.tilt_angle = 0.0
            self.distance = 165.0
            self.is_port_open = False
            self.cmds = []

        def send_command(self, d_pan, d_tilt, speed_pwm=0.0, state=STATE_TRACKING):
            self.cmds.append((float(d_pan), float(d_tilt), float(speed_pwm), int(state)))

    comm = RecordingComm()
    det = DartDetector(model_path=None)
    mgr = DartManager(comm=comm, detector=det)
    pre_frame = make_dartboard(cx=320, cy=240, board_r=150)

    for i in range(CONFIG.board.lock_threshold_frames):
        mgr.step(pre_frame, dt=0.033, now=1.0 + i * 0.033)
    assert mgr.is_locked is True
    assert comm.cmds[-1][2] == 0.0
    assert comm.cmds[-1][3] == STATE_TRACKING

    assert mgr.trigger_throw(now=5.0) is True
    mgr.step(pre_frame, dt=0.033, now=5.10)
    assert comm.cmds[-1][2] > 0.0
    assert comm.cmds[-1][3] == STATE_LOCKED

    comm.cmds.clear()
    assert mgr.toggle_estop() is True
    assert [c[3] for c in comm.cmds] == [STATE_ESTOP, STATE_ESTOP]


def test_dart_open_loop_fsm_trim_unwind_t20_ilc_and_lidar_gate(make_dartboard, monkeypatch):
    """Dart acik-cevrim FSM, timeout, cok-kareli pan trim geri sarma, T20 ofsetli ILC ve LiDAR kapilamasini dogrular."""
    import math
    import numpy as np
    from turret_dart.protocol import STATE_FIRING

    # 1. Acik-cevrim (has_tilt_feedback=False) + cift trigger reddi + kapali-cevrim timeout
    eng = DartEngagement(spinup_time_s=0.10, settle_time_s=0.10, firing_pulse_s=0.08, recovery_time_s=0.20)
    ok1, _ = eng.trigger(now=0.0, tilt_at_lock=0.0, fire_speed=10.0, fire_tilt=2.0, super_elevation=4.0)
    assert ok1 is True
    ok2, _ = eng.trigger(now=0.01, tilt_at_lock=0.0, fire_speed=10.0, fire_tilt=2.0, super_elevation=4.0)
    assert ok2 is False

    assert eng.update(now=0.04, current_tilt=0.0, dt=0.033, has_tilt_feedback=False).phase == "SPINUP_ELEVATE"
    assert eng.update(now=0.14, current_tilt=0.0, dt=0.033, has_tilt_feedback=False).phase == "SETTLE"
    st_f = eng.update(now=0.24, current_tilt=0.0, dt=0.033, has_tilt_feedback=False)
    assert st_f.phase == "FIRING" and st_f.just_fired is True and st_f.cmd_state == STATE_FIRING
    assert eng.update(now=0.35, current_tilt=0.0, dt=0.033, has_tilt_feedback=False).phase == "RECOVER"
    assert eng.update(now=0.55, current_tilt=0.0, dt=0.033, has_tilt_feedback=False).is_finished is True

    eng_to = DartEngagement(spinup_time_s=0.10, settle_time_s=0.10, firing_pulse_s=0.08, recovery_time_s=0.20)
    eng_to.trigger(now=0.0, tilt_at_lock=0.0, fire_speed=10.0, fire_tilt=2.0, super_elevation=10.0)
    eng_to.update(now=0.15, current_tilt=0.0, dt=0.033, has_tilt_feedback=True)
    assert eng_to.phase == "SPINUP_ELEVATE"
    eng_to.update(now=eng_to.max_elevate_timeout_s + 0.1, current_tilt=0.0, dt=0.033, has_tilt_feedback=True)
    assert eng_to.phase == "SETTLE"
    eng_to.phase = "RECOVER"
    eng_to.phase_start_time = 10.0
    assert eng_to.update(now=10.0 + eng_to.max_recover_timeout_s + 0.1, current_tilt=9.0, dt=0.033, has_tilt_feedback=True).is_finished is True

    # 2. Cok-kareli pan trim uygulamasi ve RECOVER sirasinda simetrik geri sarma + LiDAR kapilama + E-Stop reddi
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
    pre_frame = make_dartboard(cx=320, cy=240, board_r=150)

    for _ in range(3):
        mgr.step(pre_frame, dt=0.033, now=1.0)
    assert math.isclose(mgr.dist_m, 1.60 + CONFIG.board.board_surface_offset_m, abs_tol=1e-4)

    # E-Stop aktifken trigger_throw reddedilmeli
    mgr.is_locked = True
    mgr.is_estop = True
    assert mgr.trigger_throw(now=2.0) is False
    mgr.is_estop = False

    # T20 hedefi secilip cok-kareli pan trim ile atis -> vurus T20 merkezinde ise ILC trim ~0 kalmali
    assert mgr.set_target_spec("T20") is True
    assert mgr.target_spec.label == "T20"
    mgr.wind_mps = 2.0
    mgr.is_locked = True
    mgr.lidar_valid = True
    import dataclasses
    import turret_dart.dart_manager as dart_mgr_mod
    monkeypatch.setattr(
        dart_mgr_mod,
        "CONFIG",
        dataclasses.replace(
            CONFIG,
            hardware=dataclasses.replace(CONFIG.hardware, pan_invert=False, tilt_invert=False),
        ),
    )
    assert mgr.trigger_throw(now=3.0) is True
    mgr.pending_pan_trim_deg = 2.5  # max_step=1.5'ten buyuk -> 2 adima bolunmeli
    comm.cmds.clear()
    mgr.step(pre_frame, dt=0.033, now=3.10)
    mgr.step(pre_frame, dt=0.033, now=3.14)
    assert math.isclose(mgr._applied_pan_trim_deg, 2.5, abs_tol=1e-4)
    assert comm.cmds[0][0] > 0.0 and comm.cmds[1][0] > 0.0

    # RECOVER sirasinda _applied_pan_trim_deg negatif pan komutuyla geri toplanmali
    mgr.engagement.phase = "RECOVER"
    mgr.engagement.phase_start_time = 4.0
    comm.cmds.clear()
    mgr.step(pre_frame, dt=0.033, now=4.05)
    assert comm.cmds[-1][0] < 0.0

    # RECOVER bitince pre_shot_frame -> T20 konumundaki yeni dart vurusunu target_spec ofsetini duserek ILC'ye vermeli
    tilt_trim_before = mgr.ballistics.feedback_tilt_trim_deg
    mgr.engagement.abort()
    mgr._post_impact_ready_time = 5.0
    mgr.pre_shot_frame = pre_frame.copy()
    mgr.pre_shot_bbox = (170, 90, 470, 390)
    post_t20 = pre_frame.copy()
    # T20 bolgesi (tam bullseye uzerindeki triple 20 noktasi)
    from turret_dart.dartboard_targets import target_offset_to_pixel
    px_t20 = target_offset_to_pixel(mgr.pre_shot_bbox, (320, 240), mgr.target_spec.dx_m, mgr.target_spec.dz_m)
    cv2.circle(post_t20, px_t20, 6, (250, 120, 20), -1)
    scores = []
    mgr.step(post_t20, dt=0.033, now=5.10, on_shot_cb=lambda s, r: scores.append((s, r)))
    assert scores == [(60, "T20")]
    assert abs(mgr.ballistics.feedback_tilt_trim_deg - tilt_trim_before) < 0.15
    assert isinstance(np.zeros(1), np.ndarray)
