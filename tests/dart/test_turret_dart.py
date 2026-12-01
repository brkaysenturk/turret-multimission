"""
================================================================================
TURRET DART: KAPSAMLI BIRIM VE ENTEGRASYON TEST PAKETI
================================================================================
Kapsam (5 Kategori):
1. Config SSOT, Ikili Protokol & UART Paketleme (config, protocol, dart_comm)
2. Bullseye / Tahta CV Tespiti, Puanlama, Kare Farki Vurus & 1. Model RLTracker
3. 2. Model RLBallistics, RK4 Yorunge, BallisticDartEnv & Webots 3B Muzzle + CCD
4. 4-Asamali Engagement FSM & DartManager Orkestratoru
5. DartHUD, DartPresenter & Operator Keymap
================================================================================
"""

import math
import struct
import cv2
import numpy as np

from turret_dart.config import CONFIG
from turret_dart.protocol import (
    CMD_FORMAT,
    CMD_FRAME_LEN,
    PC_TO_STM_HEADER,
    STATE_ESTOP,
    STATE_LOCKED,
    STATE_TRACKING,
)
from turret_dart.dart_comm import FCSCommunicator
from turret_dart.yolo.dart_detector import (
    DartDetector,
    compute_dartboard_score,
)
from turret_dart.rl_tracker import RLTracker
from turret_dart.rl_ballistics import LaunchParameters, RLBallistics, check_dartboard_ccd_3d
from turret_dart.dartboard_targets import (
    PRESET_TARGETS,
    parse_target_spec,
    score_board_impact_2d,
    target_offset_to_pixel,
)
from turret_dart.rl.dart_env import BallisticDartEnv, solve_rk4_dart_trajectory
from turret_dart.engagement import DartEngagement
from turret_dart.dart_manager import DartManager, DartStatus
from turret_dart.dart_hud import DartHUD
from turret_dart.presenter import DartPresenter
from turret_dart.keymap import process_key_event


def _make_synthetic_dartboard(width=640, height=480, cx=320, cy=240, board_r=150):
    """Testler icin esmerkezli sentetik dart tahtasi goruntusu uretir."""
    img = np.full((height, width, 3), 210, dtype=np.uint8)
    cv2.circle(img, (cx, cy), board_r, (20, 20, 20), -1)
    cv2.circle(img, (cx, cy), int(board_r * 0.75), (30, 30, 220), -1)
    cv2.circle(img, (cx, cy), int(board_r * 0.68), (200, 230, 240), -1)
    cv2.circle(img, (cx, cy), int(board_r * 0.48), (40, 150, 20), -1)
    cv2.circle(img, (cx, cy), int(board_r * 0.42), (30, 30, 35), -1)
    cv2.circle(img, (cx, cy), max(6, int(board_r * 0.14)), (40, 170, 25), -1)
    cv2.circle(img, (cx, cy), max(4, int(board_r * 0.067)), (20, 20, 240), -1)
    return img


# -----------------------------------------------------------------------------
# KATEGORI 1: CONFIG SSOT, PROTOKOL & HABERLESME
# -----------------------------------------------------------------------------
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


def test_dart_comm_serialization_and_residue_reset():
    from unittest.mock import patch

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
    from turret_dart.camera_thread import CameraThread
    with patch.object(CameraThread, "_list_msmf_devices", return_value=["USB Camera", "IR Camera", "Logitech C270"]), \
         patch.object(CameraThread, "_list_dshow_devices", return_value=["HD Pro C270", "USB Camera"]):
        msmf_idx, msmf_name = CameraThread.detect_camera(backend="msmf")
        dshow_idx, dshow_name = CameraThread.detect_camera(backend="dshow")
    assert (msmf_idx, msmf_name) == (2, "Logitech C270")
    assert (dshow_idx, dshow_name) == (0, "HD Pro C270")


# -----------------------------------------------------------------------------
# KATEGORI 2: BULLSEYE CV TESPITI, PUANLAMA, VURUS FARKI & 1. MODEL TRACKER
# -----------------------------------------------------------------------------
def test_dartboard_scoring_and_cv_detector():
    assert compute_dartboard_score(0.008) == (50, "BULLSEYE")
    assert compute_dartboard_score(0.025) == (25, "OUTER_BULL")
    assert compute_dartboard_score(0.070) == (20, "TRIPLE_RING")
    assert compute_dartboard_score(0.120) == (10, "DOUBLE_RING")
    assert compute_dartboard_score(0.170) == (5, "SINGLE_BOARD")
    assert compute_dartboard_score(0.200) == (0, "MISS")

    det = DartDetector(model_path=None)
    pre = _make_synthetic_dartboard(cx=340, cy=220, board_r=150)
    res = det.detect(pre)
    assert res.detected is True
    assert abs(res.center_px[0] - 340) <= 3
    assert abs(res.center_px[1] - 220) <= 3

    # Vurus farki (frame diff) testi: tam bullseye uzerine mavi dart yapismasi
    post = pre.copy()
    cv2.circle(post, (342, 218), 6, (240, 120, 20), -1)
    impact = det.detect_impact(pre, post, res.bbox, bullseye_px=(340, 220))
    assert impact.hit_detected is True
    assert impact.score == 50
    assert impact.ring_name == "BULLSEYE"

    # Servo geri donus kaymasi (MG996R backlash: +12 px saga, -9 px yukari) + pozlama kaymasi testi
    # Tahta kaymis + parlaklik artmis + dart saga (+35 px) saplanmis olsa bile dogru okumali
    post_dart_unshifted = pre.copy()
    cv2.circle(post_dart_unshifted, (340 + 35, 220 - 15), 7, (245, 130, 15), -1)
    M_shift = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -9.0]], dtype=np.float32)
    post_shifted = cv2.warpAffine(
        post_dart_unshifted, M_shift, (pre.shape[1], pre.shape[0]), borderMode=cv2.BORDER_REPLICATE
    )
    post_shifted = np.clip(post_shifted.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    impact_aligned = det.detect_impact(pre, post_shifted, res.bbox, bullseye_px=(340, 220))
    assert impact_aligned.hit_detected is True
    assert impact_aligned.impact_px is not None
    assert abs(impact_aligned.impact_px[0] - (340 + 35)) <= 3
    assert abs(impact_aligned.impact_px[1] - (220 - 15)) <= 3
    assert impact_aligned.dx_m > 0.03 and impact_aligned.dy_m > 0.01

    # Yukaridaki tahta (cy < h/2) icin pozitif err_tilt_deg konvansiyonu ve dinamik fx
    assert res.err_tilt_deg > 0.0
    assert CONFIG.camera.compute_fx(640) < CONFIG.camera.compute_fx(1280)

    # Izole kirmizi kapak/daire esmerkezli tahta halkalari olmadan reddedilmeli
    red_decoy = np.full((480, 640, 3), 210, dtype=np.uint8)
    cv2.circle(red_decoy, (320, 240), 12, (20, 20, 235), -1)
    assert det._detect_concentric_board_cv(red_decoy) is None

    # 2B gri karelerle detect_impact cokmemeli
    pre_g = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
    post_g = pre_g.copy()
    cv2.circle(post_g, (342, 218), 6, 245, -1)
    impact_g = det.detect_impact(pre_g, post_g, res.bbox, bullseye_px=(340, 220), post_bullseye_px=(340, 220))
    assert impact_g.hit_detected is True


def test_dart_rl_tracker_inference():
    tracker = RLTracker()
    tracker.reset()

    d_pan, d_tilt, locked = tracker.compute(
        cx=320.0, cy=240.0, center_x=320.0, center_y=240.0, screen_w=640, screen_h=480, distance_m=1.65
    )
    assert locked is True
    assert abs(d_pan) < 0.20
    assert abs(d_tilt) < 0.20

    d_pan_far, d_tilt_far, locked_far = tracker.compute(
        cx=100.0, cy=100.0, center_x=320.0, center_y=240.0, screen_w=640, screen_h=480, distance_m=1.65
    )
    assert locked_far is False
    assert abs(d_pan_far) <= CONFIG.hardware.max_step_deg
    assert abs(d_tilt_far) <= CONFIG.hardware.max_step_deg


# -----------------------------------------------------------------------------
# KATEGORI 3: 2. MODEL RL BALLISTICS, RK4, DART ENV & WEBOTS 3B CCD
# -----------------------------------------------------------------------------
def test_dart_rl_ballistics_and_gym_env():
    ballistics = RLBallistics()
    params = ballistics.compute_launch_parameters(dist_m=1.65, delta_z_m=0.05)
    assert isinstance(params, LaunchParameters)
    assert CONFIG.rl.tilt_offset_min_deg <= params.tilt_offset_deg <= CONFIG.rl.tilt_offset_max_deg
    assert CONFIG.rl.speed_min_mps <= params.speed_mps <= CONFIG.rl.speed_max_mps

    # Donanim RK4 dogrulamasi: bullseye icinde ve 2 mm altinda kalmali
    y, t_fl, v_imp, vy, r_err, hit_floor = solve_rk4_dart_trajectory(
        dist_m=1.65,
        v0=params.speed_mps,
        theta_launch_rad=math.radians(params.tilt_offset_deg),
        target_rel_y=0.05,
    )
    assert not hit_floor
    assert t_fl > 0.05 and v_imp > 0.0
    assert r_err <= 0.002

    # Egitim araligi disi ekstrapolasyon dogrulamasi (3.60 m: BC kirpmasi olmadan exact RK4)
    extrap_params = ballistics.compute_launch_parameters(dist_m=3.60, delta_z_m=0.0)
    _, _, _, _, extrap_err, extrap_floor = solve_rk4_dart_trajectory(
        dist_m=3.60,
        v0=extrap_params.speed_mps,
        theta_launch_rad=math.radians(extrap_params.tilt_offset_deg),
        target_rel_y=0.0,
    )
    assert not extrap_floor
    assert extrap_err <= 0.002

    # Atis-arasi geri bildirim duzeltmesi (ayni mesafede cache trimi maskelememeli)
    tilt_before = ballistics.compute_launch_parameters(dist_m=1.65, delta_z_m=0.0).tilt_offset_deg
    ballistics.record_shot_feedback(vertical_err_m=0.04, dist_m=1.65)
    tilt_after = ballistics.compute_launch_parameters(dist_m=1.65, delta_z_m=0.0).tilt_offset_deg
    assert tilt_after < tilt_before

    # Gym Ortami Sozlesmesi
    env = BallisticDartEnv(domain_randomization=False)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (2,)
    next_obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert next_obs.shape == (2,)
    assert isinstance(reward, (float, np.floating))
    assert terminated is True and truncated is False
    assert "bullseye" in info and "score" in info and "ring_name" in info


def test_webots_dart_3d_muzzle_ballistics_and_ccd():
    from turret_dart.rl_ballistics import eval_webots_3d_z

    webots_ai = RLBallistics(mode="webots")

    for dist_m in [1.30, 1.65, 2.30]:
        for delta_z_m in [-0.20, 0.0, 0.25]:
            target_z = 1.0451 + delta_z_m
            lp = webots_ai.compute_launch_parameters(dist_m=dist_m, delta_z_m=delta_z_m)
            z_at_board = eval_webots_3d_z(
                dist_m=dist_m, th_deg=float(lp.tilt_offset_deg), v0=float(lp.speed_mps)
            )
            assert abs(z_at_board - target_z) <= 0.002

    # 20 alt adimli gercek uretim CCD (check_dartboard_ccd_3d) dogrulamasi
    board_pos = [0.0, 1.65, 1.05]
    hit, lx, lz = check_dartboard_ccd_3d(
        prev_pos=[0.0, 1.45, 1.052],
        curr_pos=[0.0, 1.72, 1.048],
        board_pos=board_pos,
    )
    assert hit is True
    score, ring = score_board_impact_2d(lx, lz)
    assert score == 50 and ring == "BULLSEYE"

    # Egik yaklasmada dart ucunun y=-0.048 temas duzlemini kestigi noktaya tam enterpolasyon yapilmali
    hit_interp, lx_i, lz_i = check_dartboard_ccd_3d(
        prev_pos=[-0.02, 1.65 - 0.25, 1.05 + 0.03],
        curr_pos=[0.005, 1.65 - 0.048 + 0.05, 1.05 - 0.0075],
        board_pos=board_pos,
        board_face_local_y=-0.012,
        dart_half_length_m=0.036,
    )
    assert hit_interp is True
    assert abs(lx_i) < 0.001 and abs(lz_i) < 0.001

    # Tahta yaricapi disi (19.6 cm > 19.0 cm) havaya saplanmamali
    hit_outside, _, _ = check_dartboard_ccd_3d(
        prev_pos=[0.196, 1.45, 1.05],
        curr_pos=[0.196, 1.72, 1.05],
        board_pos=board_pos,
    )
    assert hit_outside is False

    hit_miss, _, _ = check_dartboard_ccd_3d(
        prev_pos=[0.35, 1.45, 1.05],
        curr_pos=[0.35, 1.72, 1.05],
        board_pos=board_pos,
    )
    assert hit_miss is False

    # Gercek temas bolgesinde sekme sigortasi calismali, ama 12 cm ondeki sekme reddedilmeli
    hit_bounce, _, _ = check_dartboard_ccd_3d(
        prev_pos=[0.0, 1.45, 1.05],
        curr_pos=[0.0, 1.65 - 0.055, 1.05],
        board_pos=board_pos,
        velocity_world=[0.0, 0.2, 0.0],
    )
    assert hit_bounce is True

    hit_far_front, _, _ = check_dartboard_ccd_3d(
        prev_pos=[0.05, 1.50, 0.95],
        curr_pos=[0.05, 1.53, 0.93],
        board_pos=board_pos,
        velocity_world=[0.0, 0.5, -1.0],
    )
    assert hit_far_front is False


# -----------------------------------------------------------------------------
# KATEGORI 4: ENGAGEMENT FSM & DART MANAGER ORKESTRATORU
# -----------------------------------------------------------------------------
def test_dart_engagement_and_manager_lifecycle():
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

    det = DartDetector(model_path=None)
    mgr = DartManager(comm=None, detector=det)
    pre_frame = _make_synthetic_dartboard(cx=320, cy=240, board_r=150)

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


# -----------------------------------------------------------------------------
# KATEGORI 5: DART HUD, PRESENTER & KEYMAP
# -----------------------------------------------------------------------------
def test_dart_hud_presenter_and_keymap():
    hud = DartHUD()
    presenter = DartPresenter(hud)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    hud.record_shot(50, "BULLSEYE")
    hud.record_shot(20, "TRIPLE_RING")
    assert hud.total_shots == 2
    assert hud.total_bullseyes == 1
    assert hud.total_score == 70

    status = DartStatus(
        board_detected=True,
        bbox=(170, 90, 470, 390),
        confidence=0.92,
        distance_m=1.65,
        err_pan_deg=0.1,
        err_tilt_deg=-0.1,
        is_locked=True,
        firing=False,
        is_estop=False,
        lock_ratio=1.0,
        speed_mps=10.0,
        tilt_offset_deg=2.5,
        center_px=(320, 240),
        last_score=50,
        total_score=70,
        last_ring="BULLSEYE",
    )
    rendered = presenter.render(frame.copy(), status=status, fps=30.0)
    assert rendered.shape == frame.shape

    mgr = DartManager(comm=None, detector=DartDetector(model_path=None))
    assert process_key_event(-1, mgr, hud) is False
    assert process_key_event(ord("q"), mgr, hud) is True
    mgr.is_locked = True
    mgr.lidar_valid = False
    process_key_event(ord("y"), mgr, hud)
    assert mgr.engagement.is_active is False
    mgr.lidar_valid = True
    process_key_event(ord("y"), mgr, hud)
    assert mgr.engagement.is_active is True
    process_key_event(ord("n"), mgr, hud)
    assert mgr.engagement.is_active is False
    process_key_event(32, mgr, hud)
    assert mgr.is_estop is True
    process_key_event(32, mgr, hud)
    assert mgr.is_estop is False

    # Yeni challenge tuslari: hedef dilim (1-6, T) ve ruzgar (W/X/Z)
    process_key_event(ord("2"), mgr, hud)
    assert mgr.target_spec.label == "T20" and mgr.target_spec.expected_points == 60
    process_key_event(ord("t"), mgr, hud, input_fn=lambda _: "D16")
    assert mgr.target_spec.label == "D16" and mgr.target_spec.expected_points == 32

    process_key_event(ord("w"), mgr, hud)
    assert abs(mgr.wind_mps - 0.5) < 1e-6
    process_key_event(ord("x"), mgr, hud)
    assert abs(mgr.wind_mps - 0.0) < 1e-6
    process_key_event(ord("x"), mgr, hud)
    assert abs(mgr.wind_mps + 0.5) < 1e-6
    process_key_event(ord("z"), mgr, hud)
    assert mgr.wind_mps == 0.0

    # Bloklamayan T tus giris akisi (Enter, Backspace, Esc, Space)
    process_key_event(ord("t"), mgr, hud)
    assert hud.target_input_active is True
    for ch in ("t", "2", "9"):
        assert process_key_event(ord(ch), mgr, hud) is False
    assert process_key_event(8, mgr, hud) is False
    assert process_key_event(ord("0"), mgr, hud) is False
    assert process_key_event(13, mgr, hud) is False
    assert hud.target_input_active is False
    assert mgr.target_spec.label == "T20"

    process_key_event(ord("t"), mgr, hud)
    assert process_key_event(27, mgr, hud) is False
    assert hud.target_input_active is False

    process_key_event(ord("t"), mgr, hud)
    assert process_key_event(32, mgr, hud) is False
    assert hud.target_input_active is False
    assert mgr.is_estop is True
    process_key_event(32, mgr, hud)
    assert mgr.is_estop is False


def test_dart_estop_double_send_and_no_prespin_before_trigger():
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
    pre_frame = _make_synthetic_dartboard(cx=320, cy=240, board_r=150)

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


def test_dartboard_targets_and_2d_windage():
    # 1. Hedef puan/dilim ayristirma ve 20-dilim 2B puanlama
    assert parse_target_spec("BULL").expected_points == 50
    assert parse_target_spec("60").label == "T20"
    assert parse_target_spec("32").label == "D16"
    assert parse_target_spec("18").label == "S18"
    assert parse_target_spec("INVALID_999") is None
    assert len(PRESET_TARGETS) == 6

    t20 = parse_target_spec("T20")
    assert abs(t20.dx_m) < 1e-6 and t20.dz_m > 0.07
    assert score_board_impact_2d(0.0, 0.0) == (50, "BULLSEYE")
    assert score_board_impact_2d(t20.dx_m, t20.dz_m) == (60, "T20")
    d16 = parse_target_spec("D16")
    assert score_board_impact_2d(d16.dx_m, d16.dz_m) == (32, "D16")
    assert score_board_impact_2d(0.25, 0.0) == (0, "MISS")

    # T20 yukarida oldugu icin goruntu Y koordinati bullseye merkezinden kucuk olmali
    aim_px = target_offset_to_pixel((100, 100, 300, 300), (200, 200), t20.dx_m, t20.dz_m)
    assert aim_px[0] == 200 and aim_px[1] < 170

    # 2. 2B etkin yan ruzgar ILC + telemetri ruzgar ileri beslemesi (mesafeye gore olcekli)
    b = RLBallistics()
    b.record_shot_feedback(vertical_err_m=0.04, dist_m=1.65, horizontal_err_m=0.06, speed_mps=10.0)
    assert b.feedback_tilt_trim_deg < 0.0
    assert b.effective_wind_mps > 0.0
    assert b.feedback_pan_trim_deg < 0.0
    trim_near = b.compute_pan_trim_deg(1.50, speed_mps=10.0)
    trim_far = b.compute_pan_trim_deg(3.00, speed_mps=10.0)
    assert abs(trim_far) > abs(trim_near)
    trim_with_ext_wind = b.compute_pan_trim_deg(2.00, speed_mps=10.0, external_wind_mps=1.5)
    assert trim_with_ext_wind < b.compute_pan_trim_deg(2.00, speed_mps=10.0, external_wind_mps=0.0)


def test_dart_telemetry_logger_writes_csv_and_events(tmp_path):
    """DartTelemetryLogger varsayilan tarihli dizin ve CSV/event yazimini dogrular."""
    import csv
    from turret_dart.dart_manager import DartStatus
    from turret_dart.telemetry import DartTelemetryLogger

    default_dir = DartTelemetryLogger.default_log_dir("2026-11-28")
    assert default_dir.parts[-3:] == ("logs", "turret_dart", "2026-11-28")

    logger = DartTelemetryLogger(output_dir=tmp_path)
    status = DartStatus(
        board_detected=True,
        bbox=(200, 140, 440, 380),
        confidence=0.95,
        distance_m=1.80,
        err_pan_deg=0.10,
        err_tilt_deg=0.08,
        is_locked=True,
        firing=False,
        is_estop=False,
        lock_ratio=1.0,
        speed_mps=10.0,
        tilt_offset_deg=1.45,
        center_px=(320, 260),
        last_score=60,
        total_score=110,
        last_ring="T20",
        target_label="T20",
        wind_mps=-0.5,
        pan_trim_deg=0.32,
        tilt_trim_deg=-0.12,
        lidar_valid=True,
        lidar_strength=1450,
    )
    logger.log_frame(status=status, dt=0.033, fps=30.0)
    logger.log_event("SCORE", "T20:+60")
    logger.close()

    with open(logger.csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["target_label"] == "T20"
    assert rows[0]["last_score"] == "60"
    assert rows[0]["total_score"] == "110"
    assert rows[0]["last_ring"] == "T20"

    with open(logger.events_path, newline="", encoding="utf-8") as efh:
        evt_rows = list(csv.DictReader(efh))
    assert len(evt_rows) == 1
    assert evt_rows[0]["category"] == "SCORE"
