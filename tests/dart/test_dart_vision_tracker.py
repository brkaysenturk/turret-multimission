"""Dart Kategori 2: Bullseye CV Tespiti, 20-Dilim Hedef Puanlama & 1. Model RLTracker Testleri."""
from pathlib import Path

import cv2
import numpy as np

from turret_core.models import DEFAULT_TRACKER_POLICY_PATH
from turret_core.rl_tracker import StaticRLTrackerBase
from turret_dart.config import CONFIG
from turret_dart.dartboard_targets import (
    PRESET_TARGETS,
    parse_target_spec,
    score_board_impact_2d,
    target_offset_to_pixel,
)
from turret_dart.rl.dart_tracker_env import DartTrackerEnv
from turret_dart.rl_tracker import (
    DEFAULT_DART_ROTATING_TRACKER_POLICY_PATH,
    DEFAULT_DART_TRACKER_POLICY_PATH,
    RLTracker,
)
from turret_dart.yolo.dart_detector import DartDetector, compute_dartboard_score
from turret_fcs.rl_controller import make_axis_symmetry_masks


def test_dartboard_scoring_and_cv_detector(make_dartboard):
    assert compute_dartboard_score(0.008) == (50, "BULLSEYE")
    assert compute_dartboard_score(0.025) == (25, "OUTER_BULL")
    assert compute_dartboard_score(0.070) == (20, "TRIPLE_RING")
    assert compute_dartboard_score(0.120) == (10, "DOUBLE_RING")
    assert compute_dartboard_score(0.170) == (5, "SINGLE_BOARD")
    assert compute_dartboard_score(0.200) == (0, "MISS")

    det = DartDetector(model_path=None)
    pre = make_dartboard(cx=340, cy=220, board_r=150)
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

    assert tracker.direct_policy is True
    assert Path(tracker.rl.model_path) == DEFAULT_DART_TRACKER_POLICY_PATH
    assert tracker.rl.active_obs_dim == 21
    assert tracker.rl.soft_deadband_enabled is False
    assert tracker.deadband_pan_deg == 0.0
    assert tracker.deadband_tilt_deg == 0.0
    assert tracker.taper_pan_deg == 0.0
    assert tracker.taper_tilt_deg == 0.0
    assert tracker.in_flight_damping == 0.0
    assert tracker.reversal_damping == 1.0
    assert tracker.cmd_accel_pan_deg_s2 == 0.0
    assert tracker.cmd_accel_tilt_deg_s2 == 0.0
    assert tracker.asymmetric_braking is False

    d_pan, d_tilt, locked = tracker.compute(
        cx=320.0, cy=240.0, center_x=320.0, center_y=240.0, screen_w=640, screen_h=480, distance_m=1.65
    )
    assert locked is True
    assert abs(d_pan) < 1e-6
    assert abs(d_tilt) < 1e-6

    d_pan_far, d_tilt_far, locked_far = tracker.compute(
        cx=100.0, cy=100.0, center_x=320.0, center_y=240.0, screen_w=640, screen_h=480, distance_m=1.65
    )
    assert locked_far is False
    assert abs(d_pan_far) <= CONFIG.hardware.max_step_deg
    assert abs(d_tilt_far) <= CONFIG.hardware.max_step_deg

    # Uzak mesafede kilit penceresinin daraltilmasi
    _, _, locked_near = tracker.compute(
        cx=331.0, cy=240.0, center_x=320.0, center_y=240.0, screen_w=640, screen_h=480, distance_m=1.50
    )
    _, _, locked_dist_far = tracker.compute(
        cx=331.0, cy=240.0, center_x=320.0, center_y=240.0, screen_w=640, screen_h=480, distance_m=2.50
    )
    assert locked_near is True
    assert locked_dist_far is False


def test_dartboard_target_specs_and_2d_scoring():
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

    # 20-dilim aci sarmalamasi: 20 etrafi (-8..+8 deg -> 20, -12 deg -> 5, +12 deg -> 1), OBULL, OUTER_RIM, S*, gecersizler
    import math
    for pts_bad in ("0", "23", "61", "T21", ""):
        assert parse_target_spec(pts_bad) is None
    assert parse_target_spec("OBULL").expected_points == 25

    r_single = 0.11  # R_TRIPLE_OUT_M..R_DOUBLE_IN_M arasinda
    for cw_deg, exp_label in ((8.0, "S20"), (352.0, "S20"), (348.0, "S5"), (12.0, "S1")):
        ang = math.radians(cw_deg)
        assert score_board_impact_2d(r_single * math.sin(ang), r_single * math.cos(ang))[1] == exp_label
    assert score_board_impact_2d(0.0, 0.023)[1] == "OBULL"
    assert score_board_impact_2d(0.0, 0.165) == (0, "OUTER_RIM")


def test_dart_detector_fusion_coasting_impact_guards_and_tracker_edges(make_dartboard, tmp_path):
    """YOLO+CV fuzonu, coasting, detect_impact korumalari ve Dart RLTracker yedeklerini dogrular."""
    det = DartDetector(model_path=None)
    pre = make_dartboard(cx=320, cy=240, board_r=150)

    class _Tensor:
        def __init__(self, v):
            self._v = v

        def cpu(self):
            return self

        def item(self):
            return self._v

        def numpy(self):
            return np.array(self._v, dtype=np.float32)

    class _Boxes:
        conf = [_Tensor(0.88)]
        xyxy = [_Tensor([165.0, 85.0, 475.0, 395.0])]

        def __len__(self):
            return 1

    class _YOLO:
        def __init__(self, has_box=True):
            self.has_box = has_box

        def predict(self, **kwargs):
            return [type("R", (), {"boxes": _Boxes() if self.has_box else []})()]

    # YOLO + CV fuzyonu
    det.model = _YOLO(has_box=True)
    fused = det.detect(pre)
    assert fused.detected is True and fused.confidence >= 0.88

    # Bos kare + tahmin yok -> coasting (8 kare), 9. karede lost
    det.model = _YOLO(has_box=False)
    blank = np.full((480, 640, 3), 200, dtype=np.uint8)
    for _ in range(det.MAX_LOST_FRAMES):
        c = det.detect(blank)
        assert c.detected is True and c.is_coasting is True
    assert det.detect(blank).detected is False

    # detect_impact() korumaları: None, boyut uyusmazligi, kucuk ROI, ayni kare -> MISS
    assert det.detect_impact(None, pre, (170, 90, 470, 390)).hit_detected is False
    assert det.detect_impact(pre, pre[:200, :200], (170, 90, 470, 390)).hit_detected is False
    assert det.detect_impact(pre, pre, (100, 100, 102, 102)).hit_detected is False
    same_res = det.detect_impact(pre, pre.copy(), (170, 90, 470, 390), bullseye_px=(320, 240))
    assert same_res.hit_detected is False and same_res.ring_name == "MISS"

    # RLTracker bozuk JSON yedegi + params override + in_flight damping (geriye donuk uyumluluk)
    bad_json = tmp_path / "bad_dart_tracker.json"
    bad_json.write_text("{corrupt", encoding="utf-8")
    tr_bad = RLTracker(params_path=str(bad_json))
    assert tr_bad.direct_policy is False
    assert Path(tr_bad.rl.model_path) == DEFAULT_TRACKER_POLICY_PATH
    assert tr_bad.in_flight_damping > 0.0

    tr_custom = RLTracker(
        params={
            "in_flight_damping": 2.0,
            "taper_pan_deg": 0.0,
            "taper_tilt_deg": 0.0,
            "deadband_pan_deg": 0.0,
            "deadband_tilt_deg": 0.0,
            "cmd_accel_pan_deg_s2": 0.0,
            "cmd_accel_tilt_deg_s2": 0.0,
            "reversal_damping": 1.0,
        }
    )
    assert tr_custom.direct_policy is False
    dp, _, _ = tr_custom.compute(380.0, 240.0, 320.0, 240.0, 640, 480, distance_m=1.65, dt=0.033)
    assert dp != 0.0 and tr_custom._inflight_pan_deg != 0.0
    tr_custom.on_target_lost()
    assert tr_custom._inflight_pan_deg == 0.0 and tr_custom._inflight_tilt_deg == 0.0


def test_dart_tracker_policy_npz_symmetry_fire_trigger_and_env():
    """Saf 21-D dart_tracker_policy.npz yapisi, Z_2 x Z_2 simetrisi, 27-D Fire Policy ve DartTrackerEnv dogrulanir."""
    assert DEFAULT_DART_TRACKER_POLICY_PATH.exists()
    with np.load(DEFAULT_DART_TRACKER_POLICY_PATH, allow_pickle=False) as data:
        assert str(data["arch"].item()) == "equivariant_film_v1"
        assert data["obs_dim"].tolist() == [21]
        assert data["act_dim"].tolist() == [2]
        assert bool(data["symmetric"].item()) is True
        assert "has_fire_head" not in data
        assert "fire_w1" not in data

    # 1. Z_2 x Z_2 Pan/Tilt ayna simetrisi
    tr_r = RLTracker()
    tr_l = RLTracker()
    tr_u = RLTracker()
    tr_d = RLTracker()
    dp_r, dt_r, _ = tr_r.compute(760.0, 440.0, 640.0, 360.0, 1280, 720, distance_m=1.8, dt=0.032)
    dp_l, dt_l, _ = tr_l.compute(520.0, 440.0, 640.0, 360.0, 1280, 720, distance_m=1.8, dt=0.032)
    dp_u, dt_u, _ = tr_u.compute(760.0, 280.0, 640.0, 360.0, 1280, 720, distance_m=1.8, dt=0.032)
    dp_d, dt_d, _ = tr_d.compute(520.0, 280.0, 640.0, 360.0, 1280, 720, distance_m=1.8, dt=0.032)
    assert np.isclose(dp_l, -dp_r, atol=1e-5)
    assert np.isclose(dt_l, dt_r, atol=1e-5)
    assert np.isclose(dp_u, dp_r, atol=1e-5)
    assert np.isclose(dt_u, -dt_r, atol=1e-5)
    assert np.isclose(dp_d, -dp_r, atol=1e-5)
    assert np.isclose(dt_d, -dt_r, atol=1e-5)

    # 2. 27-D Bagimsiz Fire Policy Klein-4 degismezligi ve durum davranisi
    assert tr_r.has_standalone_fire is True
    m_p, m_t, m_pt = make_axis_symmetry_masks(21)
    tr_r.set_fire_context(target_radius_m=0.015, dist_m=1.8, speed_mps=11.7, det_conf=0.92, shot_unc=0.50)

    trig_off, prob_off = tr_r.predict_fire()
    assert isinstance(trig_off, bool) and isinstance(prob_off, float)
    assert 0.0 <= prob_off <= 1.0
    assert trig_off is False  # Uzak hedef (760, 440) -> ates etmemeli

    obs_ref = tr_r._last_obs_21.copy()
    for mask in (m_p, m_t, m_pt):
        tr_r._last_obs_21 = obs_ref * mask
        _, prob_m = tr_r.predict_fire()
        assert np.isclose(prob_m, prob_off, atol=1e-6)

    # Merkezde kararli kilit -> atesleme olasiligi yukselmeli ve tetiklemeli; dusuk guvende beklemeli
    tr_center = RLTracker()
    tr_center.set_fire_context(target_radius_m=0.015, dist_m=1.8, speed_mps=11.7, det_conf=0.95, shot_unc=0.35)
    for _ in range(30):
        tr_center.compute(640.0, 360.0, 640.0, 360.0, 1280, 720, distance_m=1.8, dt=0.032)
    trig_on, prob_on = tr_center.predict_fire()
    assert prob_on > prob_off
    assert trig_on is True
    assert tr_center.last_fire_prob == prob_on

    tr_center.set_fire_context(det_conf=0.28)
    trig_blur, prob_blur = tr_center.predict_fire()
    assert prob_blur < prob_on
    assert trig_blur is False

    tr_center.reset()
    assert tr_center.predict_fire() == (False, 0.0)
    assert tr_center.last_fire_prob == 0.0

    # 3. direct_policy=True params verilse bile baypas etmeli
    tr_zw = StaticRLTrackerBase(
        model_path=str(DEFAULT_DART_TRACKER_POLICY_PATH),
        params={"in_flight_damping": 2.5, "deadband_pan_deg": 0.5, "taper_pan_deg": 2.0},
        direct_policy=True,
    )
    assert tr_zw.in_flight_damping == 0.0
    assert tr_zw.deadband_pan_deg == 0.0
    assert tr_zw.rl.soft_deadband_enabled is False

    # 4. DartTrackerEnv 3-D eylem + circular_spin ortami
    env = DartTrackerEnv(enable_randomization=False, max_steps=40)
    obs, _ = env.reset(seed=7, options={"trajectory_type": "circular_spin"})
    assert obs.shape == (30,)
    assert env.action_space.shape == (3,)
    obs2, rew, term, trunc, info = env.step(np.array([0.1, 0.05, -0.8], dtype=np.float32))
    assert obs2.shape == (30,)
    assert np.isfinite(rew)
    assert info["trajectory_type"] == "circular_spin"
    assert term is False and trunc is False
    env.close()


def test_dart_rl_tracker_zero_oracle_motion_autoswitch():
    """Sifir oracle tahta-bagil gorsel hiz dedektoru ve statik/donen otomatik gecisi dogrular."""
    import math

    # 1. Varsayilan cift model yuklemesi + baslangicta statik mod
    tracker = RLTracker()
    assert DEFAULT_DART_ROTATING_TRACKER_POLICY_PATH.exists()
    assert tracker._rotating_tracker is not None
    assert tracker.is_rotating_mode is False

    # 2. Statik T20 hedefte kamera ego-pan/tilt hareketine ragmen statik mod korunmali
    board_r = 120.0
    rel_dx = 0.0
    rel_dy = -50.0
    for step_idx in range(20):
        bx = 640.0 + 18.0 * math.sin(0.3 * step_idx)
        by = 360.0 + 12.0 * math.cos(0.25 * step_idx)
        mode = tracker.update_target_motion(
            aim_px=(bx + rel_dx, by + rel_dy),
            board_center_px=(bx, by),
            board_radius_px=board_r,
            dt=0.032,
        )
        assert mode is False

    # 3. Ani 1-karelik dilim sicramasi (BULL -> T20) yanlis tetikleme yapmamali
    tracker.update_target_motion((640.0, 360.0), (640.0, 360.0), board_r, dt=0.032)
    tracker.update_target_motion((640.0, 360.0 - 50.0), (640.0, 360.0), board_r, dt=0.032)
    assert tracker.is_rotating_mode is False

    # 4. 30 deg/s donen T20 hedefte <= 10 karede rotating moda gecmeli, compute + fire uretmeli
    omega_rad_s = math.radians(30.0)
    t20_r_px = 50.0
    entered = False
    theta = 0.0
    for _ in range(10):
        theta += omega_rad_s * 0.032
        ax = 640.0 + t20_r_px * math.sin(theta)
        ay = 360.0 - t20_r_px * math.cos(theta)
        if tracker.update_target_motion((ax, ay), (640.0, 360.0), board_r, dt=0.032):
            entered = True
            break
    assert entered is True
    assert tracker.is_rotating_mode is True

    dp, dt_s, _ = tracker.compute(650.0, 320.0, 640.0, 360.0, 1280, 720, distance_m=1.65, dt=0.032)
    assert math.isfinite(dp) and math.isfinite(dt_s)
    trig, prob = tracker.predict_fire()
    assert isinstance(trig, bool) and (0.0 <= prob <= 1.0)

    # Donus durdugunda <= 15 karede statik moda geri donmeli
    exited = False
    still_x = 640.0 + t20_r_px * math.sin(theta)
    still_y = 360.0 - t20_r_px * math.cos(theta)
    for _ in range(15):
        if not tracker.update_target_motion((still_x, still_y), (640.0, 360.0), board_r, dt=0.032):
            exited = True
            break
    assert exited is True
    assert tracker.is_rotating_mode is False

    # 5. Tek model acikca verildiginde oto-gecis kapali kalmali
    single = RLTracker(model_path=str(DEFAULT_DART_TRACKER_POLICY_PATH))
    assert single._rotating_tracker is None
    assert single.update_target_motion((690.0, 360.0), (640.0, 360.0), board_r, dt=0.032) is False

    # 6. 1-3 px bbox gurultusunda statik tahtada 0/120 sahte tetikleme + BULL->OBULL + bumpless + on_target_lost
    rng = np.random.default_rng(42)
    for noise_px in (1.0, 2.5, 3.0):
        tr_n = RLTracker()
        false_hits = 0
        for _ in range(120):
            ax = 640.0 + float(rng.normal(0.0, noise_px))
            ay = 360.0 - 0.52 * 80.0 + float(rng.normal(0.0, noise_px))
            bx = 640.0 + float(rng.normal(0.0, 0.5 * noise_px))
            by = 360.0 + float(rng.normal(0.0, 0.5 * noise_px))
            if tr_n.update_target_motion((ax, ay), (bx, by), 80.0, dt=0.033):
                false_hits += 1
        assert false_hits == 0

    # Kucuk dilim gecisi (BULL -> OBULL < 0.20) sahte donen mod tetiklememeli
    tr_s = RLTracker()
    tr_s.update_target_motion((640.0, 360.0), (640.0, 360.0), 120.0, dt=0.033)
    tr_s.reset_motion_detector()
    for _ in range(12):
        assert tr_s.update_target_motion((640.0, 360.0 - 15.0), (640.0, 360.0), 120.0, dt=0.033) is False

    # Statik -> donen bumpless gecis (tamponlar korunmali) ve on_target_lost() _is_rotating_mode=False
    tr_b = RLTracker()
    tr_b.compute(680.0, 340.0, 640.0, 360.0, 1280, 720, distance_m=1.65, dt=0.033)
    tr_b._sync_controller_state(tr_b.rl, tr_b._rotating_tracker.rl)
    assert np.allclose(tr_b._rotating_tracker.rl.act_hist_1, tr_b.rl.act_hist_1)
    th_b = 0.0
    for _ in range(10):
        th_b += math.radians(35.0) * 0.033
        tr_b.update_target_motion(
            (640.0 + 60.0 * math.sin(th_b), 360.0 - 60.0 * math.cos(th_b)),
            (640.0, 360.0),
            120.0,
            dt=0.033,
        )
    assert tr_b.is_rotating_mode is True
    tr_b.on_target_lost()
    assert tr_b.is_rotating_mode is False


def test_dart_standalone_27d_fire_policy_runtime():
    """27-D sifir-oracle bagimsiz fire politikasinin DartTracker ve DartManager icinde aktifligini dogrular."""
    from turret_dart.dart_manager import DartManager
    from turret_dart.rl_fire import DEFAULT_DART_FIRE_POLICY_PATH

    assert DEFAULT_DART_FIRE_POLICY_PATH.exists()
    tr = RLTracker()
    assert tr.has_standalone_fire is True
    assert tr._rotating_tracker is not None
    assert tr._rotating_tracker.has_standalone_fire is False

    mgr = DartManager(comm=object(), detector=object(), ballistics=object())
    assert mgr.tracker.has_standalone_fire is True

    tr_no_fire = RLTracker(load_fire_policy=False)
    assert tr_no_fire.has_standalone_fire is False
    assert tr_no_fire.predict_fire() == (False, 0.0)
