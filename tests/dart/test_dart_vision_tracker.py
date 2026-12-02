"""Dart Kategori 2: Bullseye CV Tespiti, 20-Dilim Hedef Puanlama & 1. Model RLTracker Testleri."""
import cv2
import numpy as np

from turret_dart.config import CONFIG
from turret_dart.dartboard_targets import (
    PRESET_TARGETS,
    parse_target_spec,
    score_board_impact_2d,
    target_offset_to_pixel,
)
from turret_dart.rl_tracker import RLTracker
from turret_dart.yolo.dart_detector import DartDetector, compute_dartboard_score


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

    # RLTracker bozuk JSON yedegi + params override + in_flight damping
    bad_json = tmp_path / "bad_dart_tracker.json"
    bad_json.write_text("{corrupt", encoding="utf-8")
    tr_bad = RLTracker(params_path=str(bad_json))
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
    dp, _, _ = tr_custom.compute(380.0, 240.0, 320.0, 240.0, 640, 480, distance_m=1.65, dt=0.033)
    assert dp != 0.0 and tr_custom._inflight_pan_deg != 0.0
    tr_custom.on_target_lost()
    assert tr_custom._inflight_pan_deg == 0.0 and tr_custom._inflight_tilt_deg == 0.0
