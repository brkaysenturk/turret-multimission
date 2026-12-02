"""
================================================================================
TEST KATEGORISI 2: KUPA AGIZ PERSPEKTIF TESPITI VE 1. MODEL (RL TRACKER)
================================================================================
Kapsam:
- turret_basket.yolo.cup_detector (Dinamik perspektif agiz elipsi standardizasyonu)
- turret_basket.rl_tracker (1. Model PPO gorsel takip cikarimi ve uzak menzil kilit daraltma)
================================================================================
"""

import numpy as np

from turret_basket.config import CONFIG
from turret_basket.yolo.cup_detector import CupDetector
from turret_basket.rl_tracker import RLTracker


def test_basket_rl_tracker_inference():
    """1. Model (RLTracker) PPO cikariminin soft deadband, aksiyon limitleri ve uzak menzil kilit olcegini dogrular."""
    tracker = RLTracker()
    tracker.reset()

    # 1. Merkezdeki hedef (cx=320, cy=240, screen_w=640, screen_h=480)
    d_pan, d_tilt, is_locked = tracker.compute(
        cx=320.0,
        cy=240.0,
        center_x=320.0,
        center_y=240.0,
        screen_w=640,
        screen_h=480,
        distance_m=1.8,
        dt=0.033,
    )
    assert is_locked is True
    assert abs(d_pan) < 0.20
    assert abs(d_tilt) < 0.20

    # 2. Uzakta olan hedef (cx=100, cy=100)
    d_pan_far, d_tilt_far, is_locked_far = tracker.compute(
        cx=100.0,
        cy=100.0,
        center_x=320.0,
        center_y=240.0,
        screen_w=640,
        screen_h=480,
        distance_m=1.8,
        dt=0.033,
    )
    assert is_locked_far is False
    assert abs(d_pan_far) <= CONFIG.hardware.max_step_deg
    assert abs(d_tilt_far) <= CONFIG.hardware.max_step_deg

    # 3. Uzak mesafede kilit penceresinin daraltilmasi (sensor gerektirmez, salt kamera + LiDAR)
    # 1.45m'de cx=332 (err_x_ratio = 12/320 = 0.0375 < 0.045) kilitli iken, 2.30m'de (tol = 0.028) kilitli olmamali
    _, _, locked_near = tracker.compute(
        cx=332.0, cy=240.0, center_x=320.0, center_y=240.0, screen_w=640, screen_h=480, distance_m=1.45
    )
    _, _, locked_far = tracker.compute(
        cx=332.0, cy=240.0, center_x=320.0, center_y=240.0, screen_w=640, screen_h=480, distance_m=2.30
    )
    assert locked_near is True
    assert locked_far is False


def test_cup_mouth_lockon_and_distance_standardization():
    """Gercek CupDetector perspektif agiz elipsini dogrular."""
    det = CupDetector(model_path=None)

    # 1. Standart agiz orani
    assert 0.05 <= det.aim_mouth_ratio <= 0.15
    assert det.aim_mouth_ratio == CONFIG.cup.aim_mouth_ratio
    assert det.aim_mouth_ratio == 0.10

    # 2. Gercek CupDetector.detect uzerinden perspektif agiz standardizasyonu (mock YOLO boxes ile)
    class _Scalar:
        def __init__(self, v):
            self._v = v

        def cpu(self):
            return self

        def item(self):
            return self._v

        def numpy(self):
            return np.array(self._v, dtype=np.float32)

    class _Boxes:
        conf = [_Scalar(0.91)]
        xyxy = [_Scalar([200.0, 100.0, 300.0, 300.0])]

        def __len__(self):
            return 1

    class _Res:
        boxes = _Boxes()

    class _FakeYOLO:
        def predict(self, **kwargs):
            return [_Res()]

    det.model = _FakeYOLO()
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    det_horiz = det.detect(dummy_frame, tilt_deg=0.0)
    det.reset()
    det_steep = det.detect(dummy_frame, tilt_deg=-18.0)
    assert det_horiz.detected and det_steep.detected
    assert det_steep.center_px[1] > det_horiz.center_px[1]

    # 3. Hedef gecici kaybolunca MAX_LOST_FRAMES (8) kadar coasting vermeli, 9. karede lost donmeli
    class _EmptyRes:
        boxes = []

    det.model.predict = lambda **kwargs: [_EmptyRes()]
    for _ in range(det.MAX_LOST_FRAMES):
        c_det = det.detect(dummy_frame, tilt_deg=0.0)
        assert c_det.detected is True and c_det.is_coasting is True
    lost_det = det.detect(dummy_frame, tilt_deg=0.0)
    assert lost_det.detected is False and lost_det.is_coasting is False


def test_basket_rl_tracker_corrupt_json_fallback_and_inflight_damping(tmp_path):
    """Bozuk JSON yedeği, params dict gecisi ve in-flight sonum azalmasi dogrulanir."""
    bad_json = tmp_path / "corrupt_tracker.json"
    bad_json.write_text("{broken json", encoding="utf-8")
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
    assert tr_custom.in_flight_damping == 2.0
    dp1, _, _ = tr_custom.compute(380.0, 240.0, 320.0, 240.0, 640, 480, distance_m=1.8, dt=0.033)
    assert tr_custom._inflight_pan_deg != 0.0
    assert abs(dp1) > 0.0
    # Hedef kaybi durumunda _inflight bellegi sifirlanmali
    tr_custom.on_target_lost()
    assert tr_custom._inflight_pan_deg == 0.0 and tr_custom._inflight_tilt_deg == 0.0

