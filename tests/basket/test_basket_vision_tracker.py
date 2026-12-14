"""
================================================================================
TEST KATEGORISI 2: KUPA AGIZ PERSPEKTIF TESPITI VE 1. MODEL (RL TRACKER)
================================================================================
Kapsam:
- turret_basket.yolo.cup_detector (Dinamik perspektif agiz elipsi standardizasyonu)
- turret_basket.rl_tracker (1. Model PPO gorsel takip cikarimi ve uzak menzil kilit daraltma)
================================================================================
"""

from pathlib import Path

import numpy as np

from turret_basket.config import CONFIG
from turret_basket.rl_tracker import DEFAULT_CUP_TRACKER_POLICY_PATH, RLTracker
from turret_basket.yolo.cup_detector import CupDetector
from turret_core.models import DEFAULT_TRACKER_POLICY_PATH
from turret_core.rl_tracker import StaticRLTrackerBase


def test_basket_rl_tracker_inference():
    """1. Model (RLTracker) varsayilan dogrudan politika modunu, 21-D cikis limitlerini ve uzak menzil kilit olcegini dogrular."""
    tracker = RLTracker()
    tracker.reset()

    assert tracker.direct_policy is True
    assert Path(tracker.rl.model_path) == DEFAULT_CUP_TRACKER_POLICY_PATH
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

    # 1. Merkezdeki hedef (cx=320, cy=240, screen_w=640, screen_h=480) -> tam 0.0000 cikis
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
    assert abs(d_pan) < 1e-6
    assert abs(d_tilt) < 1e-6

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
    assert tr_custom.in_flight_damping == 2.0
    dp1, _, _ = tr_custom.compute(380.0, 240.0, 320.0, 240.0, 640, 480, distance_m=1.8, dt=0.033)
    assert tr_custom._inflight_pan_deg != 0.0
    assert abs(dp1) > 0.0
    # Hedef kaybi durumunda _inflight bellegi sifirlanmali
    tr_custom.on_target_lost()
    assert tr_custom._inflight_pan_deg == 0.0 and tr_custom._inflight_tilt_deg == 0.0


def test_cup_tracker_policy_npz_artifact_and_symmetry():
    """cup_tracker_policy.npz yapisi, Z_2 x Z_2 simetrisi ve dogrudan politika davranisi dogrulanir."""
    assert DEFAULT_CUP_TRACKER_POLICY_PATH.exists()
    with np.load(DEFAULT_CUP_TRACKER_POLICY_PATH, allow_pickle=False) as data:
        assert str(data["arch"].item()) == "equivariant_film_v1"
        assert data["obs_dim"].tolist() == [21]
        assert data["act_dim"].tolist() == [2]
        assert bool(data["symmetric"].item()) is True
        assert "has_fire_head" not in data

    # 1. Z_2 x Z_2 ayna simetrisi (sag/sol ve yukari/asagi tersleme)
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

    # 2. direct_policy=True, params verilse bile tum sarmalayicilari ve fine_p/fine_t'yi baypas etmeli
    tr_zw = StaticRLTrackerBase(
        model_path=str(DEFAULT_CUP_TRACKER_POLICY_PATH),
        params={"in_flight_damping": 2.5, "deadband_pan_deg": 0.5, "taper_pan_deg": 2.0},
        direct_policy=True,
    )
    assert tr_zw.in_flight_damping == 0.0
    assert tr_zw.deadband_pan_deg == 0.0
    assert tr_zw.taper_pan_deg == 0.0
    assert tr_zw.rl.soft_deadband_enabled is False
    assert not hasattr(tr_zw, "_has_fire_head")

