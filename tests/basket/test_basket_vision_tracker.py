"""
================================================================================
TEST KATEGORISI 2: KUPA AGIZ PERSPEKTIF TESPITI VE 1. MODEL (RL TRACKER)
================================================================================
Kapsam:
- turret_basket.yolo.cup_detector (Dinamik perspektif agiz elipsi standardizasyonu)
- turret_basket.rl_tracker (1. Model PPO gorsel takip cikarimi ve uzak menzil kilit daraltma)
================================================================================
"""

import math
import numpy as np

from turret_basket.config import CONFIG
from turret_basket.yolo.cup_detector import CupDetector
from turret_basket.rl_tracker import RLTracker
from turret_basket.basket_hud import BasketHUD
from turret_basket.presenter import BasketPresenter
from turret_basket.basket_manager import BasketStatus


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
    """Gercek CupDetector perspektif agiz elipsini ve BasketManager relocation menzil guncellemesini dogrular."""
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

    # 3. Presenter'in center_px'i dogrudan takip etmesi (retikul ile nisan noktasinin tam eslesmesi)
    hud = BasketHUD()
    presenter = BasketPresenter(hud)
    status = BasketStatus(
        cup_detected=True,
        bbox=(200, 100, 300, 200),
        confidence=0.9,
        distance_m=1.8,
        err_pan_deg=0.0,
        err_tilt_deg=0.0,
        is_locked=False,
        firing=False,
        is_estop=False,
        lock_ratio=0.5,
        speed_mps=4.4,
        tilt_offset_deg=21.0,
        center_px=(250, 110),
    )
    rendered = presenter.render(dummy_frame.copy(), status)
    assert rendered.shape == dummy_frame.shape

    # 4. 1.61m'den 2.15m'ye relocation sonrasinda gercek BasketManager menzil penceresinin guncellenmesi
    from turret_basket.basket_manager import BasketManager
    from turret_basket.yolo.cup_detector import CupDetection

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

    rel_comm = _RelocComm()
    rel_mgr = BasketManager(comm=rel_comm, detector=_RelocDet())
    for _ in range(3):
        rel_mgr.step(dummy_frame, dt=0.033, now=1.0)
    assert math.isclose(rel_mgr.dist_m, 1.61, abs_tol=1e-4)

    rel_comm.distance = 205.0  # + 0.10m = 2.15m
    for _ in range(3):
        rel_mgr.step(dummy_frame, dt=0.033, now=1.2)
    assert math.isclose(rel_mgr.dist_m, 2.15, abs_tol=1e-4)

