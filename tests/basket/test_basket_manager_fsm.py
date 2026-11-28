"""
================================================================================
TEST KATEGORISI 4: ANGAJMAN DURUM MAKINESI (FSM) VE BASKET MANAGER ORKESTRATORU
================================================================================
Kapsam:
- turret_basket.engagement (4 asamali SPINUP_ELEVATE -> SETTLE -> FIRING -> RECOVER FSM)
- turret_basket.basket_manager (yasam dongusu, menzil mandali, hedef kaybi histerezisi,
  uzak mesafe kilit daraltma ve tetik aninda ince yatay pan hizalamasi)
================================================================================
"""

import math
import numpy as np

from turret_basket.config import CONFIG
from turret_basket.protocol import STATE_TRACKING, STATE_LOCKED, STATE_FIRING, STATE_ESTOP
from turret_basket.engagement import BasketEngagement
from turret_basket.basket_manager import BasketManager, BasketStatus
from turret_basket.yolo.cup_detector import CupDetector, CupDetection


def test_basket_engagement_fsm():
    """BasketEngagement 4-asamali (SPINUP_ELEVATE -> SETTLE -> FIRING -> RECOVER) atis durum makinesini dogrular."""
    eng = BasketEngagement(spinup_time_s=0.50, settle_time_s=0.25, firing_pulse_s=0.08, recovery_time_s=0.50)

    # 1. Baslangic: Bostayken
    step = eng.update(now=10.0, current_tilt=0.0)
    assert step.is_active is False
    assert step.phase is None
    assert step.cmd_state == STATE_TRACKING

    # 2. Tetikleme (t = 10.0)
    ok, _ = eng.trigger(now=10.0, tilt_at_lock=5.0, fire_speed=4.5, fire_tilt=21.0, super_elevation=21.8)
    assert ok is True
    assert eng.is_active is True

    # 3. Spin-up ve Super-Elevasyon Asamasi (t = 10.30s)
    step = eng.update(now=10.30, current_tilt=5.0)
    assert step.is_active is True
    assert step.phase == "SPINUP_ELEVATE"
    assert step.cmd_state == STATE_LOCKED
    assert step.step_tilt > 0.0

    # 4. Settle / Mekanik Oturma Asamasi (t = 10.60s)
    step = eng.update(now=10.60, current_tilt=21.8)
    assert step.is_active is True
    assert step.phase == "SETTLE"
    assert step.cmd_state == STATE_LOCKED

    # 5. Solenoid Darbe Asamasi (t = 10.78s)
    step = eng.update(now=10.78, current_tilt=21.8)
    assert step.is_active is True
    assert step.phase == "FIRING"
    assert step.cmd_state == STATE_FIRING
    assert step.just_fired is True

    # Ayni asama icinde ikinci cagri (just_fired artik False olmali)
    step2 = eng.update(now=10.80, current_tilt=21.8)
    assert step2.just_fired is False

    # 6. Toparlama Asamasi (t = 11.00s)
    step = eng.update(now=11.00, current_tilt=15.0)
    assert step.is_active is True
    assert step.phase == "RECOVER"
    assert step.cmd_state == STATE_TRACKING

    # 7. Tamamlanma (t = 11.40s)
    step = eng.update(now=11.40, current_tilt=5.0)
    assert step.is_active is False
    assert step.is_finished is True
    assert eng.is_active is False

    # 8. Abort testi
    eng.trigger(now=20.0, tilt_at_lock=0.0, fire_speed=4.0, fire_tilt=20.0, super_elevation=21.0)
    assert eng.is_active is True
    eng.abort()
    assert eng.is_active is False

    # 9. Kapali-cevrim erisim bekleme testi: taret hedef aciya varmadan ateslenmemeli
    eng_cl = BasketEngagement(spinup_time_s=0.50, settle_time_s=0.25, firing_pulse_s=0.08, recovery_time_s=0.50)
    eng_cl.trigger(now=10.0, tilt_at_lock=5.0, fire_speed=4.5, fire_tilt=21.0, super_elevation=22.0)
    assert eng_cl.update(now=10.60, current_tilt=15.0).phase == "SPINUP_ELEVATE"
    assert eng_cl.update(now=10.90, current_tilt=22.0).phase == "SETTLE"
    assert eng_cl.update(now=11.16, current_tilt=22.0).phase == "FIRING"
    assert eng_cl.update(now=11.80, current_tilt=12.0).phase == "RECOVER"
    assert eng_cl.update(now=11.85, current_tilt=5.0).is_finished is True


def test_basket_manager_lifecycle():
    """BasketManager orkestratorunun cevrim adimini, E-Stop ve delta_z geometrisini dogrular."""
    manager = BasketManager(comm=None)
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    status = manager.step(frame=dummy_frame, dt=0.033, now=1.0)
    assert isinstance(status, BasketStatus)
    assert status.is_estop is False
    assert status.firing is False

    # E-Stop Ac / Kapa
    assert manager.toggle_estop() is True
    assert manager.is_estop is True
    assert manager.toggle_estop() is False
    assert manager.is_estop is False

    # delta_z ve egik mesafe (slant range -> sin/cos) geometrisinin gercek BasketManager.step cagrisiyla dogrulanmasi
    from unittest.mock import patch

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

    from turret_basket.rl_ballistics import compute_basket_3d_geometry

    expected_horiz, expected_dz = compute_basket_3d_geometry(
        2.10, -15.0, err_tilt_deg=0.0, target_tilt_hint_deg=tilt_mgr.target_tilt_offset
    )
    assert math.isclose(captured["horiz_dist_m"], expected_horiz, abs_tol=1e-4)
    assert math.isclose(captured["delta_z_m"], expected_dz, abs_tol=1e-4)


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

    # Kilitliyken disaridan mesafe degisse bile dondurulan mesafe korunmali
    manager.last_valid_dist_m = 1.35
    manager.step(dummy_frame, dt=0.033, now=1.033)
    assert manager.dist_m == 1.56
    assert manager.locked_dist_m == 1.56

    manager.reset()
    assert manager.is_locked is False
    assert manager.locked_dist_m is None


def test_basket_manager_real_system_improvements():
    """BasketManager uzerine tasinan 4 gercek sistem iyilestirmesini dogrular."""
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

    det = DummyDetector()
    mgr = BasketManager(comm=None, detector=det)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 1. Uzak mesafede kilit toleransi olceklemesi (1.45m'de 0.95 deg < 1.20 deg kilit sayacini artirir; 2.30m'de 0.95 deg > 0.756 deg azaltir)
    mgr.dist_m = 1.45
    mgr.last_valid_dist_m = 1.45
    mgr.step(frame, dt=0.033, now=1.0)
    assert mgr.lock_counter == 1

    mgr.dist_m = 2.30
    mgr.last_valid_dist_m = 2.30
    mgr.step(frame, dt=0.033, now=1.033)
    assert mgr.lock_counter == 0

    # 2. Hedef kaybi histerezisi (1-9 kare kayipta tracker.rl.act_hist_1 korunur, 10. karede sifirlanir)
    mgr.tracker.rl.act_hist_1 = np.array([0.4, -0.3], dtype=np.float32)
    det.mock_det = CupDetection(detected=False, bbox=None, center_px=None, confidence=0.0, err_pan_deg=0.0, err_tilt_deg=0.0)
    for i in range(9):
        mgr.step(frame, dt=0.033, now=2.0 + i * 0.033)
    assert not np.allclose(mgr.tracker.rl.act_hist_1, 0.0)
    mgr.step(frame, dt=0.033, now=2.35)
    assert np.allclose(mgr.tracker.rl.act_hist_1, 0.0)

    # 3. Tetik aninda (trigger_throw) ince pan hizalama darbesi (pending_pan_trim_deg) ve atis bitisinde tam durum sifirlama
    det.mock_det = CupDetection(
        detected=True,
        bbox=(280, 200, 360, 280),
        center_px=(325, 240),
        confidence=0.92,
        err_pan_deg=0.60,
        err_tilt_deg=0.10,
    )
    mgr.dist_m = 1.60
    mgr.last_valid_dist_m = 1.60
    for i in range(mgr.MAX_LOCK_FRAMES):
        mgr.step(frame, dt=0.033, now=3.0 + i * 0.033)
    assert mgr.is_locked is True
    assert mgr.locked_dist_m == 1.60

    assert mgr.trigger_throw(now=4.0) is False  # lidar_valid=False iken atis reddedilmeli
    mgr.lidar_valid = True
    ok = mgr.trigger_throw(now=4.0)
    assert ok is True
    assert math.isclose(mgr.pending_pan_trim_deg, 0.85 * 0.60, abs_tol=1e-4)

    mgr.step(frame, dt=0.033, now=4.05)
    assert mgr.pending_pan_trim_deg == 0.0
    mgr.step(frame, dt=0.033, now=5.50)
    assert mgr.locked_dist_m is None
    assert mgr.is_locked is False

    # 4. R (reset) cagrisinda dedektor EMA kutusu ve tum filtrelerin temizlenmesi
    det.smooth_box = np.array([100.0, 100.0, 200.0, 200.0])
    mgr.target_lost_counter = 5
    mgr.reset()
    assert det.smooth_box is None
    assert mgr.target_lost_counter == 0


def test_basket_estop_double_send_and_no_prespin_before_trigger():
    """E-Stop'un 2 paket gonderdigini ve [Y] oncesi kilitliyken volanin calismadigini dogrular."""
    class RecordingComm:
        def __init__(self):
            self.tilt_angle = 0.0
            self.distance = 160.0
            self.is_port_open = False
            self.cmds = []

        def send_command(self, d_pan, d_tilt, speed_pwm=0.0, state=STATE_TRACKING):
            self.cmds.append((float(d_pan), float(d_tilt), float(speed_pwm), int(state)))

    class LockedDetector(CupDetector):
        def __init__(self):
            super().__init__(model_path=None)

        def detect(self, frame, tilt_deg=0.0):
            return CupDetection(
                detected=True,
                bbox=(300, 220, 340, 260),
                center_px=(320, 240),
                confidence=0.95,
                err_pan_deg=0.1,
                err_tilt_deg=0.1,
            )

    comm = RecordingComm()
    mgr = BasketManager(comm=comm, detector=LockedDetector())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Kilitlenme [Y] oncesinde volani baslatmamali (STATE_TRACKING, speed_pwm=0)
    for i in range(mgr.MAX_LOCK_FRAMES):
        mgr.step(frame, dt=0.033, now=1.0 + i * 0.033)
    assert mgr.is_locked is True
    assert comm.cmds[-1][2] == 0.0
    assert comm.cmds[-1][3] == STATE_TRACKING

    # [Y] sonrasinda SPINUP_ELEVATE fazinda STATE_LOCKED ve pozitif speed_pwm gonderilmeli
    assert mgr.trigger_throw(now=5.0) is True
    mgr.step(frame, dt=0.033, now=5.10)
    assert comm.cmds[-1][2] > 0.0
    assert comm.cmds[-1][3] == STATE_LOCKED

    # E-Stop aninda ust uste 2 paket STATE_ESTOP gonderilmeli
    comm.cmds.clear()
    assert mgr.toggle_estop() is True
    assert [c[3] for c in comm.cmds] == [STATE_ESTOP, STATE_ESTOP]


def test_basket_lidar_pan_gate_and_median():
    """Pan >= 3.0 deg iken arka plan LiDAR sicramasini reddedip merkezde 3-kare medyan aldigini dogrular."""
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

    # Merkezde 3 okuma: [1.50, 2.90, 1.52] -> medyan 1.52 (arka plan piki reddedilmeli)
    for raw_cm in (140.0, 280.0, 142.0):
        comm.distance = raw_cm
        mgr.step(frame, dt=0.033, now=1.0)
    assert math.isclose(mgr.dist_m, 1.52, abs_tol=1e-4)

    # Hedef namludan 5.0 deg uzaktayken arka plan duvar (3.20 m) kapidan gecmemeli
    det.err_pan = 5.0
    comm.distance = 310.0
    mgr.step(frame, dt=0.033, now=1.1)
    assert math.isclose(mgr.dist_m, 1.52, abs_tol=1e-4)


def test_basket_telemetry_logger_writes_csv_and_events(tmp_path):
    """BasketTelemetryLogger varsayilan tarihli dizin ve CSV/event yazimini dogrular."""
    import csv
    from turret_basket.basket_manager import BasketStatus
    from turret_basket.telemetry import BasketTelemetryLogger

    default_dir = BasketTelemetryLogger.default_log_dir("2026-11-28")
    assert default_dir.parts[-3:] == ("logs", "turret_basket", "2026-11-28")

    logger = BasketTelemetryLogger(output_dir=tmp_path)
    status = BasketStatus(
        cup_detected=True,
        bbox=(280, 200, 360, 280),
        confidence=0.91,
        distance_m=1.65,
        err_pan_deg=0.15,
        err_tilt_deg=-0.05,
        is_locked=True,
        firing=False,
        is_estop=False,
        lock_ratio=1.0,
        speed_mps=5.2,
        tilt_offset_deg=22.4,
        center_px=(320, 240),
        lidar_valid=True,
        lidar_strength=1200,
    )
    logger.log_frame(status=status, dt=0.033, fps=30.0)
    logger.log_event("SHOT", "BASKET_ATTEMPT")
    logger.close()

    with open(logger.csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["cup_detected"] == "1"
    assert rows[0]["is_locked"] == "1"
    assert math.isclose(float(rows[0]["distance_m"]), 1.65, abs_tol=1e-4)

    with open(logger.events_path, newline="", encoding="utf-8") as efh:
        evt_rows = list(csv.DictReader(efh))
    assert len(evt_rows) == 1
    assert evt_rows[0]["category"] == "SHOT"

