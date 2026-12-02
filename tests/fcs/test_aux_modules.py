"""Kilit, HUD, firmware durum kodu ve telemetri konsolide testleri."""
import csv
import time
import numpy as np
import pytest

from turret_fcs.camera_thread import CameraThread
from turret_fcs.config import FCSState
from turret_fcs.fcs_manager import FCSManager
from turret_fcs.lock_manager import LockManager
from turret_fcs.telemetry import TelemetryLogger
from turret_fcs.fcs_hud import TurretHUD


def test_lock_hysteresis_and_firmware_states():
    """Kilit histerezisi, vurus olasiligi, atis sonrasi grace period ve HUD/durum kodlarini dogrular."""
    lm = LockManager()
    assert not lm.is_locked
    assert lm.stability_counter == 0

    # 1. Kilitlenme histerezisi (10+ kare kucuk hata)
    for _ in range(12):
        is_locked, counter, hit_prob = lm.update(angular_error_deg=0.8, target_velocity=[0.0, 0.0])
    assert is_locked
    assert counter >= lm.lock_threshold_frames
    assert hit_prob > 50.0

    # 1.5. Histerezis bandinda kilit sayaci dusmemeli
    lm_hyst = LockManager()
    for _ in range(lm_hyst.lock_threshold_frames):
        lm_hyst.update(angular_error_deg=0.5, target_velocity=[0.0, 0.0])
    gate = lm_hyst.compute_dynamic_threshold([0.0, 0.0])
    for _ in range(12):
        locked_hyst, cnt_hyst, _ = lm_hyst.update(
            angular_error_deg=gate + 0.25, target_velocity=[0.0, 0.0]
        )
        assert locked_hyst is True
        assert cnt_hyst == lm_hyst.lock_threshold_frames

    # 1.6. Mesafe duyarli fiziksel kilit kapisi (yakin mesafede genis, uzakta siki)
    thr_15 = lm_hyst.compute_dynamic_threshold([0.0, 0.0], dist_m=1.5)
    thr_20 = lm_hyst.compute_dynamic_threshold([0.0, 0.0], dist_m=2.0)
    thr_30 = lm_hyst.compute_dynamic_threshold([0.0, 0.0], dist_m=3.0)
    assert thr_15 > thr_20 > thr_30
    assert thr_30 == pytest.approx(1.50, abs=0.05)
    assert thr_20 == pytest.approx(2.19, abs=0.05)
    assert thr_15 == pytest.approx(2.75, abs=0.05)

    # 1.7. Tek karelik hafif cikista kilit immediately dusmemeli; buyuk kopmada aninda birakmali
    lm_spike = LockManager()
    for _ in range(lm_spike.lock_threshold_frames):
        lm_spike.update(angular_error_deg=0.4, target_velocity=[0.0, 0.0], dist_m=2.0)
    exit_2m = lm_spike.last_dynamic_threshold + lm_spike.lock_exit_margin_deg
    locked_1f, cnt_1f, _ = lm_spike.update(angular_error_deg=exit_2m + 0.3, target_velocity=[0.0, 0.0], dist_m=2.0)
    assert locked_1f is True
    assert cnt_1f == lm_spike.lock_threshold_frames - 2
    locked_big, cnt_big, _ = lm_spike.update(angular_error_deg=exit_2m + 2.0, target_velocity=[0.0, 0.0], dist_m=2.0)
    assert locked_big is False
    assert cnt_big == 0

    # 2. Atis esnasinda ve hemen sonrasinda grace period: kilit dusmemeli
    lm.update(angular_error_deg=5.0, target_velocity=[0.0, 0.0], is_firing=True)
    assert lm.is_locked

    for _ in range(20):
        is_locked, _, _ = lm.update(angular_error_deg=3.5, target_velocity=[0.0, 0.0])
        assert is_locked, "Grace period esnasinda kilit erken dusmemeli"

    # 3. Grace suresi bitince buyuk hatada kilit dusmeli
    for _ in range(40):
        lm.update(angular_error_deg=4.0, target_velocity=[0.0, 0.0])
    assert not lm.is_locked

    # 4. HUD kutu etiketi ve STM32 protokol durum kodlari
    assert TurretHUD.get_box_label() == "TARGET"
    assert (FCSState.TRACKING, FCSState.LOCKED, FCSState.FIRING, FCSState.ESTOP) == (0, 1, 2, 3)


def test_telemetry_writes_columns(tmp_path):
    """Telemetri CSV kaydinda durum ve geometri sutunlarinin dogru yazildigini dogrular."""
    default_dir = TelemetryLogger.default_log_dir("2026-11-28")
    assert default_dir.parts[-3:] == ("logs", "turret_fcs", "2026-11-28")

    fcs = FCSManager(control_mode="P")
    logger = TelemetryLogger(output_dir=str(tmp_path), filename_prefix="test")
    for i in range(10):
        box = [630 + i, 350, 650 + i, 370]
        fcs.update(box, 640, 360, 1100.0, 1100.0, 0.033, dist_cm=200)
        logger.log_frame(
            0.033, 30, target_detected=True, best_box=box, fcs=fcs,
            pan_cmd=0.1, tilt_cmd=0.05, dist_cm=200, strength=1000,
            fcs_state=0,
        )
    # 2.5. Telemetri event logunda son frame_id yazilmali
    logger.log_frame(0.033, 30, target_detected=False, frame_id=42)
    logger.log_event("SYS", "TEST_EVT")
    logger.close()

    with open(logger.events_path, newline="", encoding="utf-8") as efh:
        evt_rows = list(csv.DictReader(efh))
    assert evt_rows and evt_rows[-1]["frame_id"] == "42"

    with open(logger.csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    # 2.8. Telemetri .meta.json guncel kontrol, RL, kilit ve secici alanlarini icermeli
    import json as _json
    meta = _json.loads(logger.meta_path.read_text(encoding="utf-8"))
    sys_cfg = meta["system_config"]
    assert "vff_enabled" in sys_cfg["control"]
    assert "rl" in sys_cfg and "deadband_pan_deg" in sys_cfg["rl"]
    assert "gate_slow_deg" in sys_cfg["lock"]
    assert sys_cfg["selector"]["acquisition_frames"] >= 1

    for col in (
        "box_w", "box_h", "fire_stage", "range_valid",
        "cmd_pan", "cmd_tilt", "target_detected",
    ):
        assert col in reader.fieldnames
    assert "los_pan_deg" not in reader.fieldnames
    assert "los_tilt_deg" not in reader.fieldnames
    assert "los_pan_rate_deg_s" not in reader.fieldnames
    assert "los_tilt_rate_deg_s" not in reader.fieldnames
    assert "kp_eff_pan" not in reader.fieldnames
    assert "schema_version" not in reader.fieldnames
    assert rows
    assert int(rows[-2]["box_w"]) == 20
    assert int(rows[-2]["box_h"]) == 20
    assert int(rows[-1]["frame_id"]) == 42


def test_camera_thread_device_detection(monkeypatch):
    """CameraThread MSMF ve DirectShow bagimsiz indeksleme ve C270 secimini dogrular."""
    # 1. Coklu kamera durumunda (laptop kamerasi 0, C270 1) hem MSMF hem DirectShow C270'i secmeli
    mock_msmf = ["HD User Facing Camera", "Logi C270 HD WebCam"]
    mock_dshow = ["Logitech HD Webcam C270", "Integrated Camera"]
    monkeypatch.setattr(CameraThread, "_list_msmf_devices", staticmethod(lambda: mock_msmf))
    monkeypatch.setattr(CameraThread, "_list_dshow_devices", staticmethod(lambda: mock_dshow))

    idx_msmf, name_msmf = CameraThread.detect_camera(preferred_name="C270", backend="msmf")
    assert idx_msmf == 1
    assert "c270" in name_msmf.lower()

    idx_dshow, name_dshow = CameraThread.detect_camera(preferred_name="C270", backend="dshow")
    assert idx_dshow == 0
    assert "c270" in name_dshow.lower()

    # Ters sira (C270 0, Laptop kamerasi 1) durumunda MSMF C270 index 0 olmali
    mock_reversed = ["Logitech HD Webcam C270", "Integrated Camera"]
    monkeypatch.setattr(CameraThread, "_list_msmf_devices", staticmethod(lambda: mock_reversed))
    idx_rev, name_rev = CameraThread.detect_camera(preferred_name="C270", backend="msmf")
    assert idx_rev == 0
    assert "c270" in name_rev.lower()

    # 2. wait_for_new=True zaman asiminda duplike kare donmemeli
    import threading

    cam = object.__new__(CameraThread)
    cam.grabbed = True
    cam.frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cam.frame_id = 5
    cam._last_delivered_id = 5
    cam.last_frame_time = time.monotonic()
    cam.new_frame_event = threading.Event()
    cam.lock = threading.Lock()
    ok_t, fr_t, fid_t = cam.read(timeout=0.01, wait_for_new=True, return_id=True)
    assert (ok_t, fr_t, fid_t) == (False, None, 0)


def test_rk4_aerodynamic_drag_ballistics():
    """RK4 aerodinamik drag balistik cozumleyicisini dogrular."""
    from turret_fcs.ballistics import (
        compute_drag_constant,
        compute_rk4_super_elevation,
        compute_rk4_drop,
    )
    k = compute_drag_constant()
    assert 0.020 < k < 0.060, f"Beklenmeyen drag katsayisi: {k}"

    # 2.0 metrede drag vs vakum karsilastirmasi
    theta_rk4, t_rk4 = compute_rk4_super_elevation(2.0, v0=10.0, k=k)
    theta_vac, t_vac = compute_rk4_super_elevation(2.0, v0=10.0, k=0.0)
    assert theta_rk4 > theta_vac
    assert t_rk4 > t_vac
    assert 0.15 < (theta_rk4 - theta_vac) < 0.50

    # 3.0 metrede dikey dusus karsilastirmasi
    drop_drag, _ = compute_rk4_drop(3.0, v0=10.0, k=k)
    drop_vac, _ = compute_rk4_drop(3.0, v0=10.0, k=0.0)
    assert drop_drag > drop_vac
    assert 0.02 < (drop_drag - drop_vac) < 0.06  # 2 ila 6 cm daha fazla dusus


def test_lock_manager_trig_derivative_and_chndtr():
    """LockManager chndtr optimizasyonu ve sec^2 tam turev duzeltmesini dogrular."""
    lm = LockManager()

    # 1. chndtr ile Gauss Marcum Q / Non-central chi-sq hesabi
    p_hit = lm.compute_hit_probability(
        angular_error_deg=0.5,
        target_velocity=[100.0, 50.0],
        dist_m=2.0,
        fx=1100.0,
        fy=1100.0,
        target_pos_deg=(0.0, 0.0),
    )
    assert 0.0 <= p_hit <= 100.0
    assert p_hit > 60.0

    # 2. Tam trigonometrik turev (kamera kenarinda sec^2 duzeltmesi)
    # Merkezde (0 deg): scale = 1.0
    vx_c, vy_c, sp_c = LockManager._compute_angular_speed([200.0, 0.0], 1000.0, 1000.0, target_pos_deg=(0.0, 0.0))
    # Kenarda (+/-24 deg): scale = cos^2(24 deg) ~ 0.8346
    vx_e, vy_e, sp_e = LockManager._compute_angular_speed([200.0, 0.0], 1000.0, 1000.0, target_pos_deg=(24.0, 0.0))

    assert vx_c == pytest.approx(np.degrees(200.0 / 1000.0), abs=1e-4)
    expected_ratio = np.cos(np.radians(24.0)) ** 2
    assert (vx_e / vx_c) == pytest.approx(expected_ratio, abs=1e-4)
    assert (sp_e / sp_c) == pytest.approx(expected_ratio, abs=1e-4)


def test_ballistics_and_camera_thread_runtime_edges(monkeypatch):
    """Balistik target_y/vakum/clamp sinirlari ile CameraThread bayatlik ve arka plan dongusunu dogrular."""
    import cv2
    import threading
    from turret_fcs.ballistics import compute_rk4_super_elevation

    # 1. Yuksek hedef (target_y > 0) hem vakum (k=0) hem drag (k>0) ile daha yuksek aci istemeli
    th_flat_vac, _ = compute_rk4_super_elevation(2.0, v0=10.0, k=0.0, target_y=0.0)
    th_up_vac, t_up_vac = compute_rk4_super_elevation(2.0, v0=10.0, k=0.0, target_y=0.35)
    assert th_up_vac > th_flat_vac and t_up_vac > 0.2

    th_flat_drag, _ = compute_rk4_super_elevation(2.0, v0=10.0, k=0.0346, target_y=0.0)
    th_up_drag, _ = compute_rk4_super_elevation(2.0, v0=10.0, k=0.0346, target_y=0.35, max_iter=1)
    assert th_up_drag > th_flat_drag

    # Erisilemez menzil ve dist_m < 0.20 kirpmasi
    th_unreach, _ = compute_rk4_super_elevation(50.0, v0=10.0, k=0.0)
    assert th_unreach == pytest.approx(44.0)
    th_near_0, _ = compute_rk4_super_elevation(0.01, v0=10.0, k=0.0)
    th_near_20, _ = compute_rk4_super_elevation(0.20, v0=10.0, k=0.0)
    assert th_near_0 == pytest.approx(th_near_20)

    # 2. CameraThread wait_for_new=False bayatlik kapisi + sahte VideoCapture ile _update/isOpened/release
    frames = [
        np.full((8, 8, 3), 10, dtype=np.uint8),
        np.full((8, 8, 3), 20, dtype=np.uint8),
        np.full((8, 8, 3), 30, dtype=np.uint8),
    ]

    class _FakeCap:
        def __init__(self, *args):
            self._open = True
            self._idx = 0
            self.released = False

        def isOpened(self):
            return self._open

        def set(self, *args):
            return True

        def read(self):
            if self._idx < len(frames):
                img = frames[self._idx]
                self._idx += 1
                return True, img
            time.sleep(0.01)
            return False, None

        def release(self):
            self._open = False
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)
    cam = CameraThread(src=0, fps=30)
    try:
        assert cam.isOpened() is True
        ok_n, fr_n, fid_n = cam.read(timeout=0.3, wait_for_new=True, return_id=True)
        assert ok_n is True and fr_n is not None and fid_n >= 1 and cam.current_frame_id >= fid_n

        # Kopya izolasyonu: dis mutasyon dahili buffer'i bozmamali
        fr_n[:] = 255
        ok_c, fr_c = cam.read(timeout=0.3, wait_for_new=False)
        assert ok_c is True and fr_c is not None and int(fr_c[0, 0, 0]) < 255

        # Bayat kare hem read(wait_for_new=False) hem isOpened() (0.60s) tarafindan reddedilmeli
        with cam.lock:
            cam.last_frame_time = time.monotonic() - 1.0
        assert cam.read(timeout=0.3, wait_for_new=False) == (False, None)
        assert cam.isOpened() is False
    finally:
        cam.release()
    assert cam.cap.released is True
    # _thread referans kontrolu (temiz durdurma)
    assert isinstance(cam.lock, type(threading.Lock()))


def test_open_capture_device_uses_integer_backend_and_capture_dataset_avoids_string_api(monkeypatch):
    """open_capture_device backend sabiti olarak string yerine tamsayi kullanmali."""
    import cv2
    from pathlib import Path

    captured_calls = []

    class _DummyCap:
        def __init__(self, *args):
            captured_calls.append(args)

        def isOpened(self):
            return True

        def set(self, *args):
            return True

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", _DummyCap)
    monkeypatch.setattr(CameraThread, "detect_camera", classmethod(lambda cls, backend="msmf": (0, "Mock Camera Name")))

    cap, resolved_src, cam_name = CameraThread.open_capture_device(width=640, height=480, fps=30)
    assert cap.isOpened() is True
    assert resolved_src == 0
    assert cam_name == "Mock Camera Name"
    assert len(captured_calls) == 1
    if len(captured_calls[0]) > 1:
        assert isinstance(captured_calls[0][1], int)

    capture_src = (
        Path(__file__).resolve().parents[2] / "turret_fcs" / "yolo" / "capture_dataset.py"
    ).read_text(encoding="utf-8")
    assert "open_capture_device" in capture_src
    assert "cv2.VideoCapture(cam_idx, cam_api)" not in capture_src


