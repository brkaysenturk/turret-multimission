"""Dart Kategori 5: DartHUD, DartPresenter ve Operator Keymap Testleri."""
import numpy as np

from turret_dart.dart_hud import DartHUD
from turret_dart.dart_manager import DartManager, DartStatus
from turret_dart.keymap import process_key_event
from turret_dart.presenter import DartPresenter
from turret_dart.yolo.dart_detector import DartDetector


def test_dart_hud_presenter_and_keymap():
    hud = DartHUD()
    presenter = DartPresenter(hud)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    hud.record_shot(50, "BULLSEYE")
    hud.record_shot(20, "TRIPLE_RING")
    assert hud.total_shots == 2
    assert hud.total_bullseyes == 1
    assert hud.total_score == 70

    status_locked = DartStatus(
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
    rendered_locked = presenter.render(frame.copy(), status=status_locked, fps=30.0)
    assert rendered_locked.shape == frame.shape
    assert rendered_locked.sum() > 0

    status_searching = DartStatus(
        board_detected=False,
        bbox=None,
        confidence=0.0,
        distance_m=1.65,
        err_pan_deg=0.0,
        err_tilt_deg=0.0,
        is_locked=False,
        firing=False,
        is_estop=False,
        lock_ratio=0.0,
        speed_mps=10.0,
        tilt_offset_deg=2.5,
        wind_mps=1.5,
    )
    rendered_searching = presenter.render(frame.copy(), status=status_searching, fps=30.0, show_wind=True)
    assert rendered_searching.sum() > 0
    assert not np.array_equal(rendered_locked, rendered_searching)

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
