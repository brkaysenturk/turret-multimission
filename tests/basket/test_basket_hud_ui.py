"""
================================================================================
TEST KATEGORISI 5: BASKET HUD, PRESENTER VE KLAVYE OLAY YONETIMI (KEYMAP)
================================================================================
Kapsam:
- turret_basket.basket_hud (Skor tablosu, kilit bari, PRE_AIM/READY/ARMED paneli)
- turret_basket.presenter (OpenCV HUD katmani cizimi)
- turret_basket.keymap (Y, N, R, SPACE, Q klavye tuslarinin BasketManager entegrasyonu)
================================================================================
"""

import numpy as np

from turret_basket.basket_manager import BasketManager, BasketStatus
from turret_basket.basket_hud import BasketHUD
from turret_basket.presenter import BasketPresenter
from turret_basket.keymap import process_key_event


def test_basket_hud_and_presenter():
    """BasketHUD ve BasketPresenter faz bazli render katmanlarinin calismasini dogrular."""
    hud = BasketHUD()
    presenter = BasketPresenter(hud)

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 1. Scanning durumu
    status_scan = BasketStatus(
        cup_detected=False,
        bbox=None,
        confidence=0.0,
        distance_m=1.45,
        err_pan_deg=0.0,
        err_tilt_deg=0.0,
        is_locked=False,
        firing=False,
        is_estop=False,
        lock_ratio=0.0,
        speed_mps=4.4,
        tilt_offset_deg=21.8,
    )
    out1 = presenter.render(dummy_frame.copy(), status=status_scan, fps=30.0)
    assert out1.shape == dummy_frame.shape
    assert out1.sum() > 0

    # 2. READY durumu (firing=False, is_ready=True -> combat panel acik kalmali)
    status_ready = BasketStatus(
        cup_detected=True,
        bbox=(200, 150, 440, 350),
        confidence=0.95,
        distance_m=1.80,
        err_pan_deg=0.2,
        err_tilt_deg=0.1,
        is_locked=True,
        firing=False,
        is_estop=False,
        lock_ratio=1.0,
        speed_mps=4.5,
        tilt_offset_deg=22.0,
        eng_phase="READY",
        is_ready=True,
        is_armed=False,
    )
    out2 = presenter.render(dummy_frame.copy(), status=status_ready, fps=30.0)
    assert out2.shape == dummy_frame.shape
    assert out2.sum() > 0
    assert not np.array_equal(out1, out2)

    # PRE_AIM ve ARMED gorselleri READY'den farkli olmali
    status_pre = BasketStatus(
        cup_detected=True,
        bbox=(200, 150, 440, 350),
        confidence=0.95,
        distance_m=1.80,
        err_pan_deg=0.2,
        err_tilt_deg=0.1,
        is_locked=True,
        firing=False,
        is_estop=False,
        lock_ratio=1.0,
        speed_mps=4.5,
        tilt_offset_deg=22.0,
        eng_phase="PRE_AIM",
        is_ready=False,
        is_armed=False,
    )
    out_pre = presenter.render(dummy_frame.copy(), status=status_pre, fps=30.0)
    assert not np.array_equal(out2, out_pre)

    # 2b. Ozel center_px konumu varsayilan nisan noktasindan farkli piksel cizmeli
    status_default_aim = BasketStatus(
        cup_detected=True,
        bbox=(200, 100, 300, 200),
        confidence=0.90,
        distance_m=1.80,
        err_pan_deg=0.0,
        err_tilt_deg=0.0,
        is_locked=False,
        firing=False,
        is_estop=False,
        lock_ratio=0.5,
        speed_mps=4.4,
        tilt_offset_deg=21.0,
        center_px=None,
    )
    status_custom_aim = BasketStatus(
        cup_detected=True,
        bbox=(200, 100, 300, 200),
        confidence=0.90,
        distance_m=1.80,
        err_pan_deg=0.0,
        err_tilt_deg=0.0,
        is_locked=False,
        firing=False,
        is_estop=False,
        lock_ratio=0.5,
        speed_mps=4.4,
        tilt_offset_deg=21.0,
        center_px=(235, 130),
    )
    out_default = presenter.render(dummy_frame.copy(), status=status_default_aim, fps=30.0)
    out_custom = presenter.render(dummy_frame.copy(), status=status_custom_aim, fps=30.0)
    assert not np.array_equal(out_custom, out_default)
    assert out_custom[126:135, 231:240].sum() > 0

    # 3. Skor tablosu
    hud.record_shot(is_basket=True)
    assert hud.total_shots == 1
    assert hud.total_baskets == 1


def test_basket_keymap_events():
    """Basket keymap tus isleyicisinin dogrudan BasketManager ile entegrasyonunu dogrular."""
    manager = BasketManager(comm=None)
    hud = BasketHUD()

    # 1. Tus basilmadi (-1)
    exit_req = process_key_event(key_code=-1, manager=manager, hud=hud)
    assert exit_req is False

    # 2. Cikis (Q)
    exit_req = process_key_event(key_code=ord("q"), manager=manager, hud=hud)
    assert exit_req is True

    # 3. Y (Kilitli degilken atis reddedilmeli)
    manager.is_locked = False
    process_key_event(key_code=ord("y"), manager=manager, hud=hud, now=1.0)
    assert manager.engagement.is_active is False
    assert any("CANNOT FIRE" in msg for msg, _ in hud.event_logs)

    # 4. Y (Kilitliyken ama lidar_valid=False iken reddedilmeli, lidar_valid=True ile ARMED baslamali)
    manager.is_locked = True
    manager.lidar_valid = False
    process_key_event(key_code=ord("y"), manager=manager, hud=hud, now=1.0)
    assert manager.engagement.is_active is False
    manager.lidar_valid = True
    process_key_event(key_code=ord("y"), manager=manager, hud=hud, now=1.0)
    assert manager.engagement.is_active is True and manager.engagement.phase == "ARMED"

    # 5. N (Atisi iptal et -> RECOVER unwind + cooldown)
    process_key_event(key_code=ord("n"), manager=manager, hud=hud, now=1.1)
    assert manager.engagement.is_cancelling is True and manager.engagement.phase == "RECOVER"
    assert manager.is_locked is False
    assert manager.engagement.is_in_cooldown(1.5) is True

    # 6. SPACE (E-Stop mandallama)
    process_key_event(key_code=32, manager=manager, hud=hud)
    assert manager.is_estop is True
    assert manager.engagement.is_active is False
    process_key_event(key_code=32, manager=manager, hud=hud)
    assert manager.is_estop is False

    # 7. R (Reset)
    manager.lock_counter = 10
    process_key_event(key_code=ord("r"), manager=manager, hud=hud)
    assert manager.lock_counter == 0
