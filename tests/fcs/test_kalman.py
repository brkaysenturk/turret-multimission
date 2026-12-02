"""Kalman filtresi: yakinsama, ego telafisi, aykiri deger reddi ve olu bolge konsolide testleri."""
import pytest
import numpy as np

from turret_fcs.config import CONFIG
from turret_fcs.kalman_filter import KalmanFilter


def _constant(kf, speed_px_s, frames, dt=0.033, x0=640.0):
    step = speed_px_s * dt
    for i in range(frames):
        kf.update((x0 + step * i, 360.0), dt=dt)


def test_kalman_convergence_lead_and_dt_normalization():
    """Kalman baslatma, sabit hiz yakinsamasi, onleme kestirimi ve degisken dt normalizasyonunu dogrular."""
    kf = KalmanFilter()
    assert not kf.initialized

    # 1. Ilk olcumle baslatma
    px, py, vx, vy = kf.update((640.0, 360.0), dt=0.033)
    assert kf.initialized
    assert (px, py, vx, vy) == pytest.approx((640.0, 360.0, 0.0, 0.0))

    # 2. Sabit hiz yakinsamasi (100 px/s)
    _constant(kf, 100.0, 61)
    assert kf.raw_vx == pytest.approx(100.0, rel=0.03)
    assert kf.smooth_vx == pytest.approx(100.0, rel=0.03)

    # 3. Hiz ve onleme hesabi (100 px/s gercek hedef hizina karsi)
    vel_x, vel_y = kf.get_velocity()
    assert vel_x == pytest.approx(100.0, rel=0.03)
    assert vel_y == pytest.approx(0.0)

    # 4. Duzensiz dt orneklemesinde zaman normalizasyonu (200 px/s)
    kf_uneven = KalmanFilter()
    elapsed = 0.0
    for dt in [0.02, 0.05, 0.03, 0.06, 0.012, 0.04] * 10:
        elapsed += dt
        kf_uneven.update((640.0 + 200.0 * elapsed, 360.0), dt=dt)
    assert kf_uneven.raw_vx == pytest.approx(200.0, rel=0.03)


def test_kalman_ego_shift_observer():
    """Tareti dondururken hedefin sahte hiz uretmesini engelleyen 1. derece eyleyici gozlemcisini dogrular."""
    kf = KalmanFilter()
    for i in range(61):
        kf.update((640.0 - 5.0 * i, 360.0), dt=0.033, ego_dx=-5.0)
    assert abs(kf.raw_vx) < 5.0
    assert kf.smooth_vx == 0.0


def test_kalman_reversal_and_deadband():
    """Ani yon degisimi ve hiz olu bolgesini dogrular."""
    # 1. Ani ters yone hareket (150 px/s -> -150 px/s)
    kf_rev = KalmanFilter()
    _constant(kf_rev, 150.0, 41)
    assert kf_rev.smooth_vx > 100.0
    for i in range(21):
        kf_rev.update((640.0 - 150.0 * 0.033 * (i + 1), 360.0), dt=0.033)
    assert kf_rev.raw_vx < -100.0
    assert kf_rev.smooth_vx < -100.0

    # 4. Hiz olu bolgesi (titresim yok etme)
    slow = KalmanFilter()
    for i in range(61):
        slow.update((640.0 + 0.5 * i, 360.0), dt=0.033)
    assert slow.smooth_vx == 0.0

    fast = KalmanFilter()
    fast_step = 1.3 * CONFIG.kalman.velocity_deadband_high_px_s * 0.033
    for i in range(61):
        fast.update((640.0 + fast_step * i, 360.0), dt=0.033)
    assert fast.smooth_vx > CONFIG.kalman.velocity_deadband_high_px_s


def test_kalman_outlier_gating_and_reacquire():
    """Tekil sahte YOLO sicramalarini reddetmeyi, dinamik donus inovasyonlarinda sahte sifirlama
    uretmemeyi ve 3 karede replay ile yeniden yakalamayi dogrular.
    """
    kf = KalmanFilter()
    dt = 0.033

    # 1. Sabit hizla takip oturur (100 px/s)
    _constant(kf, 100.0, 41, dt=dt)
    assert kf.smooth_vx == pytest.approx(100.0, rel=0.05)

    # 2. Dinamik donus ve manevrada 30-70 px normal inovasyonlarin asla sahte reset atmamasi
    kf_dyn = KalmanFilter()
    kf_dyn.update((640.0, 360.0), dt=dt)
    np.random.seed(42)
    pos = 640.0
    vel = 120.0
    for i in range(50):
        vel += float(np.sin(i * 0.1) * 30.0)
        pos += vel * dt
        jitter = float(np.cos(i * 0.2) * 45.0)
        kf_dyn.update((pos + jitter, 360.0), dt=dt, ego_dx=0.0)
        assert kf_dyn.last_residual < kf_dyn.outlier_jump_px
        assert kf_dyn._outlier_frames == 0, f"Kare {i}'de sahte outlier tetiklendi (residual={kf_dyn.last_residual:.1f})"

    # 3. Tekil 110 px ve 300 px sahte sicramalar: predict-only sayesinde hiz hic bozulmaz
    last_x = float(kf.x[0, 0])
    vx_before = float(kf.smooth_vx)
    # 110 px esik ustu sicrama
    kf.update((last_x + 110.0, 360.0), dt=dt)
    assert kf.last_residual > kf.outlier_jump_px
    assert kf._outlier_frames == 1
    assert kf.smooth_vx == pytest.approx(vx_before, abs=1e-5)
    # Sonraki kare gercege donus
    kf.update((last_x + 100.0 * dt * 2, 360.0), dt=dt)
    assert kf.last_residual <= kf.outlier_jump_px
    assert kf._outlier_frames == 0

    # 300 px buyuk sicrama
    last_x = float(kf.x[0, 0])
    vx_before = float(kf.smooth_vx)
    kf.update((last_x + 300.0, 360.0), dt=dt)
    assert kf.last_residual > kf.outlier_jump_px
    assert kf._outlier_frames == 1
    assert kf.smooth_vx == pytest.approx(vx_before, abs=1e-6)
    kf.update((last_x + 100.0 * dt * 2, 360.0), dt=dt)
    assert kf._outlier_frames == 0

    # 4. Ust uste 3 kare tutarli duragan sapma: yeni hedef kabul edilip hiz sifir olmali
    jump_pos = 950.0
    for frame in range(1, 4):
        px, py, vx, vy = kf.update((jump_pos, 360.0), dt=dt)
        if frame < 3:
            assert kf._outlier_frames == frame
        else:
            assert kf._outlier_frames == 0
            assert px == pytest.approx(jump_pos)
            assert vx == 0.0
            assert vy == 0.0

    # 5. Birbiriyle tutarsiz (ekranin farkli koselerinde) 3 sahte sicrama yeni hedef sayilmamali
    for erratic_x in (200.0, 1150.0, 250.0):
        kf.update((erratic_x, 360.0), dt=dt)
        assert kf._outlier_frames == 1
    kf.update((jump_pos, 360.0), dt=dt)
    assert kf._outlier_frames == 0

    # 6. Ust uste 3 kare hareketli yeni hedef sapmasi: 3. karede replay ile hiz aninda yakinsar
    moving_start = 300.0
    new_speed = -150.0
    for frame in range(1, 4):
        cand_x = moving_start + new_speed * dt * (frame - 1)
        px, py, vx, vy = kf.update((cand_x, 360.0), dt=dt)
    assert kf._outlier_frames == 0
    assert px == pytest.approx(moving_start + new_speed * dt * 2, abs=2.0)
    assert vx < -100.0

    # 7. Dusuk FPS (8 FPS -> dt=0.125 s) altinda 3 kare tutarli aday pencere asimina takilmadan kabul edilmeli
    kf_low = KalmanFilter()
    _constant(kf_low, 0.0, 15, dt=0.125)
    for _ in range(1, 4):
        kf_low.update((980.0, 360.0), dt=0.125)
    assert kf_low.measurement_status == "reacquired"
    assert float(kf_low.x[0, 0]) == pytest.approx(980.0, abs=1.0)



def test_kalman_cwna_substep_and_ego_variance_nis_gate():
    """CWNA alt-adimlama (sub-step) degismezligini, 3B pinhole ego kaymasini ve ego_var NIS kapisini dogrular."""
    from turret_fcs.kalman_filter import ServoMotionEstimator, rotated_pixel_shift

    # 1. CWNA: 0.20 sn adim 2 alt-adima bolundugunde tek adim integrasyonla ayni Q kovaryansini uretmeli
    kf_sub = KalmanFilter()
    kf_sub.update((640.0, 360.0), dt=0.033)
    _, P_sub = kf_sub._predict_state(0.20, 0.0, 0.0)
    dt_full = 0.20
    F_single = np.array(
        [[1.0, 0.0, dt_full, 0.0], [0.0, 1.0, 0.0, dt_full], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=float,
    )
    P_single = F_single @ kf_sub.P @ F_single.T + kf_sub._process_noise(dt_full)
    assert P_sub[0, 0] > kf_sub.P[0, 0]
    assert np.allclose(P_sub, P_sub.T)
    assert np.allclose(P_sub, P_single, rtol=1e-9, atol=1e-9)

    # 2. Yuksek ego_var_x belirsizliginde (hizli taret donusu) 115 px yenilik NIS kapisi sayesinde kabul edilmeli
    kf_ego = KalmanFilter()
    _constant(kf_ego, 100.0, 41, dt=0.033)
    last_x = float(kf_ego.x[0, 0])
    kf_ego.update((last_x + 115.0, 360.0), dt=0.033, ego_var_x=2000.0)
    assert kf_ego.measurement_status == "accepted"
    assert kf_ego._outlier_frames == 0

    # 3. ServoMotionEstimator disli boslugu (backlash) ve 3B pinhole kaymasi
    est = ServoMotionEstimator()
    est.command(1.5, 0.0)
    for _ in range(3):
        step_fwd, _, var_fwd = est.advance(0.033, 1411.0, 1411.0)
    assert step_fwd[0] > 0.0
    assert var_fwd[0] > 0.0

    # Yon terslendiginde 1.61 deg disli boslugu devreye girer
    est.command(-0.5, 0.0)
    step_rev, _, _ = est.advance(0.033, 1411.0, 1411.0)
    assert est.slack[0] > 0.0
    assert step_rev[0] == 0.0

    # Kismi geri donuste bosluk tam 1.61 deg olarak sifirlanmaz (merkezli histerezis)
    est_partial = ServoMotionEstimator(delay_frames=0)
    est_partial.command(2.0, 0.0)
    for _ in range(15):
        est_partial.advance(0.033, 1411.0, 1411.0)
    est_partial.command(-0.3, 0.0)
    for _ in range(6):
        est_partial.advance(0.033, 1411.0, 1411.0)
    est_partial.command(0.1, 0.0)
    for _ in range(6):
        est_partial.advance(0.033, 1411.0, 1411.0)
    assert est_partial.slack[0] < 0.8 * CONFIG.actuator.backlash_deg

    # 3-kare gecikmeli ego modeli + sabit hedef donusunde hayalet hiz uretilmemeli
    from collections import deque

    kf_del = KalmanFilter()
    est_del = ServoMotionEstimator(delay_frames=3)
    pose_q = deque([0.0, 0.0, 0.0], maxlen=4)
    target_world_deg = 12.0
    for k in range(25):
        est_del.command(0.8 if k < 12 else 0.0, 0.0)
        _, shift, var = est_del.advance(0.033, 1411.0, 1411.0)
        pose_q.append(float(est_del.reported[0]))
        obs_pan = pose_q.popleft()
        bx = 640.0 + float(np.tan(np.radians(target_world_deg - obs_pan))) * 1411.0
        kf_del.update((bx, 360.0), dt=0.033, ego_dx=float(shift[0]), ego_dy=float(shift[1]), ego_var_x=float(var[0]), ego_var_y=float(var[1]))
    assert abs(kf_del.raw_vx) < 25.0
    assert kf_del.smooth_vx == 0.0

    shift_center = rotated_pixel_shift((0.0, 0.0), 1.0, 0.0, 1411.0, 1411.0)
    shift_edge = rotated_pixel_shift((500.0, 0.0), 1.0, 0.0, 1411.0, 1411.0)
    assert abs(shift_edge[0]) > abs(shift_center[0])

    # 4. 3-kare gecikmeli ego modeli devriye->takip gecisinde 4 ilerleme sonrasi raporlanmali
    est_warm = ServoMotionEstimator(delay_frames=3)
    est_warm.command(1.2, 0.0)
    for _ in range(4):
        est_warm.advance(1.0 / 30.0, 1411.0, 1411.0)
    assert est_warm.reported[0] > 0.0

    # 5. Edge guards: baslatilmadan predict_only, NaN/Inf olcum -> 'invalid',
    #    aday pencere zaman asimi ve rotated_pixel_shift kamera arkasi tekillik korumasi
    kf_guard = KalmanFilter()
    assert kf_guard.predict_only(0.033) == (0.0, 0.0, 0.0, 0.0)
    assert kf_guard.measurement_status == "coasting"

    _constant(kf_guard, 0.0, 25, dt=0.033, x0=500.0)
    kf_guard.update((float("nan"), 360.0), dt=0.033)
    assert kf_guard.measurement_status == "invalid"

    # reacquire_window_s asilirsa onceki aykiri aday gecmisi sifirlanir
    kf_guard.update((900.0, 360.0), dt=0.033)
    assert kf_guard._outlier_frames == 1
    kf_guard.update((901.0, 360.0), dt=kf_guard.reacquire_window_s + 0.05)
    assert kf_guard._outlier_frames == 1

    # ray[2] <= 1e-6 oldugunda sifir kayma doner
    zero_shift = rotated_pixel_shift((0.0, 0.0), pan_deg=95.0, tilt_deg=0.0, fx=1411.0, fy=1411.0)
    assert np.allclose(zero_shift, [0.0, 0.0])
