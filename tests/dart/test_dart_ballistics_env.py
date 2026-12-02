"""Dart Kategori 3: RK4 Balistik Cozucu, BallisticDartEnv, 2B Ruzgar ILC & Webots 3B CCD Testleri."""
import math
import numpy as np

from turret_dart.config import CONFIG
from turret_dart.dartboard_targets import score_board_impact_2d
from turret_dart.rl.dart_env import BallisticDartEnv, solve_rk4_dart_trajectory
from turret_dart.rl_ballistics import (
    LaunchParameters,
    RLBallistics,
    _predict_crosswind_drift_m,
    check_dartboard_ccd_3d,
    eval_webots_3d_z,
)


def test_dart_rl_ballistics_and_gym_env():
    ballistics = RLBallistics()
    params = ballistics.compute_launch_parameters(dist_m=1.65, delta_z_m=0.05)
    assert isinstance(params, LaunchParameters)
    assert CONFIG.rl.tilt_offset_min_deg <= params.tilt_offset_deg <= CONFIG.rl.tilt_offset_max_deg
    assert CONFIG.rl.speed_min_mps <= params.speed_mps <= CONFIG.rl.speed_max_mps

    # Donanim RK4 dogrulamasi: bullseye icinde ve 2 mm altinda kalmali
    y, t_fl, v_imp, vy, r_err, hit_floor = solve_rk4_dart_trajectory(
        dist_m=1.65,
        v0=params.speed_mps,
        theta_launch_rad=math.radians(params.tilt_offset_deg),
        target_rel_y=0.05,
    )
    assert not hit_floor
    assert t_fl > 0.05 and v_imp > 0.0
    assert r_err <= 0.002

    # Deterministik RK4 bisection cozucu uzun menzil (3.60 m) dogrulamasi
    extrap_params = ballistics.compute_launch_parameters(dist_m=3.60, delta_z_m=0.0)
    _, _, _, _, extrap_err, extrap_floor = solve_rk4_dart_trajectory(
        dist_m=3.60,
        v0=extrap_params.speed_mps,
        theta_launch_rad=math.radians(extrap_params.tilt_offset_deg),
        target_rel_y=0.0,
    )
    assert not extrap_floor
    assert extrap_err <= 0.002

    # Atis-arasi geri bildirim duzeltmesi (ayni mesafede cache trimi maskelememeli)
    tilt_before = ballistics.compute_launch_parameters(dist_m=1.65, delta_z_m=0.0).tilt_offset_deg
    ballistics.record_shot_feedback(vertical_err_m=0.04, dist_m=1.65)
    tilt_after = ballistics.compute_launch_parameters(dist_m=1.65, delta_z_m=0.0).tilt_offset_deg
    assert tilt_after < tilt_before

    # Gym Ortami Sozlesmesi
    env = BallisticDartEnv(domain_randomization=False)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (2,)
    next_obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert next_obs.shape == (2,)
    assert isinstance(reward, (float, np.floating))
    assert terminated is True and truncated is False
    assert "bullseye" in info and "score" in info and "ring_name" in info


def test_webots_dart_3d_muzzle_ballistics_and_ccd():
    webots_ai = RLBallistics(mode="webots")

    for dist_m in [1.30, 1.65, 2.30]:
        for delta_z_m in [-0.20, 0.0, 0.25]:
            target_z = 1.0451 + delta_z_m
            lp = webots_ai.compute_launch_parameters(dist_m=dist_m, delta_z_m=delta_z_m)
            z_at_board = eval_webots_3d_z(
                dist_m=dist_m, th_deg=float(lp.tilt_offset_deg), v0=float(lp.speed_mps)
            )
            assert abs(z_at_board - target_z) <= 0.002

    # 20 alt adimli gercek uretim CCD (check_dartboard_ccd_3d) dogrulamasi
    board_pos = [0.0, 1.65, 1.05]
    hit, lx, lz = check_dartboard_ccd_3d(
        prev_pos=[0.0, 1.45, 1.052],
        curr_pos=[0.0, 1.72, 1.048],
        board_pos=board_pos,
    )
    assert hit is True
    score, ring = score_board_impact_2d(lx, lz)
    assert score == 50 and ring == "BULLSEYE"

    # Egik yaklasmada dart ucunun y=-0.048 temas duzlemini kestigi noktaya tam enterpolasyon yapilmali
    hit_interp, lx_i, lz_i = check_dartboard_ccd_3d(
        prev_pos=[-0.02, 1.65 - 0.25, 1.05 + 0.03],
        curr_pos=[0.005, 1.65 - 0.048 + 0.05, 1.05 - 0.0075],
        board_pos=board_pos,
        board_face_local_y=-0.012,
        dart_half_length_m=0.036,
    )
    assert hit_interp is True
    assert abs(lx_i) < 0.001 and abs(lz_i) < 0.001

    # Tahta yaricapi disi (19.6 cm > 19.0 cm) havaya saplanmamali
    hit_outside, _, _ = check_dartboard_ccd_3d(
        prev_pos=[0.196, 1.45, 1.05],
        curr_pos=[0.196, 1.72, 1.05],
        board_pos=board_pos,
    )
    assert hit_outside is False

    hit_miss, _, _ = check_dartboard_ccd_3d(
        prev_pos=[0.35, 1.45, 1.05],
        curr_pos=[0.35, 1.72, 1.05],
        board_pos=board_pos,
    )
    assert hit_miss is False

    # Gercek temas bolgesinde sekme sigortasi calismali, ama 12 cm ondeki sekme reddedilmeli
    hit_bounce, _, _ = check_dartboard_ccd_3d(
        prev_pos=[0.0, 1.45, 1.05],
        curr_pos=[0.0, 1.65 - 0.055, 1.05],
        board_pos=board_pos,
        velocity_world=[0.0, 0.2, 0.0],
    )
    assert hit_bounce is True

    hit_far_front, _, _ = check_dartboard_ccd_3d(
        prev_pos=[0.05, 1.50, 0.95],
        curr_pos=[0.05, 1.53, 0.93],
        board_pos=board_pos,
        velocity_world=[0.0, 0.5, -1.0],
    )
    assert hit_far_front is False


def test_dart_2d_windage_and_quadratic_ilc():
    b = RLBallistics(mode="real")
    lp = b.compute_launch_parameters(dist_m=1.80, delta_z_m=-0.05)
    assert abs(CONFIG.ballistics.wind_side_drag_k - 0.53) < 1e-9

    # 1. 2B etkin yan ruzgar ILC + telemetri ruzgar ileri beslemesi (mesafeye gore olcekli)
    b.record_shot_feedback(vertical_err_m=0.04, dist_m=1.65, horizontal_err_m=0.06, speed_mps=10.0)
    assert b.feedback_tilt_trim_deg < 0.0
    assert b.effective_wind_mps > 0.0
    assert b.feedback_pan_trim_deg < 0.0
    trim_near = b.compute_pan_trim_deg(1.50, speed_mps=10.0)
    trim_far = b.compute_pan_trim_deg(3.00, speed_mps=10.0)
    assert abs(trim_far) > abs(trim_near)
    trim_with_ext_wind = b.compute_pan_trim_deg(2.00, speed_mps=10.0, external_wind_mps=1.5)
    assert trim_with_ext_wind < b.compute_pan_trim_deg(2.00, speed_mps=10.0, external_wind_mps=0.0)

    # 2. Gercek 2.5 m/s yan ruzgar altinda 3 atista quadratic wind ILC yakinsamali
    true_wind = 2.5
    b.reset_wind_feedback()
    last_abs_dx = 1.0
    for _ in range(3):
        est_wind = b.effective_wind_mps
        net_wind = true_wind - est_wind
        dx_m = _predict_crosswind_drift_m(wind_mps=net_wind, dist_m=1.80, speed_mps=lp.speed_mps)
        last_abs_dx = abs(dx_m)
        b.record_shot_feedback(
            vertical_err_m=0.0,
            dist_m=1.80,
            horizontal_err_m=dx_m,
            speed_mps=lp.speed_mps,
            external_wind_mps=0.0,
        )
    assert last_abs_dx < 0.015


def test_dart_geometry_speed_bisection_and_wind_reset():
    """compute_dart_3d_geometry, RK4/Webots hiz-bisection yedeği ve reset_wind_feedback davranisini dogrular."""
    from turret_dart.rl_ballistics import (
        compute_dart_3d_geometry,
        solve_rk4_launch,
        solve_webots_3d_launch,
    )

    d_f, dz = compute_dart_3d_geometry(dist_m=1.65, cam_tilt_deg=-8.0, err_tilt_deg=1.0, target_tilt_hint_deg=3.0)
    assert 1.3 < d_f < 1.8 and dz < 0.0

    # Egim tavani asilinca solve_rk4_launch ve solve_webots_3d_launch hiz bisection dalina gecmeli
    th_rk, spd_rk = solve_rk4_launch(dist_m=2.5, delta_z_m=1.1, tilt_min=-5.0, tilt_max=10.0, speed_min=5.0, speed_max=16.0, nominal_speed_mps=8.0)
    assert math.isclose(th_rk, 9.5, abs_tol=1e-6)
    assert spd_rk > 8.0

    th_wb, spd_wb = solve_webots_3d_launch(dist_m=2.5, delta_z_m=1.0, tilt_min=-5.0, tilt_max=10.0, speed_min=5.0, speed_max=16.0, nominal_speed_mps=8.0)
    assert math.isclose(th_wb, 10.0, abs_tol=1e-6)
    assert spd_wb > 8.0

    # reset_wind_feedback ruzgar trimini sifirlarken dikey tilt trimini korumali
    b = RLBallistics(mode="real")
    b.record_shot_feedback(vertical_err_m=0.05, dist_m=1.65, horizontal_err_m=0.05, speed_mps=10.0)
    tilt_saved = b.feedback_tilt_trim_deg
    assert tilt_saved != 0.0 and b.feedback_pan_trim_deg != 0.0
    b.reset_wind_feedback()
    assert b.feedback_tilt_trim_deg == tilt_saved
    assert b.effective_wind_mps == 0.0
    assert b.feedback_pan_trim_deg == 0.0
