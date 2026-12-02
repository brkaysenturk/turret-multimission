"""
================================================================================
TEST KATEGORISI 3: 2. MODEL (RL BALLISTICS), RK4 FIZIK MOTORU VE WEBOTS 3B CCD
================================================================================
Kapsam:
- turret_basket.rl_ballistics (Donanim balistik RL politikasi cup_ballistic_policy.npz)
- turret_basket.rl.cup_env (RK4 aerodinamik yorunge cozucu ve BallisticBasketEnv)
- Webots 3B namlu ucu (spawn_dart) balistik politikasi (webots_ballistic_policy.npz) ve 3B CCD
================================================================================
"""

import math
import numpy as np

from turret_basket.config import CONFIG
from turret_basket.rl_ballistics import (
    LaunchParameters,
    RLBallistics,
    check_cup_ccd_3d,
    compute_basket_3d_geometry,
    is_dart_settled_in_cup,
)
from turret_basket.rl.cup_env import (
    BallisticBasketEnv,
    simulate_cup_shot,
    solve_basket_baseline,
    solve_rk4_trajectory,
)


def test_basket_rl_ballistics_inference():
    """2. Model (RLBallistics) politika cikarimini, super-elevasyon sinirlarini ve RK4 isabetini dogrular."""
    ballistics = RLBallistics()

    # 1. 1.80m mesafede firlatma parametreleri
    params = ballistics.compute_launch_parameters(dist_m=1.80)
    assert isinstance(params, LaunchParameters)
    assert CONFIG.rl.tilt_offset_min_deg <= params.tilt_offset_deg <= CONFIG.rl.tilt_offset_max_deg
    assert CONFIG.rl.speed_min_mps <= params.speed_mps <= CONFIG.rl.speed_max_mps

    # 2. Super-elevasyon acisi ve 30 derece ust tavan
    super_elev = ballistics.compute_super_elevation(params.tilt_offset_deg)
    assert CONFIG.rl.tilt_offset_min_deg <= super_elev <= CONFIG.rl.tilt_offset_max_deg
    assert abs(super_elev - (params.tilt_offset_deg + ballistics.default_parallax_margin_deg)) < 1e-4
    assert ballistics.compute_super_elevation(28.0) == 28.0

    # 3. Gercek donanim modeliyle 1.45m mesafede karesel RK4 yorungesinin on dudaga carpmadan kupaya girmesi
    assert ballistics.policy_type == "residual_ppo"
    params_145 = ballistics.compute_launch_parameters(dist_m=1.45, delta_z_m=-0.2322)
    final_y, _, _, vy, _, hit_table, hit_lip = solve_rk4_trajectory(
        1.45, params_145.speed_mps, math.radians(params_145.tilt_offset_deg), rim_rel_y=-0.2322
    )
    assert not hit_table
    assert not hit_lip
    assert vy < -0.30
    assert -0.3237 <= final_y <= -0.2222

    # SSOT hiz alt siniri ve 12 mm dart kesit alani + yuksek raf (namlu ustu) kupa simulasyonu
    assert CONFIG.ballistics.min_speed_mps == CONFIG.rl.speed_min_mps == 3.0
    assert abs(CONFIG.ballistics.cross_area_m2 - 1.131e-4) < 1e-9
    high_tilt, high_speed = solve_basket_baseline(dist_m=1.80, delta_z_m=0.20)
    ok_high, _, _, _, hit_table_high, _ = simulate_cup_shot(
        dist_m=1.80,
        v0=high_speed,
        theta_launch_rad=math.radians(high_tilt),
        table_rel_y=0.0935,
        rim_rel_y=0.20,
    )
    assert hit_table_high is False
    assert ok_high is True

    # 4. 50 rastgele test atisinda (domain randomization acik) >= %85 basket basari orani
    eval_env = BallisticBasketEnv(domain_randomization=True)
    baskets = 0
    for ep in range(50):
        obs, _ = eval_env.reset(seed=200 + ep)
        act = ballistics.predict_fn(obs)
        _, _, _, _, info = eval_env.step(act)
        if info["basket"]:
            baskets += 1
    assert baskets >= 43, f"Residual PPO basket rate too low: {baskets}/50"

    # 5. Deterministik (gurultusuz) ortamda %100 basket dogrulamasi ve uc yukseklik taban cozumu
    det_env = BallisticBasketEnv(domain_randomization=False)
    obs_det, _ = det_env.reset(seed=0)
    _, _, _, _, det_info = det_env.step(ballistics.predict_fn(obs_det))
    assert det_info["basket"] is True

    tilt_hi, spd_hi = solve_basket_baseline(dist_m=1.0, delta_z_m=0.35)
    ok_hi, miss_hi, _, _, _, _ = simulate_cup_shot(
        dist_m=1.0,
        v0=spd_hi,
        theta_launch_rad=math.radians(tilt_hi),
        table_rel_y=-0.15,
        rim_rel_y=0.35,
    )
    assert ok_hi is True
    assert miss_hi <= 0.02

    d_f, dz = compute_basket_3d_geometry(dist_m=1.80, cam_tilt_deg=-10.0)
    assert d_f > 1.0 and dz < 0.0


def test_basket_ballistics_rk4_trajectory():
    """2. Model Runge-Kutta 4. Derece (RK4) aerodinamik yorunge cozumunu dogrular."""
    res = solve_rk4_trajectory(
        dist_m=2.0,
        v0=10.0,
        theta_launch_rad=math.radians(10.0),
    )
    assert len(res) == 7
    y, t_flight, v_impact, vy, apex_y, hit_table, hit_front_lip = res
    assert t_flight > 0.05
    assert v_impact > 0.0
    assert isinstance(hit_table, bool)
    assert isinstance(hit_front_lip, bool)


def test_basket_ballistics_gym_environment():
    """BallisticBasketEnv Gymnasium ortaminda reset, step ve odul sozlesmelerini dogrular."""
    env = BallisticBasketEnv(domain_randomization=False)
    obs, info = env.reset(seed=42)

    assert obs.shape == (2,)
    assert -1.0 <= obs[0] <= 1.0

    action = np.array([0.0, 0.0], dtype=np.float32)
    next_obs, reward, terminated, truncated, step_info = env.step(action)

    assert next_obs.shape == (2,)
    assert isinstance(reward, (float, np.floating))
    assert isinstance(terminated, bool)
    assert "basket" in step_info
    assert "miss_dist_m" in step_info
    assert "speed_mps" in step_info
    assert "tilt_deg" in step_info


def test_webots_3d_muzzle_ballistics_and_ccd():
    """Webots'a ozel 3B namlu ucu balistigi (webots_ballistic_policy.npz) ve 20 alt adimli CCD dogrulamasi."""
    # 1. Webots'a ozel balistik model dosyasinin RLBallistics uzerinden 3B namlu ucu isabeti
    webots_ai = RLBallistics(model_name="webots_ballistic_policy.npz")

    b = 0.05
    g = 9.81
    for dist_m in [1.35, 1.75, 2.25]:
        for table_dz in [-0.20, 0.0, 0.15]:
            cup_z = 0.71 + table_dz
            cup_rim_z = cup_z + 0.1065
            delta_z_m = cup_rim_z - 1.0558
            lp = webots_ai.compute_launch_parameters(dist_m=dist_m, delta_z_m=delta_z_m)
            th_deg = float(lp.tilt_offset_deg)
            v0 = float(lp.speed_mps)
            th = math.radians(th_deg)
            r_spawn = 0.075 * math.cos(th) - 0.0256 * math.sin(th)
            sz = 1.0131 + 0.075 * math.sin(th) + 0.0256 * math.cos(th)
            d_flight = dist_m - r_spawn
            vx0, vz0 = v0 * math.cos(th), v0 * math.sin(th)
            t_c = -(1.0 / b) * math.log(1.0 - b * d_flight / vx0)
            z_c = sz + ((vz0 + g / b) / b) * (1.0 - math.exp(-b * t_c)) - (g / b) * t_c
            assert (cup_z + 0.02) <= z_c <= cup_rim_z

    # 2. 20 alt adimli gercek uretim CCD (check_cup_ccd_3d) dogrulamasi:
    # Kare basinda kupanin ustunde (z=0.85m), kare sonunda kupanin altinda (z=0.70m) olan hizli dart yakalanmali
    cup_pos = [0.0, 2.00, 0.71]
    cup_inner_r = CONFIG.cup.inner_mouth_diameter_m / 2.0
    caught, best_r = check_cup_ccd_3d(
        prev_pos=[0.0, 1.96, 0.85],
        curr_pos=[0.0, 2.05, 0.70],
        cup_pos=cup_pos,
        cup_inner_r_m=cup_inner_r,
    )
    assert caught is True
    assert best_r <= cup_inner_r

    missed, _ = check_cup_ccd_3d(
        prev_pos=[0.12, 1.96, 0.85],
        curr_pos=[0.12, 2.05, 0.70],
        cup_pos=cup_pos,
        cup_inner_r_m=cup_inner_r,
    )
    assert missed is False

    # 3. Yanlis pozitif engelleri: agzin 5mm ustunden gecis, yukari tirmanis, kenar siyirma ve devrik kupa
    skim_above, _ = check_cup_ccd_3d(
        prev_pos=[0.0, 1.90, 0.71 + 0.111],
        curr_pos=[0.0, 2.10, 0.71 + 0.111],
        cup_pos=cup_pos,
        cup_inner_r_m=cup_inner_r,
    )
    assert skim_above is False

    ascending_pass, _ = check_cup_ccd_3d(
        prev_pos=[0.0, 1.96, 0.71 + 0.100],
        curr_pos=[0.0, 2.04, 0.71 + 0.125],
        cup_pos=cup_pos,
        cup_inner_r_m=cup_inner_r,
    )
    assert ascending_pass is False

    rim_graze, _ = check_cup_ccd_3d(
        prev_pos=[0.0, 1.98, 0.71 + 0.130],
        curr_pos=[0.0, 2.042, 0.71 + 0.105],
        cup_pos=cup_pos,
        cup_inner_r_m=cup_inner_r,
    )
    assert rim_graze is False

    tilt_45 = [1, 0, 0, 0, math.cos(math.pi / 4), -math.sin(math.pi / 4), 0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    tipped_entry, _ = check_cup_ccd_3d(
        prev_pos=[0.0, 1.96, 0.85],
        curr_pos=[0.0, 2.05, 0.70],
        cup_pos=cup_pos,
        cup_inner_r_m=cup_inner_r,
        cup_rot=tilt_45,
    )
    assert tipped_entry is False

    # 4. Kupa ici yerlesme teyidi (rim-out vs settled)
    settled_ok, _, _ = is_dart_settled_in_cup([0.0, 2.005, 0.71 + 0.04], cup_pos, cup_inner_r)
    assert settled_ok is True
    rim_out, _, _ = is_dart_settled_in_cup([0.0, 2.08, 0.71 + 0.04], cup_pos, cup_inner_r)
    assert rim_out is False
    tipped_settle, _, _ = is_dart_settled_in_cup([0.0, 2.005, 0.71 + 0.04], cup_pos, cup_inner_r, cup_rot=tilt_45)
    assert tipped_settle is False


def test_basket_rl_ballistics_baseline_only_fallback(tmp_path):
    """Model dosyalari eksik veya bozuk oldugunda RLBallistics'in baseline_only yedegine dustugunu dogrular."""
    corrupt_npz = tmp_path / "corrupt_policy.npz"
    corrupt_npz.write_text("not an npz", encoding="utf-8")

    b_miss = RLBallistics(models_dir=tmp_path, model_name="missing_policy.npz")
    assert b_miss.policy_type == "baseline_only"
    lp_miss = b_miss.compute_launch_parameters(dist_m=1.80, delta_z_m=-0.20)
    base_tilt, base_speed = solve_basket_baseline(dist_m=1.80, delta_z_m=-0.20)
    assert abs(lp_miss.tilt_offset_deg - base_tilt) < 1e-4
    assert abs(lp_miss.speed_mps - base_speed) < 1e-4

    b_corrupt = RLBallistics(models_dir=tmp_path, model_name="corrupt_policy.npz")
    assert b_corrupt.policy_type == "baseline_only"

