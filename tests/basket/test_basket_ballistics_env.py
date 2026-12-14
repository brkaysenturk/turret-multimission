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

import ast
import math
from pathlib import Path

import numpy as np
import pytest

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
    assert ballistics.policy_type == "direct_ppo"
    npz_path = Path(ballistics.models_dir) / ballistics.model_name
    with np.load(str(npz_path), allow_pickle=False) as model_data:
        assert str(np.asarray(model_data["policy_type"]).item()) == "direct_ppo"
        assert list(model_data["obs_dim"]) == [2]
        assert list(model_data["act_dim"]) == [2]
        assert float(model_data["tilt_min_deg"]) == CONFIG.rl.tilt_offset_min_deg
        assert float(model_data["tilt_max_deg"]) == CONFIG.rl.tilt_offset_max_deg
        assert float(model_data["speed_min_mps"]) == CONFIG.rl.speed_min_mps
        assert float(model_data["speed_max_mps"]) == CONFIG.rl.speed_max_mps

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

    # 4. 50 rastgele test atisinda (domain randomization acik) >= %86 basket basari orani
    eval_env = BallisticBasketEnv(domain_randomization=True)
    baskets = 0
    for ep in range(50):
        obs, _ = eval_env.reset(seed=200 + ep)
        act = ballistics.predict_fn(obs)
        _, _, _, _, info = eval_env.step(act)
        if info["basket"]:
            baskets += 1
    assert baskets >= 43, f"Direct PPO basket rate too low: {baskets}/50"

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


def test_basket_ballistics_gym_environment(monkeypatch):
    """BallisticBasketEnv Gymnasium ortaminda reset, step (dogrudan PPO tabani) ve odul sozlesmelerini dogrular."""
    import turret_basket.rl.cup_env as cup_env_mod

    def _forbid_baseline(*args, **kwargs):
        raise AssertionError("BallisticBasketEnv.step() icinde solve_basket_baseline cagrilamaz")

    monkeypatch.setattr(cup_env_mod, "solve_basket_baseline", _forbid_baseline)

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
    assert "base_tilt_deg" not in step_info
    assert "base_speed_mps" not in step_info


def test_webots_3d_muzzle_ballistics_and_ccd():
    """Webots'a ozel 3B namlu ucu balistigi (webots_ballistic_policy.npz) ve 20 alt adimli CCD dogrulamasi."""
    # 1. Webots'a ozel balistik model dosyasinin RLBallistics uzerinden 3B namlu ucu isabeti
    webots_ai = RLBallistics(model_name="webots_ballistic_policy.npz")
    assert webots_ai.policy_type == "direct_mlp"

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
    """Model dosyalari eksik, bozuk veya eski residual_ppo oldugunda RK4 yedegine dusmeden hata firlatildigini dogrular."""
    corrupt_npz = tmp_path / "corrupt_policy.npz"
    corrupt_npz.write_text("not an npz", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        RLBallistics(models_dir=tmp_path, model_name="missing_policy.npz")

    with pytest.raises(ValueError):
        RLBallistics(models_dir=tmp_path, model_name="corrupt_policy.npz")

    legacy_residual_npz = tmp_path / "legacy_residual.npz"
    np.savez(
        str(legacy_residual_npz),
        w1=np.zeros((4, 2), dtype=np.float32),
        b1=np.zeros((4,), dtype=np.float32),
        w2=np.zeros((4, 4), dtype=np.float32),
        b2=np.zeros((4,), dtype=np.float32),
        w3=np.zeros((2, 4), dtype=np.float32),
        b3=np.zeros((2,), dtype=np.float32),
        policy_type=np.array("residual_ppo"),
    )
    with pytest.raises(ValueError):
        RLBallistics(models_dir=tmp_path, model_name="legacy_residual.npz")


def test_basket_runtime_pure_rl_ast_guard():
    """turret_basket calisma zamaninin solve_basket_baseline veya solve_rk4_trajectory cagirmadigini AST ile dogrular."""
    repo_root = Path(__file__).resolve().parents[2]
    forbidden_names = {
        "solve_basket_baseline",
        "solve_rk4_trajectory",
        "RESIDUAL_TILT_SPAN_DEG",
        "RESIDUAL_SPEED_SPAN_MPS",
    }

    for rel_path in ("turret_basket/rl_ballistics.py", "turret_basket/basket_manager.py"):
        src = (repo_root / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "cup_env" in node.module:
                raise AssertionError(f"{rel_path} cup_env modulunden import yapamaz")
            if isinstance(node, ast.Name) and node.id in forbidden_names:
                raise AssertionError(f"{rel_path} yasakli RK4/reziduel sembolu iceriyor: {node.id}")
            if isinstance(node, ast.Attribute) and node.attr in forbidden_names:
                raise AssertionError(f"{rel_path} yasakli RK4/reziduel ogesine erisiyor: {node.attr}")

    # BallisticBasketEnv.step() icinde de solve_basket_baseline olmamali
    cup_env_src = (repo_root / "turret_basket/rl/cup_env.py").read_text(encoding="utf-8")
    cup_tree = ast.parse(cup_env_src, filename="turret_basket/rl/cup_env.py")
    for node in ast.walk(cup_tree):
        if isinstance(node, ast.ClassDef) and node.name == "BallisticBasketEnv":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "step":
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Name) and sub.id == "solve_basket_baseline":
                            raise AssertionError("BallisticBasketEnv.step() solve_basket_baseline kullanamaz")


def test_cup_tracker_env_tilt_sign_shape_guards_and_sb3_parity(tmp_path):
    """CupTrackerEnv tilt overshoot isaretini, Basket bozuk katman boyut reddini ve SB3<->NPZ esligini dogrular."""
    from stable_baselines3 import PPO
    from turret_basket.rl.cup_tracker_env import CupTrackerEnv
    from turret_basket.rl_tracker import DEFAULT_CUP_TRACKER_POLICY_PATH
    from turret_fcs.rl_controller import _NumpyPolicy

    # 1. CupTrackerEnv tilt overshoot isareti + trajectory_type options + pixel_quant
    env = CupTrackerEnv(enable_randomization=False, max_steps=20, pixel_quant=True)
    env.reset(seed=5, options={"trajectory_type": "near_lock"})
    assert env.trajectory_type == "near_lock"
    env.reset(seed=5, options={"trajectory_type": "corner_static"})
    assert env.trajectory_type == "corner_static"
    env.target_pos_3d = np.array([0.0, 0.25, 1.8], dtype=np.float32)
    env.target_vel_3d[:] = 0.0
    env.cmd_pan_deg = env.servo_lag_pan_deg = env.backlash_pan_out = env.ode_pan_deg = env.turret_pan = 0.0
    env.cmd_tilt_deg = env.servo_lag_tilt_deg = env.backlash_tilt_out = env.ode_tilt_deg = env.turret_tilt = 0.0
    s0 = env._get_sensor_obs()
    assert env.last_pixel_pos[0].is_integer() and env.last_pixel_pos[1].is_integer()
    env.init_err_sign = np.array([0.0, math.copysign(1.0, float(s0[1]))], dtype=np.float32)
    _, r_app, _, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
    env.cmd_tilt_deg = env.servo_lag_tilt_deg = env.backlash_tilt_out = env.ode_tilt_deg = env.turret_tilt = 15.0
    _, r_over, _, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert r_app > -1.0 and r_over < r_app - 1.5
    env.close()

    # 2. Basket bozuk w2/b2 katman boyutunu yukleme aninda reddetmeli
    bad_shape_npz = tmp_path / "bad_shape_cup_bal.npz"
    np.savez(
        str(bad_shape_npz),
        w1=np.zeros((8, 2), dtype=np.float32),
        b1=np.zeros((8,), dtype=np.float32),
        w2=np.zeros((4, 4), dtype=np.float32),  # w1=8 ile uyumsuz
        b2=np.zeros((4,), dtype=np.float32),
        w3=np.zeros((2, 4), dtype=np.float32),
        b3=np.zeros((2,), dtype=np.float32),
        policy_type=np.array("direct_ppo"),
    )
    with pytest.raises(ValueError):
        RLBallistics(models_dir=tmp_path, model_name="bad_shape_cup_bal.npz")

    # 3. cup_tracker_policy & cup_ballistic_policy .npz cikarim + varsa SB3<->NPZ parity (< 1e-4)
    rng = np.random.default_rng(88)
    assert DEFAULT_CUP_TRACKER_POLICY_PATH.exists()
    cup_t_np = _NumpyPolicy(DEFAULT_CUP_TRACKER_POLICY_PATH)
    cup_t_zip = DEFAULT_CUP_TRACKER_POLICY_PATH.with_suffix(".zip")
    cup_t_sb3 = PPO.load(str(cup_t_zip), device="cpu") if cup_t_zip.exists() else None
    for _ in range(16):
        obs = rng.uniform(-1.0, 1.0, size=(30,)).astype(np.float32)
        a_np, _ = cup_t_np.predict(obs[:21])
        assert np.all(np.isfinite(a_np)) and float(np.max(np.abs(a_np))) <= 1.0 + 1e-6
        if cup_t_sb3 is not None:
            a_sb3, _ = cup_t_sb3.predict(obs, deterministic=True)
            assert float(np.max(np.abs(a_sb3 - a_np))) < 1e-4

    bal = RLBallistics()
    bal_npz = Path(bal.models_dir) / "cup_ballistic_policy.npz"
    assert bal_npz.exists()
    bal_zip = bal_npz.with_suffix(".zip")
    cup_b_sb3 = PPO.load(str(bal_zip), device="cpu") if bal_zip.exists() else None
    with np.load(str(bal_npz), allow_pickle=False) as d:
        w1, b1, w2, b2, w3, b3 = d["w1"], d["b1"], d["w2"], d["b2"], d["w3"], d["b3"]
    for _ in range(16):
        obs = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
        h1 = np.tanh(obs @ w1.T + b1)
        h2 = np.tanh(h1 @ w2.T + b2)
        a_np = np.clip(h2 @ w3.T + b3, -1.0, 1.0)
        assert np.all(np.isfinite(a_np)) and float(np.max(np.abs(a_np))) <= 1.0 + 1e-6
        if cup_b_sb3 is not None:
            a_sb3, _ = cup_b_sb3.predict(obs, deterministic=True)
            assert float(np.max(np.abs(a_sb3 - a_np))) < 1e-4

