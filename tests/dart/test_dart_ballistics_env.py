"""Dart Kategori 3: 4-Atislik 3B BallisticDartEnv, Saf RL Balistik (.npz), Ruzgar Adaptasyonu, AST & 3B CCD Testleri."""
import ast
import math
from pathlib import Path
import numpy as np
import pytest

from turret_dart.config import CONFIG
from turret_dart.dartboard_targets import score_board_impact_2d
from turret_dart.rl.dart_env import BallisticDartEnv, solve_rk4_dart_3d, solve_rk4_dart_trajectory
from turret_dart.rl_ballistics import (
    LaunchParameters,
    RLBallistics,
    check_dartboard_ccd_3d,
    compute_dart_3d_geometry,
)


def test_dart_rl_ballistics_and_gym_env(tmp_path):
    ballistics = RLBallistics()
    params = ballistics.compute_launch_parameters(dist_m=1.65, delta_z_m=0.05)
    assert isinstance(params, LaunchParameters)
    assert CONFIG.rl.tilt_offset_min_deg <= params.tilt_offset_deg <= CONFIG.rl.tilt_offset_max_deg
    assert CONFIG.rl.speed_min_mps <= params.speed_mps <= CONFIG.rl.speed_max_mps
    assert CONFIG.rl.pan_trim_min_deg <= params.pan_trim_deg <= CONFIG.rl.pan_trim_max_deg

    # 3B RK4 dogrulamasi: ruzgarsiz nominal ilk atis bullseye icinde kalmali (<= 1.5 cm)
    iy, iz, t_fl, v_imp, _, hit_floor = solve_rk4_dart_3d(
        dist_m=1.65,
        v0=params.speed_mps,
        theta_launch_rad=math.radians(params.tilt_offset_deg),
        pan_trim_rad=math.radians(params.pan_trim_deg),
        wind_mps=0.0,
    )
    assert not hit_floor
    assert t_fl > 0.05 and v_imp > 0.0
    assert math.hypot(iy, iz - 0.05) <= CONFIG.board.bullseye_radius_m

    # Isaret kurali: +vertical_err_m (yuksek vurus) -> sonraki egim dusmeli;
    # +horizontal_err_m (sag vurus) -> sonraki pan_trim negatif (sola nisan) olmali
    tilt_before = ballistics.compute_launch_parameters(dist_m=1.65, delta_z_m=0.0).tilt_offset_deg
    ballistics.record_shot_feedback(vertical_err_m=0.06, dist_m=1.65, horizontal_err_m=0.06)
    lp_after = ballistics.compute_launch_parameters(dist_m=1.65, delta_z_m=0.0)
    assert lp_after.tilt_offset_deg < tilt_before
    assert lp_after.pan_trim_deg < 0.0

    # Eksik veya bozuk .npz dosyasi sessiz RK4 yedegine dusmemeli, hata firlatmali
    with pytest.raises(FileNotFoundError):
        RLBallistics(models_dir=tmp_path, model_name="yok.npz")
    bad_npz = tmp_path / "bozuk.npz"
    np.savez(str(bad_npz), foo=np.array([1.0]))
    with pytest.raises(ValueError):
        RLBallistics(models_dir=tmp_path, model_name="bozuk.npz")

    # 4-atislik Gym ortami sozlesmesi (8-D gozlem, 3-D eylem)
    env = BallisticDartEnv(domain_randomization=False)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (8,)
    assert env.action_space.shape == (3,)
    assert np.isclose(obs[2], -1.0)
    assert np.allclose(obs[3:], 0.0)

    for shot in range(4):
        next_obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))
        assert next_obs.shape == (8,)
        assert isinstance(reward, (float, np.floating))
        assert truncated is False
        assert terminated is (shot == 3)
        assert info["shot_idx"] == shot
        assert "bullseye" in info and "score" in info and "ring_name" in info
        assert "horizontal_err_m" in info and "vertical_err_m" in info and "pan_trim_deg" in info


def test_webots_dart_3d_muzzle_ballistics_and_ccd():
    webots_ai = RLBallistics(mode="webots")

    for dist_m in [1.30, 1.65, 2.30]:
        for delta_z_m in [-0.20, 0.0, 0.25]:
            webots_ai.reset_feedback()
            lp = webots_ai.compute_launch_parameters(dist_m=dist_m, delta_z_m=delta_z_m)
            iy, iz, _, _, _, hit_floor = solve_rk4_dart_3d(
                dist_m=dist_m,
                v0=float(lp.speed_mps),
                theta_launch_rad=math.radians(float(lp.tilt_offset_deg)),
                pan_trim_rad=math.radians(float(lp.pan_trim_deg)),
                wind_mps=0.0,
            )
            assert not hit_floor
            assert math.hypot(iy, iz - delta_z_m) <= CONFIG.board.bullseye_radius_m

    # 2D RK4 cevrimdisi uyumluluk fonksiyonu da korunmali
    y2d, _, _, _, r_err_2d, floor_2d = solve_rk4_dart_trajectory(
        dist_m=1.65,
        v0=float(lp.speed_mps),
        theta_launch_rad=math.radians(float(webots_ai.compute_launch_parameters(1.65, 0.0).tilt_offset_deg)),
        target_rel_y=0.0,
    )
    assert not floor_2d and abs(y2d) <= 0.015 and r_err_2d <= 0.015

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


def test_dart_2d_windage_and_blind_adaptation():
    b = RLBallistics(mode="real")
    assert abs(CONFIG.ballistics.wind_side_drag_k - 0.53) < 1e-9

    # Kor politika external_wind_mps parametresini yok saymali (yalnizca imza uyumu)
    trim_no_ext = b.compute_pan_trim_deg(2.00, speed_mps=10.0, external_wind_mps=0.0)
    trim_with_ext = b.compute_pan_trim_deg(2.00, speed_mps=10.0, external_wind_mps=2.5)
    assert math.isclose(trim_no_ext, trim_with_ext, abs_tol=1e-7)

    # Bilinmeyen +2.5 m/s yan ruzgar ve +1.2 deg kalibrasyon hatasinda 4 atista kor yakinsama
    true_wind = 2.5
    true_pitch_bias = 1.2
    dist_m = 2.10
    delta_z_m = 0.05
    b.reset_feedback()
    errs = []
    for _ in range(4):
        lp = b.compute_launch_parameters(dist_m=dist_m, delta_z_m=delta_z_m)
        pan_trim = b.compute_pan_trim_deg(dist_m, lp.speed_mps, external_wind_mps=0.0)
        iy, iz, _, _, _, hit_floor = solve_rk4_dart_3d(
            dist_m=dist_m,
            v0=lp.speed_mps,
            theta_launch_rad=math.radians(lp.tilt_offset_deg + true_pitch_bias),
            pan_trim_rad=math.radians(pan_trim),
            wind_mps=true_wind,
        )
        assert not hit_floor
        err_x = iy
        err_z = iz - delta_z_m
        errs.append(math.hypot(err_x, err_z))
        b.record_shot_feedback(vertical_err_m=err_z, dist_m=dist_m, horizontal_err_m=err_x)

    assert errs[-1] < errs[0]
    assert errs[-1] <= CONFIG.board.bullseye_radius_m

    # Zit yonlu ruzgar (-2.5 m/s) -> pozitif pan_trim uretmeli
    b.reset_feedback()
    lp0 = b.compute_launch_parameters(dist_m=2.0, delta_z_m=0.0)
    iy_neg, iz_neg, _, _, _, _ = solve_rk4_dart_3d(
        dist_m=2.0,
        v0=lp0.speed_mps,
        theta_launch_rad=math.radians(lp0.tilt_offset_deg),
        pan_trim_rad=0.0,
        wind_mps=-2.5,
    )
    assert iy_neg < 0.0
    b.record_shot_feedback(vertical_err_m=iz_neg, dist_m=2.0, horizontal_err_m=iy_neg)
    assert b.compute_pan_trim_deg(2.0) > 0.0


def test_dart_geometry_wind_reset_and_sb3_parity():
    """compute_dart_3d_geometry, reset_wind_feedback ve SB3 .zip vs .npz ciktisi esitligini dogrular."""
    d_f, dz = compute_dart_3d_geometry(dist_m=1.65, cam_tilt_deg=-8.0, err_tilt_deg=1.0, target_tilt_hint_deg=3.0)
    assert 1.3 < d_f < 1.8 and dz < 0.0

    b = RLBallistics(mode="real")
    b.compute_launch_parameters(dist_m=1.80, delta_z_m=0.0)
    b.record_shot_feedback(vertical_err_m=0.08, dist_m=1.80, horizontal_err_m=0.08)
    b.compute_launch_parameters(dist_m=1.80, delta_z_m=0.0)
    tilt_saved = b.feedback_tilt_trim_deg
    assert abs(tilt_saved) > 0.5 and abs(b.feedback_pan_trim_deg) > 0.5

    b.reset_wind_feedback()
    assert b.feedback_tilt_trim_deg == tilt_saved
    assert b.feedback_pan_trim_deg == 0.0
    assert abs(b.compute_pan_trim_deg(1.80)) < 0.25

    b.reset_feedback()
    assert b.shot_idx == 0
    assert b.feedback_tilt_trim_deg == 0.0

    # .npz ustverisi ve varsa SB3 .zip deterministik cikti esitligi (< 1e-4)
    models_dir = Path(b.models_dir)
    npz_path = models_dir / "dart_ballistic_policy.npz"
    zip_path = models_dir / "dart_ballistic_policy.zip"
    assert npz_path.exists()

    with np.load(str(npz_path), allow_pickle=False) as data:
        assert str(data["policy_type"]) == "direct_ppo"
        assert list(np.asarray(data["obs_dim"]).reshape(-1)) == [8]
        assert list(np.asarray(data["act_dim"]).reshape(-1)) == [3]
        w1, b1 = data["w1"], data["b1"]
        w2, b2 = data["w2"], data["b2"]
        w3, b3 = data["w3"], data["b3"]

    sb3_model = None
    if zip_path.exists():
        from stable_baselines3 import PPO

        sb3_model = PPO.load(str(zip_path), device="cpu")
    rng = np.random.default_rng(2026)
    for _ in range(20):
        obs = rng.uniform(-1.0, 1.0, size=(8,)).astype(np.float32)
        h1 = np.tanh(w1 @ obs + b1)
        h2 = np.tanh(w2 @ h1 + b2)
        np_act = np.clip(w3 @ h2 + b3, -1.0, 1.0)
        assert np.all(np.isfinite(np_act)) and float(np.max(np.abs(np_act))) <= 1.0 + 1e-6
        if sb3_model is not None:
            sb3_act, _ = sb3_model.predict(obs, deterministic=True)
            sb3_act = np.clip(sb3_act, -1.0, 1.0)
            assert float(np.max(np.abs(sb3_act - np_act))) < 1e-4


def test_dart_rl_ballistics_zero_rk4_zero_ilc_ast():
    """turret_dart/rl_ballistics.py icinde RK4 ve analitik ILC olmadigini AST ile dogrular."""
    src_path = Path(__file__).resolve().parents[2] / "turret_dart" / "rl_ballistics.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden = {
        "solve_rk4_dart_trajectory",
        "solve_rk4_dart_3d",
        "solve_rk4_launch",
        "solve_webots_3d_launch",
        "eval_webots_3d_z",
        "_predict_crosswind_drift_m",
        "atan2",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "dart_env" not in mod
            for alias in node.names:
                assert alias.name not in forbidden
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "dart_env" not in alias.name
        elif isinstance(node, ast.FunctionDef):
            assert node.name not in forbidden
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden


def test_dart_tracker_env_tilt_overshoot_sign_and_sb3_parity():
    """DartTrackerEnv tilt overshoot ceza isaretini ve static/rotating SB3<->NPZ Pan/Tilt esligini dogrular."""
    import torch
    from stable_baselines3 import PPO
    from turret_dart.rl.dart_tracker_env import DartTrackerEnv
    from turret_dart.rl.train_tracker import SymmetricTurretFirePolicy  # noqa: F401
    from turret_dart.rl_tracker import (
        DEFAULT_DART_ROTATING_TRACKER_POLICY_PATH,
        DEFAULT_DART_TRACKER_POLICY_PATH,
    )
    from turret_fcs.rl_controller import _NumpyPolicy

    # 1. Tilt yaklasirken (err_tilt_deg > 0) overshoot cezasi 0, asimda (< 0) negatif olmali
    env = DartTrackerEnv(enable_randomization=False, max_steps=20)
    env.reset(seed=5, options={"trajectory_type": "static"})
    env.target_pos_3d = np.array([0.0, 0.25, 1.8], dtype=np.float32)  # yukarida -> el > 0
    env.target_vel_3d[:] = 0.0
    env.cmd_pan_deg = env.servo_lag_pan_deg = env.backlash_pan_out = env.ode_pan_deg = env.turret_pan = 0.0
    env.cmd_tilt_deg = env.servo_lag_tilt_deg = env.backlash_tilt_out = env.ode_tilt_deg = env.turret_tilt = 0.0
    sensor_pos = env._get_sensor_obs()
    env.init_err_sign = np.array([0.0, math.copysign(1.0, float(sensor_pos[1]))], dtype=np.float32)
    assert env.init_err_sign[1] < 0.0  # ekran Y yukarida negatif

    _, rew_app, _, _, _ = env.step(np.array([0.0, 0.0, -1.0], dtype=np.float32))
    env.cmd_tilt_deg = env.servo_lag_tilt_deg = env.backlash_tilt_out = env.ode_tilt_deg = env.turret_tilt = 15.0
    _, rew_over, _, _, _ = env.step(np.array([0.0, 0.0, -1.0], dtype=np.float32))
    assert rew_app > -1.0  # yaklasirken max overshoot cezasi (-3.0) yenmemeli
    assert rew_over < rew_app - 1.5  # gercek asimda sert ceza kesilmeli
    env.close()

    # 2. dart_tracker_policy.npz & dart_rotating_tracker_policy.npz + varsa SB3 .zip parity (< 1e-4)
    rng = np.random.default_rng(77)
    for zip_name, npz_p in (
        ("dart_tracker_policy.zip", DEFAULT_DART_TRACKER_POLICY_PATH),
        ("dart_rotating_tracker_policy.zip", DEFAULT_DART_ROTATING_TRACKER_POLICY_PATH),
    ):
        zip_p = npz_p.with_name(zip_name)
        assert npz_p.exists()
        with np.load(npz_p, allow_pickle=False) as d_npz:
            assert "has_fire_head" not in d_npz
        np_p = _NumpyPolicy(npz_p)
        sb3_m = PPO.load(str(zip_p), device="cpu") if zip_p.exists() else None
        for _ in range(16):
            obs = rng.uniform(-1.0, 1.0, size=(30,)).astype(np.float32)
            a_np, _ = np_p.predict(obs[:21])
            assert np.all(np.isfinite(a_np)) and float(np.max(np.abs(a_np))) <= 1.0 + 1e-6
            if sb3_m is not None:
                with torch.no_grad():
                    a_raw = sb3_m.policy._predict(torch.as_tensor(obs).unsqueeze(0), deterministic=True).squeeze(0).numpy()
                assert float(np.max(np.abs(np.clip(a_raw[:2], -1.0, 1.0) - a_np[:2]))) < 1e-4
