"""
================================================================================
MODUL: BAYESIAN OPTIMIZATION ILE SAF SIMETRIK 15-D PPO TARAMASI (OPTUNA TPE)
================================================================================
Yol A (Saf Simetrik 15-D PPO):
- 15-D gozlem: [err_x, err_y, d_err_x, d_err_y, dist, act_t1..t4 (8), gear_dir (2)]
- Tam tek-fonksiyon simetrisi (Odd-Function Symmetry):
  act_sym(obs) = 0.5 * (pi(obs) - pi(obs * SIGN_MASK))
- Gercek (gurultusuz) hedeften hesaplanan odul + YOLO gurultulu gozlem
- Hem karma hareketli senaryolarda hem de ters-backlash yakin-kilit (near_lock)
  stres testinde degerlendirilir; yakin-kilit salinimi sert cezalandirilir.
================================================================================
"""

import json
import math
import shutil
import sys
import time
from pathlib import Path

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parents[1]
for p in (str(current_dir), str(project_root)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import optuna
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from turret_env import TurretEnv
from turret_fcs.config import CONFIG
from turret_fcs.rl_controller import make_symmetry_sign_mask

torch.set_num_threads(4)

EVAL_SEEDS = list(range(100, 125))
NEAR_LOCK_SEEDS = list(range(300, 310))
SCREEN_STEPS = 120_000
N_ENVS = 4


def _sign_flip_rate(actions_1d):
    arr = np.asarray(actions_1d, dtype=np.float32)
    moves = arr[np.abs(arr) > 0.02]
    if moves.size < 3:
        return 0.0
    return float(np.mean(np.sign(moves[1:]) != np.sign(moves[:-1])) * 100.0)


def predict_symmetric(model, obs, sign_mask):
    """Uretimdeki _NumpyPolicy ile birebir ayni tek-fonksiyon simetrik cikarim."""
    obs_arr = np.asarray(obs, dtype=np.float32)
    a_pos, _ = model.predict(obs_arr, deterministic=True)
    a_neg, _ = model.predict(obs_arr * sign_mask, deterministic=True)
    return (0.5 * (np.asarray(a_pos, dtype=np.float32) - np.asarray(a_neg, dtype=np.float32))).astype(np.float32)


def evaluate_agent(model, test_seeds=EVAL_SEEDS, max_steps=300, d_err_ema_alpha=None):
    """
    Simetrik cikarimla modeli iki pakette degerlendirir:
    1) 25 karma senaryo (hareketli + statik, gercek 96ms gecikme + 1.61 deg backlash)
    2) 10 ozel yakin-kilit + 3.5 px YOLO gurultulu stres testi (near_lock flip & RMS)
    """
    obs_dim = int(model.observation_space.shape[0])
    sign_mask = make_symmetry_sign_mask(obs_dim)

    total_errors = []
    lock_steps = 0
    total_steps = 0
    total_jerk = []
    flip_rates = []

    for seed in test_seeds:
        eval_env = TurretEnv(
            render_mode=None,
            latency_steps=3,
            enable_randomization=False,
            d_err_ema_alpha=d_err_ema_alpha,
        )
        obs, _ = eval_env.reset(seed=seed)
        prev_act = np.zeros(2, dtype=np.float32)
        ep_actions = []

        for _ in range(max_steps):
            action = predict_symmetric(model, obs, sign_mask)
            ep_actions.append(action)
            obs, _, terminated, truncated, info = eval_env.step(action)

            err_norm = float(info.get("pixel_dist", 0.0))
            err_px = err_norm * (eval_env.screen_w / 2.0)
            total_errors.append(err_px)
            if err_norm < 0.030:
                lock_steps += 1
            total_steps += 1

            total_jerk.append(float(np.mean(np.abs(action - prev_act))))
            prev_act = action.copy()
            if terminated or truncated:
                break

        a_mat = np.asarray(ep_actions, dtype=np.float32)
        flip_rates.append(0.5 * (_sign_flip_rate(a_mat[:, 0]) + _sign_flip_rate(a_mat[:, 1])))

    # 2. Yakin-kilit + YOLO gurultusu + ters backlash stres testi
    nl_errors = []
    nl_flips = []
    nl_jerks = []
    for idx, seed in enumerate(NEAR_LOCK_SEEDS):
        eval_env = TurretEnv(
            render_mode=None,
            latency_steps=3,
            enable_randomization=False,
            d_err_ema_alpha=d_err_ema_alpha,
        )
        obs, _ = eval_env.reset(seed=seed)
        eval_env.trajectory_type = "near_lock"
        eval_env.yolo_noise_std = 3.5
        eval_env.enable_randomization = True  # sadece YOLO gurultusunu aktif etmek icin
        sign = 1.0 if idx % 2 == 0 else -1.0
        # 1.2 deg ofset + ters yone yasli backlash
        eval_env.target_pos_3d = np.array([sign * 0.042, sign * 0.015, 2.0], dtype=np.float32)
        eval_env.target_vel_3d = np.zeros(3, dtype=np.float32)
        eval_env.cmd_pan_deg = -sign * eval_env.backlash_deg
        eval_env.servo_lag_pan_deg = eval_env.cmd_pan_deg
        eval_env.gear_dir_pan = -sign
        sensor_obs = eval_env._get_sensor_obs()
        eval_env.obs_queue.clear()
        for _ in range(eval_env.latency_steps + 1):
            eval_env.obs_queue.append(sensor_obs.copy())
        obs = eval_env._get_obs()

        prev_act = np.zeros(2, dtype=np.float32)
        ep_actions = []
        for step_i in range(180):
            action = predict_symmetric(model, obs, sign_mask)
            ep_actions.append(action)
            obs, _, terminated, truncated, info = eval_env.step(action)
            if step_i >= 45:  # oturma sonrasi son 4.5 saniye
                nl_errors.append(float(info.get("pixel_dist", 0.0)) * (eval_env.screen_w / 2.0))
                nl_jerks.append(float(np.mean(np.abs(action - prev_act))))
            prev_act = action.copy()
            if terminated or truncated:
                break
        a_mat = np.asarray(ep_actions[45:], dtype=np.float32)
        if len(a_mat) > 3:
            nl_flips.append(0.5 * (_sign_flip_rate(a_mat[:, 0]) + _sign_flip_rate(a_mat[:, 1])))

    median_err_px = float(np.median(total_errors)) if total_errors else 500.0
    q75, q25 = np.percentile(total_errors, [75, 25]) if total_errors else (200.0, 0.0)
    iqr_err_px = float(q75 - q25)
    lock_ratio = float(lock_steps / max(1, total_steps))
    median_jerk = float(np.median(total_jerk)) if total_jerk else 1.0
    mean_flip_pct = float(np.mean(flip_rates)) if flip_rates else 10.0
    nl_rms_px = float(math.sqrt(float(np.mean(np.square(nl_errors))))) if nl_errors else 100.0
    nl_flip_pct = float(np.mean(nl_flips)) if nl_flips else 20.0
    nl_jerk = float(np.mean(nl_jerks)) if nl_jerks else 0.1

    return {
        "median_err_px": median_err_px,
        "iqr_err_px": iqr_err_px,
        "lock_ratio": lock_ratio,
        "median_jerk": median_jerk,
        "mean_flip_pct": mean_flip_pct,
        "near_lock_rms_px": nl_rms_px,
        "near_lock_flip_pct": nl_flip_pct,
        "near_lock_jerk": nl_jerk,
    }


def make_ppo_model(vec_env, lr, ent_coef, seed=42):
    return PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=lambda progress: max(5e-5, lr * progress),
        n_steps=max(256, 2048 // N_ENVS),
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=ent_coef,
        seed=seed,
        verbose=0,
        device="cpu",
    )


def objective(trial):
    lambda_u = trial.suggest_float("lambda_u", 0.008, 0.12, log=True)
    mu_du = trial.suggest_float("mu_du", 0.015, 0.30, log=True)
    lr = trial.suggest_float("learning_rate", 1.5e-4, 7.5e-4, log=True)
    ent_coef = trial.suggest_float("ent_coef", 0.0005, 0.008, log=True)
    d_err_ema_alpha = trial.suggest_float("d_err_ema_alpha", 0.15, 0.60)
    progress_gain = trial.suggest_float("progress_gain", 1.2, 3.2)
    error_gain = trial.suggest_float("error_gain", 0.03, 0.22, log=True)

    def make_env_fn():
        return TurretEnv(
            render_mode=None,
            latency_steps=3,
            lambda_u=lambda_u,
            mu_du=mu_du,
            progress_gain=progress_gain,
            error_gain=error_gain,
            backlash_deg=CONFIG.actuator.backlash_deg,
            enable_randomization=True,
            action_history_len=4,
            include_gear_dir=True,
            d_err_ema_alpha=d_err_ema_alpha,
        )

    vec_env = DummyVecEnv([make_env_fn for _ in range(N_ENVS)])
    model = make_ppo_model(vec_env, lr=lr, ent_coef=ent_coef, seed=42 + trial.number)

    t0 = time.time()
    model.learn(total_timesteps=SCREEN_STEPS)
    vec_env.close()

    trial_dir = current_dir / "models" / "trials_v3"
    trial_dir.mkdir(parents=True, exist_ok=True)
    trial_model_path = trial_dir / f"trial_{trial.number:03d}.zip"
    model.save(str(trial_model_path))
    trial.set_user_attr("model_path", str(trial_model_path))

    m = evaluate_agent(model, d_err_ema_alpha=d_err_ema_alpha)

    # Rezonans & yakin-kilit salinimi korumali coklu hedefli maliyet
    flip_excess = max(0.0, m["mean_flip_pct"] - 1.50)
    nl_flip_excess = max(0.0, m["near_lock_flip_pct"] - 2.00)
    jerk_excess = max(0.0, m["median_jerk"] - 0.025)
    resonance_penalty = (
        40.0 * (flip_excess ** 2)
        + 15.0 * (nl_flip_excess ** 2)
        + 2000.0 * (jerk_excess ** 2)
    )

    cost = (
        m["median_err_px"]
        + 0.75 * m["iqr_err_px"]
        + 0.85 * m["near_lock_rms_px"]
        + 3.0 * m["near_lock_flip_pct"]
        + 400.0 * m["near_lock_jerk"]
        + 250.0 * m["median_jerk"]
        + 6.0 * m["mean_flip_pct"]
        + resonance_penalty
        - 55.0 * m["lock_ratio"]
    )

    for k, v in m.items():
        trial.set_user_attr(k, float(v))

    print(
        f"[Trial #{trial.number:02d}] ({time.time() - t0:.1f}s) "
        f"cost={cost:.2f} | med={m['median_err_px']:.1f}px | lock={m['lock_ratio']*100:.1f}% | "
        f"flip={m['mean_flip_pct']:.2f}% | NL_rms={m['near_lock_rms_px']:.1f}px | "
        f"NL_flip={m['near_lock_flip_pct']:.2f}% | lu={lambda_u:.4f} mu={mu_du:.4f} "
        f"lr={lr:.5f} alpha={d_err_ema_alpha:.2f}",
        flush=True,
    )
    return float(cost)


def run_optimization(n_trials=16, screen_steps=None):
    global SCREEN_STEPS
    if screen_steps is not None:
        SCREEN_STEPS = int(screen_steps)

    db_path = current_dir / "optuna_rl_v3.db"
    storage_url = f"sqlite:///{db_path.as_posix()}"

    print("==================================================================", flush=True)
    print(f" TURRET FCS // YOL A: SAF SIMETRIK 15-D PPO OPTUNA ({n_trials} x {SCREEN_STEPS:,})", flush=True)
    print("==================================================================", flush=True)

    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=min(6, max(2, n_trials // 3)), multivariate=True)
    study = optuna.create_study(
        study_name="turret_v3_sym15d_ppo",
        storage=storage_url,
        direction="minimize",
        sampler=sampler,
        load_if_exists=True,
    )

    if len(study.trials) == 0:
        study.enqueue_trial(
            {
                "lambda_u": 0.035,
                "mu_du": 0.060,
                "learning_rate": 3.5e-4,
                "ent_coef": 0.002,
                "d_err_ema_alpha": 0.30,
                "progress_gain": 2.2,
                "error_gain": 0.08,
            }
        )

    completed_count = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    trials_to_run = max(0, n_trials - completed_count)
    print(f"[Durum] Hedef: {n_trials}, Tamamlanan: {completed_count}, Kosulacak: {trials_to_run}", flush=True)

    start_t = time.time()
    if trials_to_run > 0:
        study.optimize(objective, n_trials=trials_to_run, show_progress_bar=False)
    elapsed = time.time() - start_t

    best = study.best_trial
    print("\n==================================================================", flush=True)
    print(f" [OK] 15-D SIMETRIK PPO OPTUNA TAMAMLANDI! ({elapsed:.1f}s)", flush=True)
    print(f" En Iyi Deneme: #{best.number} | Maliyet: {best.value:.2f}", flush=True)
    for k, v in best.params.items():
        print(f"   - {k:18s}: {v:.6f}", flush=True)
    print("------------------------------------------------------------------", flush=True)
    print(f"   - Medyan Hata       : {best.user_attrs['median_err_px']:.2f} px", flush=True)
    print(f"   - Kilit Orani       : %{best.user_attrs['lock_ratio']*100:.2f}", flush=True)
    print(f"   - Genel Flip        : %{best.user_attrs['mean_flip_pct']:.2f}", flush=True)
    print(f"   - Yakin-Kilit RMS   : {best.user_attrs['near_lock_rms_px']:.2f} px", flush=True)
    print(f"   - Yakin-Kilit Flip  : %{best.user_attrs['near_lock_flip_pct']:.2f}", flush=True)
    print("==================================================================", flush=True)

    out_path = current_dir / "best_params.json"
    result_data = {
        "_comment": f"Optuna TPE optimization result ({SCREEN_STEPS:,} timesteps/trial, 15-D symmetric TurretEnv v3 with near-lock stress guard). Automatically consumed by train_rl.py.",
        "version": "3.0-sym15d",
        "study_name": study.study_name,
        "timesteps_per_trial": SCREEN_STEPS,
        "best_trial_number": best.number,
        "best_score": float(best.value),
        "best_model_path": best.user_attrs.get("model_path"),
        "params": best.params,
        "metrics": {
            "median_err_px": float(best.user_attrs["median_err_px"]),
            "iqr_err_px": float(best.user_attrs["iqr_err_px"]),
            "lock_ratio": float(best.user_attrs["lock_ratio"]),
            "mean_flip_pct": float(best.user_attrs["mean_flip_pct"]),
            "median_jerk": float(best.user_attrs["median_jerk"]),
            "near_lock_rms_px": float(best.user_attrs["near_lock_rms_px"]),
            "near_lock_flip_pct": float(best.user_attrs["near_lock_flip_pct"]),
        },
        "elapsed_seconds": elapsed,
    }
    out_path.write_text(json.dumps(result_data, indent=4), encoding="utf-8")
    print(f"[Kaydedildi] {out_path.name}", flush=True)

    best_model_file = best.user_attrs.get("model_path")
    if best_model_file and Path(best_model_file).exists():
        target_best = current_dir / "models" / "turret_ppo_best_optuna.zip"
        shutil.copyfile(best_model_file, target_best)
        print(f"[Model Kopyalandi] En iyi tarama modeli -> {target_best.name}", flush=True)

    return best.params


if __name__ == "__main__":
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else None
    run_optimization(n_trials=trials, screen_steps=steps)
