"""
================================================================================
MODUL: PPO EGITIM MOTORU (YOL A - SAF SIMETRIK 15-D PPO / v3.0)
================================================================================
TurretEnv v3 (15-D: 5 sensor + 4-kare eylem gecmisi + 2 disli temas yonu,
tam ZOH 30 ms servo lag, 0.10 deg STM32 kuantalama, 1.61 deg backlash,
gercek gurultusuz hedeften odul) uzerinde saf PPO politikasi egitir.

best_params.json icindeki Optuna TPE hiperparametrelerini okur ve egitim
sonunda rl_v2-1.zip + symmetric=True isaretli rl_v2-1_policy.npz uretir.
================================================================================
"""

from datetime import datetime
import json
import sys
import time
from pathlib import Path

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parents[1]
for p in (str(current_dir), str(project_root)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from turret_env import TurretEnv
from optimize_rl import evaluate_agent
from analysis.turret_fcs.controllers.rl.export_rl_policy import export
from turret_fcs.config import CONFIG

N_ENVS = 4


def load_hyperparams():
    params_path = current_dir / "best_params.json"
    defaults = {
        "lambda_u": CONFIG.rl.lambda_u,
        "mu_du": CONFIG.rl.mu_du,
        "learning_rate": 3e-4,
        "ent_coef": 0.002,
        "d_err_ema_alpha": CONFIG.rl.d_err_ema_alpha,
        "progress_gain": CONFIG.rl.progress_gain,
        "error_gain": CONFIG.rl.error_gain,
    }
    if params_path.exists():
        try:
            data = json.loads(params_path.read_text(encoding="utf-8"))
            p = data.get("params", {})
            return {k: float(p.get(k, v)) for k, v in defaults.items()}
        except Exception:
            return defaults
    return defaults


def train(timesteps=350_000, seed=42):
    models_dir = current_dir / "models"
    logs_dir = current_dir / "logs"
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    hp = load_hyperparams()
    lambda_u = hp["lambda_u"]
    mu_du = hp["mu_du"]
    base_lr = hp["learning_rate"]
    ent_coef = hp["ent_coef"]
    d_err_ema_alpha = hp["d_err_ema_alpha"]
    progress_gain = hp["progress_gain"]
    error_gain = hp["error_gain"]

    torch.set_num_threads(4)
    print("==================================================", flush=True)
    print(" TURRET FCS // YOL A: SAF SIMETRIK 15-D PPO (v3) ", flush=True)
    print("==================================================", flush=True)
    print(
        f"[HP] lu={lambda_u:.5f}, mu={mu_du:.5f}, lr={base_lr:.6f}, "
        f"ent={ent_coef:.5f}, d_alpha={d_err_ema_alpha:.4f}, "
        f"prog={progress_gain:.3f}, err_g={error_gain:.4f}",
        flush=True,
    )

    def make_env():
        return Monitor(
            TurretEnv(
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
        )

    env = DummyVecEnv([make_env for _ in range(N_ENVS)])
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=lambda progress: max(5e-5, base_lr * progress),
        n_steps=max(256, 2048 // N_ENVS),
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=ent_coef,
        seed=seed,
        verbose=1,
        tensorboard_log=str(logs_dir),
        device="cpu",
    )

    start = time.time()
    model.learn(total_timesteps=timesteps, progress_bar=False)
    env.close()
    elapsed = time.time() - start
    output = models_dir / "rl_v2-1.zip"
    model.save(str(output))
    print(f"[OK] {timesteps:,} adim, {elapsed:.1f} s -> {output}", flush=True)

    npz_out = export(output, symmetric=True)
    eval_seeds_50 = list(range(100, 150))
    m = evaluate_agent(model, test_seeds=eval_seeds_50, d_err_ema_alpha=d_err_ema_alpha)
    print(
        f"[Eval 50 Seeds + 10 NearLock + 12 Corner] med={m['median_err_px']:.2f}px | "
        f"over={m['step_overshoot_deg']:.2f}deg | st_rms={m['step_settle_rms_deg']:.2f}deg | "
        f"st_lock={m['step_lock_pct']:.1f}% | st_flip={m['step_settle_flip_pct']:.2f}% | "
        f"NL_rms={m['near_lock_rms_px']:.2f}px | NL_flip={m['near_lock_flip_pct']:.2f}%",
        flush=True,
    )

    metrics_path = current_dir / "model_metrics.json"
    metrics = {}
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}

    metrics.update(
        {
            "model_name": "rl_v2-1.zip",
            "policy_artifact": npz_out.name,
            "version": "3.3-static-corner",
            "training_timesteps": int(timesteps),
            "algorithm": "Pure Symmetric PPO (Stable-Baselines3, Odd-Function Symmetry)",
            "policy": "MlpPolicy [64, 64] + Exact Odd-Function Symmetry",
            "observation_dimension": 15,
            "action_dimension": 2,
            "symmetric": True,
            "hyperparameters": {
                "lambda_u": round(lambda_u, 6),
                "mu_du": round(mu_du, 6),
                "progress_gain": round(progress_gain, 4),
                "error_gain": round(error_gain, 5),
                "d_err_ema_alpha": round(d_err_ema_alpha, 4),
                "learning_rate": f"linear schedule, {base_lr:.6f} to 5e-5 floor",
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_range": 0.2,
                "ent_coef": round(ent_coef, 6),
                "batch_size": 64,
                "n_steps": 2048,
                "n_epochs": 10,
            },
            "plant": {
                "backlash_deg": float(CONFIG.actuator.backlash_deg),
                "servo_deadband_deg": float(CONFIG.actuator.servo_deadband_deg),
                "servo_tau_s": float(CONFIG.mount.servo_tau),
                "max_step_pan_deg_per_frame": float(CONFIG.actuator.max_step_pan_deg),
                "max_step_tilt_deg_per_frame": float(CONFIG.actuator.max_step_tilt_deg),
                "latency_steps": 3,
                "domain_randomization": True,
                "noise_free_reward": True,
            },
            "benchmarks": {
                "closed_loop_eval_50_seeds": {
                    "seeds": "100..149",
                    "median_pixel_error_px": round(m["median_err_px"], 2),
                    "iqr_pixel_error_px": round(m["iqr_err_px"], 2),
                    "overall_lock_ratio": round(m["lock_ratio"], 4),
                    "mean_flip_pct": round(m["mean_flip_pct"], 2),
                    "median_action_jerk": round(m["median_jerk"], 5),
                    "near_lock_rms_px": round(m["near_lock_rms_px"], 2),
                    "near_lock_flip_pct": round(m["near_lock_flip_pct"], 2),
                    "step_overshoot_deg": round(m["step_overshoot_deg"], 2),
                    "step_settle_rms_deg": round(m["step_settle_rms_deg"], 2),
                    "step_settle_flip_pct": round(m["step_settle_flip_pct"], 2),
                    "step_lock_pct": round(m["step_lock_pct"], 2),
                },
            },
            "benchmark_note": "Pure 15-D Symmetric PPO evaluated on TurretEnv v3 (3-frame delay, ZOH 30ms lag, 0.10 deg quant, 1.61 deg backlash, noise-free reward + noisy obs).",
            "regenerated_date": datetime.now().strftime("%Y-%m-%d"),
        }
    )
    metrics_path.write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    print(f"[Kaydedildi] {metrics_path.name}", flush=True)


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 350_000
    train(steps)
