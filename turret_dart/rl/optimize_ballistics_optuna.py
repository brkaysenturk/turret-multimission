r"""
================================================================================
DART CHALLENGE: 2. MODEL PARALEL OPTUNA + COKLU-SEED + WEBOTS ELEME HATTI
================================================================================
Dart Balistik 2. Model (4-atislik Saf Direct PPO, sifir RK4 / sifir ILC) icin
`turret_fcs` kalitesinde uc asamali paralel optimizasyon yurutur:
  1. Asama (Paralel Optuna TPE): 4 isci, SQLite WAL calismasi uzerinden 24 deneme;
     dogrulama kumelerinde (seed=50000, sizintisiz) en yuksek puan + bullseye %
     veren cesitli Top-3 hiperparametre konfigurasyonunu secer.
  2. Asama (Coklu-Seed Ince Ayar): Top-3 konfigurasyon x 3 tohum = 9 final aday,
     her biri 450,000 PPO adimi boyunca en iyi dogrulama kontrol noktasini saklar
     ve SB3 <-> NumPy (< 1e-4) esitligini dogrular.
  3. Asama (500-Episode Olcut + Gercek Webots Kapali Cevrim Elemesi):
     Resmi `eval_ballistics` (500 ep = 2,000 atis, base_seed=10000) uzerinde
     mevcut uretim modeli (`dart_ballistic_policy.npz`) ve 9 adayi kiyaslar;
     Top-4 adayi + mevcut modeli gercek Webots dijital ikizinde ruzgarsiz (0.0 m/s),
     +2.0 m/s ve -2.5 m/s senaryolarinda (`DART_BALLISTIC_MODEL`) yaristirir ve
     tam `REPORT.json` uretir.

KULLANIM:
  .\venv\Scripts\python.exe -B turret_dart\rl\optimize_ballistics_optuna.py --smoke
  .\venv\Scripts\python.exe -B turret_dart\rl\optimize_ballistics_optuna.py
================================================================================
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.eval_webots_closed_loop import _load_runtime as _load_cl_runtime  # noqa: E402
from analysis.eval_webots_closed_loop import run_dart_scenario  # noqa: E402
from analysis.turret_fcs.webots_optuna_runtime import (  # noqa: E402
    atomic_write_json,
    init_wal_study,
    kill_process_tree,
    run_locked_ask_tell_optimize,
)
from turret_dart.config import CONFIG  # noqa: E402
from turret_dart.rl.dart_env import BallisticDartEnv, solve_rk4_dart_trajectory  # noqa: E402
from turret_dart.rl.eval_ballistics import _run_controller_eval  # noqa: E402
from turret_dart.rl.train_rl import (  # noqa: E402
    _act_to_pan,
    _act_to_tilt,
    _export_sb3_ppo_to_npz,
    _numpy_mlp_forward,
    _pan_to_act,
    _speed_to_act,
    _tilt_to_act,
    _warm_start_actor,
    _warm_start_critic,
)
from turret_dart.rl_ballistics import RLBallistics  # noqa: E402

DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "turret_dart_p2_optuna"
BASELINE_NPZ = PROJECT_ROOT / "turret_dart" / "rl" / "models" / "dart_ballistic_policy.npz"
STUDY_NAME = "dart_p2_ballistic_optuna"

SEARCH_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "hidden_dim": (128.0, 256.0, False),
    "learning_rate": (3e-5, 4e-4, True),
    "clip_range": (0.12, 0.28, False),
    "ent_coef": (1e-5, 1.5e-3, True),
    "log_std_init": (-2.8, -1.6, False),
    "gamma": (0.90, 0.99, False),
    "gae_lambda": (0.90, 0.98, False),
    "n_epochs": (6.0, 10.0, False),
    "batch_size": (256.0, 512.0, False),
    "teacher_speed_mps": (11.5, 12.0, False),
    "teacher_gain0": (0.85, 1.05, False),
    "warm_start_episodes": (0.0, 6000.0, False),
}

ENQUEUED_TRIALS: list[dict[str, Any]] = [
    {
        "hidden_dim": 128,
        "learning_rate": 4.5e-5,
        "clip_range": 0.15,
        "ent_coef": 2e-4,
        "log_std_init": -2.6,
        "gamma": 0.95,
        "gae_lambda": 0.95,
        "n_epochs": 6,
        "batch_size": 256,
        "teacher_speed_mps": 11.8,
        "teacher_gain0": 0.92,
        "warm_start_episodes": 6000,
    },
    {
        "hidden_dim": 256,
        "learning_rate": 6.0e-5,
        "clip_range": 0.18,
        "ent_coef": 1.5e-4,
        "log_std_init": -2.4,
        "gamma": 0.96,
        "gae_lambda": 0.95,
        "n_epochs": 8,
        "batch_size": 512,
        "teacher_speed_mps": 11.9,
        "teacher_gain0": 0.96,
        "warm_start_episodes": 6000,
    },
    {
        "hidden_dim": 192,
        "learning_rate": 2.5e-4,
        "clip_range": 0.22,
        "ent_coef": 5e-4,
        "log_std_init": -1.8,
        "gamma": 0.95,
        "gae_lambda": 0.95,
        "n_epochs": 8,
        "batch_size": 256,
        "teacher_speed_mps": 11.8,
        "teacher_gain0": 0.92,
        "warm_start_episodes": 0,
    },
]


def _extract_actor_arrays(model: PPO) -> tuple[np.ndarray, ...]:
    pi_net = model.policy.mlp_extractor.policy_net
    act_net = model.policy.action_net
    return (
        pi_net[0].weight.detach().cpu().numpy().astype(np.float32),
        pi_net[0].bias.detach().cpu().numpy().astype(np.float32),
        pi_net[2].weight.detach().cpu().numpy().astype(np.float32),
        pi_net[2].bias.detach().cpu().numpy().astype(np.float32),
        act_net.weight.detach().cpu().numpy().astype(np.float32),
        act_net.bias.detach().cpu().numpy().astype(np.float32),
    )


def _solve_nom_tilt(dist_m: float, delta_z_m: float, speed_mps: float) -> float:
    lo = float(CONFIG.rl.tilt_offset_min_deg)
    hi = float(CONFIG.rl.tilt_offset_max_deg)
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        y_end, *_ = solve_rk4_dart_trajectory(
            dist_m=dist_m,
            v0=speed_mps,
            theta_launch_rad=math.radians(mid),
            target_rel_y=delta_z_m,
            dt=0.001,
        )
        if y_end < delta_z_m:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _generate_teacher_dataset_with_gains(
    n_episodes: int,
    teacher_speed_mps: float,
    teacher_gain0: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Cevrimdisi RK4 + ayarlanabilir 2B geri besleme ogretmen veri seti uretir."""
    env = BallisticDartEnv(domain_randomization=True)
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    act_speed_nom = _speed_to_act(teacher_speed_mps)
    g0 = float(teacher_gain0)
    gains = (g0, 0.85 * g0, 0.70 * g0)

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        dist_m = env.board_distance_m
        delta_z_m = env.board_height_offset_m
        nom_tilt = _solve_nom_tilt(dist_m, delta_z_m, teacher_speed_mps)
        act = np.array([_tilt_to_act(nom_tilt), act_speed_nom, 0.0], dtype=np.float32)

        for shot_idx in range(4):
            obs_list.append(obs.copy())
            act_list.append(act.copy())
            next_obs, _, terminated, _, info = env.step(act)
            if terminated:
                break
            prev_tilt = _act_to_tilt(float(act[0]))
            prev_pan = _act_to_pan(float(act[2]))
            meas_dx = float(info["meas_dx_m"])
            meas_dz = float(info["meas_dz_m"])
            gain = gains[min(shot_idx, 2)]
            corr_tilt_deg = math.degrees(math.atan2(meas_dz, max(0.5, dist_m)))
            corr_pan_deg = math.degrees(math.atan2(meas_dx, max(0.5, dist_m)))
            act = np.array(
                [
                    _tilt_to_act(prev_tilt - gain * corr_tilt_deg),
                    act_speed_nom,
                    _pan_to_act(prev_pan - gain * corr_pan_deg),
                ],
                dtype=np.float32,
            )
            obs = next_obs

    rng = np.random.default_rng(seed + 99999)
    n_aug = n_episodes * 2
    for _ in range(n_aug):
        dist_m = float(rng.uniform(1.05, 3.00))
        delta_z_m = float(rng.uniform(-0.42, 0.42))
        shot_idx = int(rng.integers(1, 4))
        prev_dx = float(rng.uniform(-0.22, 0.22))
        prev_dz = float(rng.uniform(-0.22, 0.22))
        nom_tilt = _solve_nom_tilt(dist_m, delta_z_m, teacher_speed_mps)
        prev_tilt = float(
            np.clip(
                nom_tilt + rng.uniform(-3.0, 3.0),
                CONFIG.rl.tilt_offset_min_deg,
                CONFIG.rl.tilt_offset_max_deg,
            )
        )
        prev_pan = float(rng.uniform(-8.0, 8.0))
        prev_spd = float(rng.uniform(9.5, 12.0))
        o = np.array(
            [
                np.clip((dist_m - 2.0) / 1.05, -1.0, 1.0),
                np.clip(delta_z_m / 0.45, -1.0, 1.0),
                np.clip((shot_idx / 3.0) * 2.0 - 1.0, -1.0, 1.0),
                np.clip(prev_dx / 0.25, -1.0, 1.0),
                np.clip(prev_dz / 0.25, -1.0, 1.0),
                _tilt_to_act(prev_tilt),
                _speed_to_act(prev_spd),
                _pan_to_act(prev_pan),
            ],
            dtype=np.float32,
        )
        gain = gains[min(shot_idx - 1, 2)]
        tgt_tilt = prev_tilt - gain * math.degrees(math.atan2(prev_dz, dist_m))
        tgt_pan = prev_pan - gain * math.degrees(math.atan2(prev_dx, dist_m))
        a = np.array([_tilt_to_act(tgt_tilt), act_speed_nom, _pan_to_act(tgt_pan)], dtype=np.float32)
        obs_list.append(o)
        act_list.append(a)

    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32)


def _evaluate_val_weights(
    weights: tuple[np.ndarray, ...],
    n_windless: int = 150,
    n_windy: int = 150,
    base_seed: int = 50000,
) -> tuple[float, dict[str, float]]:
    """Sizintisiz dogrulama kumesinde (seed=50000+) NumPy agirliklarini olcer."""
    w1, b1, w2, b2, w3, b3 = weights
    env = BallisticDartEnv(domain_randomization=True)
    s1_bull, s24_bull = 0, 0
    s1_errs, s24_errs, scores = [], [], []
    wl_scores, wy_scores = [], []
    total_eps = n_windless + n_windy

    for ep in range(total_eps):
        is_windless = ep < n_windless
        opts = {"wind_mps": 0.0} if is_windless else None
        obs, _ = env.reset(seed=base_seed + ep, options=opts)
        done = False
        while not done:
            act = _numpy_mlp_forward(obs, w1, b1, w2, b2, w3, b3)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
            sc = float(info["score"])
            scores.append(sc)
            (wl_scores if is_windless else wy_scores).append(sc)
            if info["shot_idx"] == 0:
                s1_errs.append(float(info["miss_dist_m"]))
                if info["bullseye"]:
                    s1_bull += 1
            else:
                s24_errs.append(float(info["miss_dist_m"]))
                if info["bullseye"]:
                    s24_bull += 1

    s1_pct = 100.0 * s1_bull / max(1, total_eps)
    s24_pct = 100.0 * s24_bull / max(1, total_eps * 3)
    mean_score = float(np.mean(scores))
    s1_cm = float(np.mean(s1_errs) * 100.0)
    s24_cm = float(np.mean(s24_errs) * 100.0)
    val_score = mean_score + 0.15 * s24_pct + 0.08 * s1_pct - 2.0 * s24_cm
    metrics = {
        "val_score": round(val_score, 4),
        "mean_score": round(mean_score, 3),
        "windless_score": round(float(np.mean(wl_scores)), 3) if wl_scores else 0.0,
        "windy_score": round(float(np.mean(wy_scores)), 3) if wy_scores else 0.0,
        "s1_bull_pct": round(s1_pct, 2),
        "s24_bull_pct": round(s24_pct, 2),
        "s1_err_cm": round(s1_cm, 3),
        "s24_err_cm": round(s24_cm, 3),
    }
    return float(val_score), metrics


class _BestCheckpointCallback(BaseCallback):
    """Periyodik dogrulamada en iyi NumPy/SB3 kontrol noktasini saklar."""

    def __init__(
        self,
        eval_every_steps: int,
        n_windless: int,
        n_windy: int,
        base_seed: int = 50000,
    ):
        super().__init__(verbose=0)
        self.eval_every_steps = max(4096, int(eval_every_steps))
        self.n_windless = int(n_windless)
        self.n_windy = int(n_windy)
        self.base_seed = int(base_seed)
        self._last_eval_steps = 0
        self.best_val_score = -1e9
        self.best_metrics: dict[str, float] = {}
        self.best_state_dict: dict[str, torch.Tensor] | None = None
        self.best_step = 0

    def record_eval(self) -> None:
        weights = _extract_actor_arrays(self.model)
        val_score, metrics = _evaluate_val_weights(
            weights,
            n_windless=self.n_windless,
            n_windy=self.n_windy,
            base_seed=self.base_seed,
        )
        if val_score > self.best_val_score or self.best_state_dict is None:
            self.best_val_score = val_score
            self.best_metrics = metrics
            self.best_state_dict = {
                k: v.detach().cpu().clone() for k, v in self.model.policy.state_dict().items()
            }
            self.best_step = int(self.num_timesteps)

    def _on_training_start(self) -> None:
        self.record_eval()
        self._last_eval_steps = int(self.num_timesteps)

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_eval_steps) >= self.eval_every_steps:
            self._last_eval_steps = int(self.num_timesteps)
            self.record_eval()
        return True

    def _on_training_end(self) -> None:
        self.record_eval()


def _train_single_ballistic_run(
    params: dict[str, Any],
    total_steps: int,
    seed: int,
    n_envs: int,
    threads: int,
    val_per_bucket: int,
    eval_every_steps: int,
    smoke: bool = False,
) -> tuple[PPO, dict[str, float], int]:
    torch.set_num_threads(max(1, int(threads)))
    vec_env = DummyVecEnv([lambda: BallisticDartEnv(domain_randomization=True) for _ in range(n_envs)])
    try:
        hidden_dim = int(params["hidden_dim"])
        lr_base = float(params["learning_rate"])
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=lambda prog, b=lr_base: max(3e-6, b * prog),
            n_steps=max(512, 4096 // max(1, n_envs)),
            batch_size=int(params["batch_size"]),
            n_epochs=int(params["n_epochs"]),
            gamma=float(params["gamma"]),
            gae_lambda=float(params["gae_lambda"]),
            clip_range=float(params["clip_range"]),
            ent_coef=float(params["ent_coef"]),
            policy_kwargs={
                "net_arch": {"pi": [hidden_dim, hidden_dim], "vf": [hidden_dim, hidden_dim]},
                "activation_fn": torch.nn.Tanh,
                "log_std_init": float(params["log_std_init"]),
            },
            seed=int(seed),
            verbose=0,
            device="cpu",
        )

        ws_eps = int(params["warm_start_episodes"])
        if smoke:
            ws_eps = min(ws_eps, 300)
        if ws_eps > 0:
            obs_d, act_d = _generate_teacher_dataset_with_gains(
                n_episodes=ws_eps,
                teacher_speed_mps=float(params["teacher_speed_mps"]),
                teacher_gain0=float(params["teacher_gain0"]),
                seed=int(seed),
            )
            _warm_start_actor(model, obs_d, act_d, epochs=25 if smoke else 100)
            _warm_start_critic(
                model,
                n_episodes=200 if smoke else 1200,
                gamma=float(params["gamma"]),
                seed=int(seed) + 700,
            )

        cb = _BestCheckpointCallback(
            eval_every_steps=eval_every_steps,
            n_windless=val_per_bucket,
            n_windy=val_per_bucket,
            base_seed=50000,
        )
        model.learn(total_timesteps=int(total_steps), callback=cb, progress_bar=False)
        if cb.best_state_dict is not None:
            model.policy.load_state_dict(copy.deepcopy(cb.best_state_dict))
        return model, dict(cb.best_metrics), int(cb.best_step)
    finally:
        vec_env.close()


def _suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "hidden_dim": trial.suggest_categorical("hidden_dim", [128, 192, 256]),
        "learning_rate": trial.suggest_float("learning_rate", 3e-5, 4e-4, log=True),
        "clip_range": trial.suggest_float("clip_range", 0.12, 0.28),
        "ent_coef": trial.suggest_float("ent_coef", 1e-5, 1.5e-3, log=True),
        "log_std_init": trial.suggest_float("log_std_init", -2.8, -1.6),
        "gamma": trial.suggest_float("gamma", 0.90, 0.99),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.90, 0.98),
        "n_epochs": trial.suggest_categorical("n_epochs", [6, 8, 10]),
        "batch_size": trial.suggest_categorical("batch_size", [256, 512]),
        "teacher_speed_mps": trial.suggest_float("teacher_speed_mps", 11.5, 12.0),
        "teacher_gain0": trial.suggest_float("teacher_gain0", 0.85, 1.05),
        "warm_start_episodes": trial.suggest_categorical("warm_start_episodes", [0, 6000]),
    }


def _write_phase1_summary(study: optuna.Study, out_dir: Path, target_trials: int) -> None:
    rows = []
    for t in study.trials:
        rows.append(
            {
                "trial": int(t.number),
                "state": t.state.name,
                "cost": round(float(t.value), 4) if t.value is not None else None,
                "params": t.params,
                "metrics": t.user_attrs.get("metrics"),
                "wall_s": t.user_attrs.get("wall_s"),
            }
        )
    rows.sort(key=lambda r: (float("inf") if r["cost"] is None else float(r["cost"])))
    atomic_write_json(
        out_dir / "phase1_summary.json",
        {"target_trials": int(target_trials), "trials": rows},
    )


def _run_optuna_worker(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    db_path = out_dir / "optuna_dart_p2.db"
    lock_path = out_dir / "optuna_dart_p2.lock"
    study, _ = init_wal_study(db_path, STUDY_NAME, ENQUEUED_TRIALS, fresh=False)
    val_bucket = 15 if args.smoke else 150
    eval_every = 4096 if args.smoke else 40000

    local_idx = [0]

    def _eval_trial(params: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        t0 = time.perf_counter()
        local_idx[0] += 1
        seed = 200 + int(args.worker_id) * 100 + local_idx[0]
        model, metrics, best_step = _train_single_ballistic_run(
            params=params,
            total_steps=int(args.trial_steps),
            seed=seed,
            n_envs=int(args.n_envs),
            threads=int(args.threads_per_worker),
            val_per_bucket=val_bucket,
            eval_every_steps=eval_every,
            smoke=bool(args.smoke),
        )
        _ = model
        wall_s = round(time.perf_counter() - t0, 2)
        val_score = float(metrics["val_score"])
        print(
            f"[P1 W{args.worker_id}] val={val_score:.3f} | score={metrics['mean_score']:.2f} | "
            f"S1={metrics['s1_bull_pct']:.1f}% S24={metrics['s24_bull_pct']:.1f}% "
            f"err24={metrics['s24_err_cm']:.2f}cm | ws={params['warm_start_episodes']} "
            f"hd={params['hidden_dim']} step={best_step} ({wall_s:.1f}s)",
            flush=True,
        )
        return -val_score, {"metrics": metrics, "best_step": best_step, "wall_s": wall_s}

    run_locked_ask_tell_optimize(
        study=study,
        lock_path=lock_path,
        n_trials=int(args.worker_trials),
        suggest_fn=_suggest_params,
        eval_fn=_eval_trial,
        after_tell_fn=lambda s: _write_phase1_summary(s, out_dir, int(args.n_trials)),
    )


def _norm_hp_vec(params: dict[str, Any]) -> np.ndarray:
    vals = []
    for k, (lo, hi, is_log) in SEARCH_BOUNDS.items():
        v = float(params[k])
        if is_log:
            u = (math.log(max(lo, v)) - math.log(lo)) / max(1e-9, math.log(hi) - math.log(lo))
        else:
            u = (v - lo) / max(1e-9, hi - lo)
        vals.append(max(0.0, min(1.0, u)))
    return np.asarray(vals, dtype=np.float64)


def _select_diverse_top_k(summary_path: Path, top_k: int) -> list[dict[str, Any]]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    complete = [t for t in data.get("trials", []) if t.get("state") == "COMPLETE" and t.get("cost") is not None]
    complete.sort(key=lambda t: float(t["cost"]))
    if not complete:
        raise RuntimeError(f"Tamamlanan Optuna denemesi yok: {summary_path}")

    chosen: list[dict[str, Any]] = []
    for min_dist in (0.35, 0.15, 0.0):
        for cand in complete:
            if len(chosen) >= int(top_k):
                break
            if any(c["trial"] == cand["trial"] for c in chosen):
                continue
            vc = _norm_hp_vec(cand["params"])
            if all(float(np.linalg.norm(vc - _norm_hp_vec(c["params"]))) >= min_dist for c in chosen):
                chosen.append(cand)
        if len(chosen) >= int(top_k):
            break
    return chosen[: int(top_k)]


def _verify_sb3_numpy_parity(model: PPO, w1, b1, w2, b2, w3, b3) -> float:
    rng = np.random.default_rng(123)
    max_diff = 0.0
    for _ in range(50):
        obs = rng.uniform(-1.0, 1.0, size=(CONFIG.rl.obs_dim,)).astype(np.float32)
        sb3_act, _ = model.predict(obs, deterministic=True)
        sb3_act = np.clip(sb3_act, -1.0, 1.0)
        np_act = _numpy_mlp_forward(obs, w1, b1, w2, b2, w3, b3)
        diff = float(np.max(np.abs(sb3_act - np_act)))
        if diff > max_diff:
            max_diff = diff
    if max_diff >= 1e-4:
        raise AssertionError(f"SB3 vs NumPy parity hatasi: max_diff={max_diff:.6e}")
    return max_diff


def _run_final_worker(args: argparse.Namespace) -> None:
    manifest_path = Path(args.out_dir) / "final_manifest.json"
    jobs = json.loads(manifest_path.read_text(encoding="utf-8"))["jobs"]
    my_jobs = [j for idx, j in enumerate(jobs) if (idx % int(args.workers)) == int(args.worker_id)]
    val_bucket = 15 if args.smoke else 150
    eval_every = 4096 if args.smoke else 45000

    for job in my_jobs:
        npz_path = Path(job["npz_path"])
        zip_path = Path(job["zip_path"])
        meta_path = Path(job["meta_path"])
        if npz_path.exists() and zip_path.exists() and meta_path.exists():
            print(f"[P2 W{args.worker_id}] Resume skip: {npz_path.name}", flush=True)
            continue

        npz_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        model, val_metrics, best_step = _train_single_ballistic_run(
            params=job["params"],
            total_steps=int(args.final_steps),
            seed=int(job["seed"]),
            n_envs=int(args.n_envs),
            threads=int(args.threads_per_worker),
            val_per_bucket=val_bucket,
            eval_every_steps=eval_every,
            smoke=bool(args.smoke),
        )
        w1, b1, w2, b2, w3, b3 = _export_sb3_ppo_to_npz(model, npz_path)
        parity_diff = _verify_sb3_numpy_parity(model, w1, b1, w2, b2, w3, b3)
        model.save(str(zip_path))

        meta = {
            "model_id": job["model_id"],
            "rank_idx": int(job["rank_idx"]),
            "trial": int(job["trial"]),
            "seed": int(job["seed"]),
            "best_step": int(best_step),
            "parity_max_diff": parity_diff,
            "val_metrics": val_metrics,
            "params": job["params"],
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        atomic_write_json(meta_path, meta)
        print(
            f"[P2 W{args.worker_id}] {job['model_id']} | val={val_metrics['val_score']:.3f} | "
            f"score={val_metrics['mean_score']:.2f} | S24={val_metrics['s24_bull_pct']:.1f}% "
            f"({meta['wall_s']:.1f}s)",
            flush=True,
        )


def _launch_workers(role: str, extra_lists: list[list[str]]) -> None:
    procs: list[tuple[int, subprocess.Popen]] = []
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        for wid, extra in enumerate(extra_lists):
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--role",
                role,
                "--worker-id",
                str(wid),
                *extra,
            ]
            procs.append((wid, subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env)))
        failed = []
        for wid, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append(f"{role} worker {wid} rc={rc}")
        if failed:
            raise RuntimeError("; ".join(failed))
    finally:
        for _, p in procs:
            if p.poll() is None:
                kill_process_tree(p)


def _bench_score(all_m: dict[str, Any]) -> float:
    return (
        float(all_m["overall_mean_score"])
        + 0.12 * float(all_m["shots24_bullseye_pct"])
        + 0.06 * float(all_m["shot1_bullseye_pct"])
        - 1.5 * float(all_m["shots24_mean_err_cm"])
    )


def _eval_and_eliminate(
    out_dir: Path,
    manifest_jobs: list[dict[str, Any]],
    n_windless: int,
    n_windy: int,
    webots_top_n: int,
    smoke: bool,
) -> Path:
    entries: list[tuple[str, Path]] = [("baseline_current", BASELINE_NPZ)]
    for job in manifest_jobs:
        entries.append((job["model_id"], Path(job["npz_path"])))

    bench_rows: list[dict[str, Any]] = []
    for model_id, npz_path in entries:
        ctrl = RLBallistics(models_dir=npz_path.parent, model_name=npz_path.name)
        res = _run_controller_eval(
            model_id,
            ctrl,
            is_legacy=False,
            n_windless=n_windless,
            n_windy=n_windy,
            base_seed=20000,
        )
        res_dict = {k: dataclasses.asdict(v) for k, v in res.items()}
        b_score = _bench_score(res_dict["all"])
        row = {
            "model_id": model_id,
            "npz_path": str(npz_path),
            "bench_score": round(b_score, 4),
            "eval_500ep": res_dict,
        }
        bench_rows.append(row)
        print(
            f"[500-EP] {model_id:18s} | score={res_dict['all']['overall_mean_score']:.2f} | "
            f"S1={res_dict['all']['shot1_bullseye_pct']:.2f}% ({res_dict['all']['shot1_mean_err_cm']:.2f}cm) | "
            f"S24={res_dict['all']['shots24_bullseye_pct']:.2f}% ({res_dict['all']['shots24_mean_err_cm']:.2f}cm) | "
            f"windyS24={res_dict['windy']['shots24_bullseye_pct']:.2f}%",
            flush=True,
        )

    cands_only = [r for r in bench_rows if r["model_id"] != "baseline_current"]
    cands_only.sort(key=lambda r: float(r["bench_score"]), reverse=True)
    baseline_row = next(r for r in bench_rows if r["model_id"] == "baseline_current")

    webots_targets = [baseline_row, *cands_only[: int(webots_top_n)]]
    cl_rt = _load_cl_runtime()
    wb_scenarios = [("windless", 0.0, 14.0 if smoke else 18.0)]
    if not smoke:
        wb_scenarios.extend([("wind_p20", +2.0, 18.0), ("wind_m25", -2.5, 18.0)])

    for idx, row in enumerate(webots_targets):
        wb_out: dict[str, Any] = {}
        for s_idx, (sname, w_mps, dur_s) in enumerate(wb_scenarios):
            extra = {"DART_BALLISTIC_MODEL": row["npz_path"]} if row["model_id"] != "baseline_current" else None
            wb_out[sname] = run_dart_scenario(
                cl_rt,
                name=f"p2_{row['model_id']}_{sname}",
                target_x=0.0,
                target_y=1.65,
                target_z=1.05,
                wind_mps=w_mps,
                target_spec="BULL",
                rotating_dps=0.0,
                max_sim_time_s=dur_s,
                port=1380 + (idx * 3 + s_idx) % 20,
                extra_env=extra,
            )
        tot_miss = sum(int(v["miss_count"]) for v in wb_out.values())
        mean_sc = float(np.mean([float(v["mean_score"]) for v in wb_out.values()]))
        rads = [float(v["mean_radial_err_cm"]) for v in wb_out.values() if v["mean_radial_err_cm"] is not None]
        mean_rad = float(np.mean(rads)) if rads else 999.0
        row["webots_closed_loop"] = {
            "total_misses": tot_miss,
            "mean_score": round(mean_sc, 2),
            "mean_radial_err_cm": round(mean_rad, 2),
            "scenarios": wb_out,
        }
        print(
            f"[WEBOTS] {row['model_id']:18s} | misses={tot_miss} | "
            f"mean_score={mean_sc:.2f} | mean_rad={mean_rad:.2f} cm",
            flush=True,
        )

    report = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline": baseline_row,
        "ranked_candidates": cands_only,
        "best_candidate": cands_only[0] if cands_only else None,
    }
    report_path = out_dir / "REPORT.json"
    atomic_write_json(report_path, report)
    print(f"[RAPOR KAYDEDILDI] {report_path}", flush=True)
    return report_path


def run_orchestrator(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "optuna_dart_p2.db"

    study, _ = init_wal_study(
        db_path=db_path,
        study_name=STUDY_NAME,
        enqueued_trials=ENQUEUED_TRIALS,
        fresh=bool(args.fresh),
        ckpt_path=out_dir / "phase1_summary.json",
    )
    finished = sum(
        1 for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    )
    remaining = max(0, int(args.n_trials) - finished)
    print(
        f"[P1] Hedef={args.n_trials}, Tamamlanan={finished}, Kalan={remaining}, "
        f"Isci={args.workers}, Adim={args.trial_steps:,}",
        flush=True,
    )
    if remaining > 0:
        n_w = min(int(args.workers), remaining)
        base_q, rem = divmod(remaining, n_w)
        shares = [base_q + (1 if i < rem else 0) for i in range(n_w)]
        worker_args = []
        for sh in shares:
            wa = [
                "--out-dir",
                str(out_dir),
                "--n-trials",
                str(args.n_trials),
                "--trial-steps",
                str(args.trial_steps),
                "--n-envs",
                str(args.n_envs),
                "--threads-per-worker",
                str(args.threads_per_worker),
                "--worker-trials",
                str(sh),
            ]
            if args.smoke:
                wa.append("--smoke")
            worker_args.append(wa)
        _launch_workers("optuna-worker", worker_args)

    _write_phase1_summary(study, out_dir, int(args.n_trials))
    top_configs = _select_diverse_top_k(out_dir / "phase1_summary.json", top_k=int(args.top_k))

    jobs: list[dict[str, Any]] = []
    final_dir = out_dir / "final_models"
    for r_idx, cfg in enumerate(top_configs, start=1):
        t_num = int(cfg["trial"])
        for s_idx in range(int(args.seeds_per_config)):
            seed = 710 + r_idx * 10 + s_idx
            model_id = f"r{r_idx}_t{t_num:03d}_s{seed}"
            jobs.append(
                {
                    "model_id": model_id,
                    "rank_idx": r_idx,
                    "trial": t_num,
                    "seed": seed,
                    "params": cfg["params"],
                    "npz_path": str(final_dir / f"{model_id}.npz"),
                    "zip_path": str(final_dir / f"{model_id}.zip"),
                    "meta_path": str(final_dir / f"{model_id}_meta.json"),
                }
            )
    atomic_write_json(out_dir / "final_manifest.json", {"jobs": jobs})

    n_final_workers = min(max(1, int(args.final_workers)), len(jobs))
    f_args = []
    for _ in range(n_final_workers):
        fa = [
            "--out-dir",
            str(out_dir),
            "--workers",
            str(n_final_workers),
            "--final-steps",
            str(args.final_steps),
            "--n-envs",
            str(args.n_envs),
            "--threads-per-worker",
            str(args.threads_per_worker),
        ]
        if args.smoke:
            fa.append("--smoke")
        f_args.append(fa)
    _launch_workers("final-worker", f_args)

    n_wl = 10 if args.smoke else 250
    n_wy = 10 if args.smoke else 250
    webots_top = 1 if args.smoke else 4
    _eval_and_eliminate(
        out_dir=out_dir,
        manifest_jobs=jobs,
        n_windless=n_wl,
        n_windy=n_wy,
        webots_top_n=webots_top,
        smoke=bool(args.smoke),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dart Policy 2 paralel Optuna + Webots optimizasyonu")
    p.add_argument("--role", choices=("orchestrator", "optuna-worker", "final-worker"), default="orchestrator")
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--worker-trials", type=int, default=6)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--final-workers", type=int, default=3)
    p.add_argument("--n-trials", type=int, default=24)
    p.add_argument("--trial-steps", type=int, default=120000)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--seeds-per-config", type=int, default=3)
    p.add_argument("--final-steps", type=int, default=450000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--threads-per-worker", type=int, default=2)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke and args.role == "orchestrator":
        args.workers = 2
        args.final_workers = 1
        args.n_trials = 4
        args.trial_steps = 8192
        args.top_k = 1
        args.seeds_per_config = 1
        args.final_steps = 8192
        args.n_envs = 4
    return args


def main() -> None:
    args = parse_args()
    if args.role == "orchestrator":
        run_orchestrator(args)
    elif args.role == "optuna-worker":
        _run_optuna_worker(args)
    else:
        _run_final_worker(args)


if __name__ == "__main__":
    main()
