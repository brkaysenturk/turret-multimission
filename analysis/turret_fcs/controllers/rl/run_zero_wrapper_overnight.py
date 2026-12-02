#!/usr/bin/env python3
"""
================================================================================
MODUL: GECE BOYU TAM 0-WRAPPER (21-D PRIVILEGED CAPSPPO) EGITIM & WEBOTS ELEME
================================================================================
Uretim modellerini (rl_v2-1_policy.npz) ve CONFIG'i hic ezmeden:
  - Faz 1: 21-D ham gozlem (6-kare hata + dist + 4-kare eylem; gear_dir ve d_err EMA yok)
           + 9-D Asimetrik Privileged Critic (30-D egitim, 21-D tek-gecis cikarim)
           + Equivariant FiLM + Batched CAPSPPO uzerinde paralel Optuna TPE taramasi
           (SQLite WAL + --resume + Seed-1 MedianPruner + 4-paket Webots-vekili skor).
  - Faz 2: Parametre uzayinda cesitlendirilmis Top-K adayi N seed x M adim paralel egitir
           ve ardindan tum final modelleri tek kalici Webots oturumunda GERCEK 0-WRAPPER
           olarak 10 senaryoda yaristirip OVERNIGHT_REPORT.md uretir.

Kullanim (Tam Gece Kosusu ~14-17 saat):
    python analysis/turret_fcs/controllers/rl/run_zero_wrapper_overnight.py

Hizli Duman Testi (Smoke Test):
    python analysis/turret_fcs/controllers/rl/run_zero_wrapper_overnight.py --smoke --out-dir ...
================================================================================
"""

from __future__ import annotations

import argparse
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

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str(ROOT),
    str(ROOT / "turret_fcs"),
    str(ROOT / "analysis" / "turret_fcs"),
    str(ROOT / "turret_fcs" / "rl"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analysis.turret_fcs.controllers.p.optimize_p_controller_webots import (  # noqa: E402
    STATIC_GUARD_SCENARIO,
    TUNING_SCENARIOS,
    WORLD,
    _reset_bytetrack,
    _score_det_arrays,
    _set_balloon_pose,
    compute_static_guard_penalty,
)
from analysis.turret_fcs.controllers.rl.export_rl_policy import export  # noqa: E402
from analysis.turret_fcs.webots_optuna_runtime import (  # noqa: E402
    CrossProcessFileLock,
    atomic_write_json,
    cleanup_webots,
    create_extern_world,
    init_wal_study,
    launch_webots_extern,
    make_rdb_storage,
    setup_webots_python_env,
    snap_motors_to_zero,
)
from turret_fcs.config import CONFIG  # noqa: E402

DEFAULT_OUT_DIR = ROOT / "turret_fcs" / "rl" / "models" / "overnight_zero_wrapper"

# 9-D arama uzayi: (lo, hi, is_log)
SEARCH_SPACE: dict[str, tuple[float, float, bool]] = {
    "caps_s": (0.015, 0.450, True),
    "caps_t": (0.005, 0.250, True),
    "l1_u": (0.001, 0.010, True),
    "l1_du": (0.003, 0.025, True),
    "hinge_tol_deg": (0.08, 0.28, False),
    "mu_du": (0.15, 0.85, True),
    "lambda_u": (0.003, 0.030, True),
    "progress_gain": (1.50, 3.20, False),
    "learning_rate": (2.5e-4, 7.5e-4, True),
}

WARM_START_TRIALS: list[dict[str, float]] = [
    {
        "caps_s": 0.12,
        "caps_t": 0.05,
        "l1_u": 0.004,
        "l1_du": 0.010,
        "hinge_tol_deg": 0.16,
        "mu_du": 0.45,
        "lambda_u": 0.010,
        "progress_gain": 2.20,
        "learning_rate": 5.0e-4,
    },
    {
        "caps_s": 0.04,
        "caps_t": 0.02,
        "l1_u": 0.0025,
        "l1_du": 0.007,
        "hinge_tol_deg": 0.12,
        "mu_du": 0.30,
        "lambda_u": 0.008,
        "progress_gain": 2.40,
        "learning_rate": 5.5e-4,
    },
    {
        "caps_s": 0.25,
        "caps_t": 0.10,
        "l1_u": 0.006,
        "l1_du": 0.016,
        "hinge_tol_deg": 0.22,
        "mu_du": 0.65,
        "lambda_u": 0.015,
        "progress_gain": 2.00,
        "learning_rate": 4.2e-4,
    },
]


def make_cosine_lr(base_lr: float, floor_lr: float = 3e-5):
    base = float(base_lr)
    floor = min(float(floor_lr), base)

    def _sched(progress_remaining: float) -> float:
        p = max(0.0, min(1.0, float(progress_remaining)))
        return floor + 0.5 * (base - floor) * (1.0 + math.cos(math.pi * (1.0 - p)))

    return _sched


def _sign_flip_rate_deg(steps_deg: np.ndarray, thresh_deg: float = 0.05) -> float:
    arr = np.asarray(steps_deg, dtype=np.float64)
    moves = arr[np.abs(arr) >= float(thresh_deg)]
    if moves.size < 3:
        return 0.0
    return float(np.mean(np.sign(moves[1:]) != np.sign(moves[:-1])) * 100.0)


def _true_err_deg(env) -> tuple[float, float]:
    az = math.degrees(math.atan2(float(env.target_pos_3d[0]), max(0.1, float(env.target_pos_3d[2]))))
    el = math.degrees(
        math.atan2(
            float(env.target_pos_3d[1]),
            max(0.1, math.hypot(float(env.target_pos_3d[0]), float(env.target_pos_3d[2]))),
        )
    )
    return float(az - env.turret_pan), float(el - env.turret_tilt)


def _make_train_env(params: dict[str, float], use_sysid: bool = False):
    from stable_baselines3.common.monitor import Monitor
    from turret_fcs.rl.turret_env import TurretEnv

    return Monitor(
        TurretEnv(
            render_mode=None,
            latency_steps=3,
            lambda_u=float(params["lambda_u"]),
            mu_du=float(params["mu_du"]),
            progress_gain=float(params["progress_gain"]),
            error_gain=0.025,
            backlash_deg=None,
            enable_randomization=True,
            sysid_profile=None if use_sysid else False,
            ode_tau_s=0.015,
            scenario_mix="balanced",
            correlated_jitter=True,
            fractional_delay_dr=True,
            zero_wrapper_reward=True,
            obs_mode="raw_history_21",
            privileged_critic=True,
            l1_u=float(params["l1_u"]),
            l1_du=float(params["l1_du"]),
            hinge_tol_deg=float(params["hinge_tol_deg"]),
            precision_gain=0.22,
        )
    )


def _make_eval_env():
    from turret_fcs.rl.turret_env import TurretEnv

    return TurretEnv(
        render_mode=None,
        latency_steps=3,
        enable_randomization=False,
        sysid_profile=False,
        ode_tau_s=0.015,
        scenario_mix="balanced",
        correlated_jitter=True,
        fractional_delay_dr=True,
        zero_wrapper_reward=True,
        obs_mode="raw_history_21",
        privileged_critic=True,
    )


def _reseed_eval_obs(env) -> np.ndarray:
    az0 = math.degrees(math.atan2(float(env.target_pos_3d[0]), max(0.1, float(env.target_pos_3d[2]))))
    el0 = math.degrees(
        math.atan2(
            float(env.target_pos_3d[1]),
            max(0.1, math.hypot(float(env.target_pos_3d[0]), float(env.target_pos_3d[2]))),
        )
    )
    env._prev_target_az_el = (az0, el0)
    env._target_ang_vel_dps = (0.0, 0.0)
    sensor_obs = env._get_sensor_obs()
    env.init_err_sign = np.array(
        [
            math.copysign(1.0, float(env.true_err_norm[i])) if abs(float(env.true_err_norm[i])) > 0.08 else 0.0
            for i in (0, 1)
        ],
        dtype=np.float32,
    )
    env.prev_true_err_norm = env.true_err_norm.copy()
    env.obs_queue.clear()
    for _ in range(env.latency_steps + 1):
        env.obs_queue.append(sensor_obs.copy())
    env._obs_time_queue.clear()
    env._obs_time_queue.append((0.0, sensor_obs.copy()))
    init_err_2d = np.array([float(sensor_obs[0]), float(sensor_obs[1])], dtype=np.float32)
    env.err_history.clear()
    for _ in range(env.err_history_len):
        env.err_history.append(init_err_2d.copy())
    return env._get_obs(delayed_sensor=sensor_obs)


def evaluate_zero_wrapper_21d(model, fast_smoke: bool = False) -> tuple[float, dict[str, float]]:
    """
    4-Paket Webots-vekili degerlendirme (21-D tek-gecis ham politika, 0 wrapper):
      1. Dinamik ceviklik (sine_agile / figure8)
      2. Kose girisi (P8 eslenigi, pan+tilt ters backlash)
      3. P0_200cm dikey statik basamak klonu (+6.3 deg tilt, compute_static_guard_penalty)
      4. Yakin-kilit (near_lock + 3.5 px jitter)
    """
    dyn_seeds = [100, 101] if fast_smoke else list(range(100, 116))
    corner_seeds = [200, 201] if fast_smoke else list(range(200, 210))
    p0_seeds = [300, 301] if fast_smoke else list(range(300, 308))
    nl_seeds = [400, 401] if fast_smoke else list(range(400, 408))

    # 1. Dinamik ceviklik
    dyn_errs_deg, dyn_flips, dyn_jerks = [], [], []
    dyn_lock_frames, dyn_total_frames = 0, 0
    for idx, seed in enumerate(dyn_seeds):
        env = _make_eval_env()
        env.reset(seed=seed)
        env.yolo_noise_std = 3.0
        env.enable_randomization = True
        env.trajectory_type = "sine_agile" if (idx % 2 == 0) else "figure8"
        start_z = 1.56 if (idx % 3 == 0) else 2.56
        dist_scale = start_z / 1.615
        env._sine_ax = 0.50 * dist_scale
        env._sine_ay = 0.15 * dist_scale
        env._sine_wx = 0.72
        env._sine_wy = 0.90 if env.trajectory_type == "sine_agile" else 1.44
        env.phase = float((idx * 0.7) % (2.0 * math.pi))
        env._phase2 = float((idx * 1.1) % (2.0 * math.pi))
        env.target_pos_3d = np.array(
            [
                env._sine_ax * math.sin(env.phase),
                env._sine_ay * math.sin(env._phase2 if env.trajectory_type == "sine_agile" else 2.0 * env.phase),
                start_z,
            ],
            dtype=np.float32,
        )
        obs = _reseed_eval_obs(env)

        steps_p, steps_t = [], []
        for _ in range(180):
            act, _ = model.predict(obs, deterministic=True)
            act = np.clip(np.asarray(act, dtype=np.float32).reshape(2), -1.0, 1.0)
            steps_p.append(float(act[0]) * env.max_step_pan_deg)
            steps_t.append(float(act[1]) * env.max_step_tilt_deg)
            obs, _, term, trunc, _ = env.step(act)
            ep, et = _true_err_deg(env)
            err_deg = math.hypot(ep, et)
            dyn_errs_deg.append(err_deg)
            dyn_total_frames += 1
            if err_deg <= 1.70:
                dyn_lock_frames += 1
            if term or trunc:
                break
        sp, st = np.asarray(steps_p), np.asarray(steps_t)
        dyn_flips.append(0.5 * (_sign_flip_rate_deg(sp) + _sign_flip_rate_deg(st)))
        if len(sp) > 2:
            dyn_jerks.append(float(0.5 * (np.mean(np.abs(np.diff(sp))) + np.mean(np.abs(np.diff(st))))))

    # 2. Kose girisi (P8 proxy)
    c_overshoots, c_settle_errs, c_flips = [], [], []
    c_lock_frames, c_total_frames = 0, 0
    for idx, seed in enumerate(corner_seeds):
        env = _make_eval_env()
        env.reset(seed=seed)
        env.yolo_noise_std = 3.0
        env.enable_randomization = True
        env.trajectory_type = "corner_static"
        sp_sign = 1.0 if (idx % 2 == 0) else -1.0
        st_sign = 1.0 if ((idx // 2) % 2 == 0) else -1.0
        tx = 2.0 * math.tan(math.radians(sp_sign * 16.0))
        ty = math.hypot(tx, 2.0) * math.tan(math.radians(st_sign * 5.5))
        env.target_pos_3d = np.array([tx, ty, 2.0], dtype=np.float32)
        env.target_vel_3d = np.zeros(3, dtype=np.float32)
        env.cmd_pan_deg = -sp_sign * (0.5 * env.backlash_deg)
        env.servo_lag_pan_deg = env.cmd_pan_deg
        env.gear_dir_pan = -sp_sign
        env.cmd_tilt_deg = -st_sign * (0.5 * env.backlash_deg)
        env.servo_lag_tilt_deg = env.cmd_tilt_deg
        env.gear_dir_tilt = -st_sign
        obs = _reseed_eval_obs(env)

        steps_p, steps_t = [], []
        max_over = 0.0
        for step_i in range(160):
            act, _ = model.predict(obs, deterministic=True)
            act = np.clip(np.asarray(act, dtype=np.float32).reshape(2), -1.0, 1.0)
            steps_p.append(float(act[0]) * env.max_step_pan_deg)
            steps_t.append(float(act[1]) * env.max_step_tilt_deg)
            obs, _, term, trunc, _ = env.step(act)
            ep, et = _true_err_deg(env)
            max_over = max(max_over, max(0.0, -sp_sign * ep - 0.70))
            if step_i >= 32:
                err_deg = math.hypot(ep, et)
                c_settle_errs.append(err_deg)
                c_total_frames += 1
                if err_deg <= 1.70:
                    c_lock_frames += 1
            if term or trunc:
                break
        c_overshoots.append(max_over)
        sp, st = np.asarray(steps_p[32:]), np.asarray(steps_t[32:])
        if len(sp) > 3:
            c_flips.append(0.5 * (_sign_flip_rate_deg(sp) + _sign_flip_rate_deg(st)))

    # 3. Webots P0_200cm dikey statik basamak klonu (+6.3 deg)
    p0_penalties, p0_settle_rms_list, p0_settle_flip_list = [], [], []
    for idx, seed in enumerate(p0_seeds):
        env = _make_eval_env()
        env.reset(seed=seed)
        env.yolo_noise_std = 2.0
        env.enable_randomization = True
        env.trajectory_type = "static"
        env.target_pos_3d = np.array([0.0, 0.215, 1.945], dtype=np.float32)
        env.target_vel_3d = np.zeros(3, dtype=np.float32)
        dir_p = 1.0 if (idx % 2 == 0) else -1.0
        dir_t = 1.0 if ((idx // 2) % 2 == 0) else -1.0
        env.cmd_pan_deg = dir_p * (0.5 * env.backlash_deg)
        env.servo_lag_pan_deg = env.cmd_pan_deg
        env.gear_dir_pan = dir_p
        env.cmd_tilt_deg = dir_t * (0.5 * env.backlash_deg)
        env.servo_lag_tilt_deg = env.cmd_tilt_deg
        env.gear_dir_tilt = dir_t
        obs = _reseed_eval_obs(env)

        errs_all, steps_p, steps_t, locks_all = [], [], [], []
        for _ in range(109):
            act, _ = model.predict(obs, deterministic=True)
            act = np.clip(np.asarray(act, dtype=np.float32).reshape(2), -1.0, 1.0)
            steps_p.append(float(act[0]) * env.max_step_pan_deg)
            steps_t.append(float(act[1]) * env.max_step_tilt_deg)
            obs, _, term, trunc, _ = env.step(act)
            ep, et = _true_err_deg(env)
            err_deg = math.hypot(ep, et)
            errs_all.append(err_deg)
            locks_all.append(1.0 if err_deg <= 1.70 else 0.0)
            if term or trunc:
                break

        settle_idx = 30
        sp_arr = np.asarray(steps_p)
        st_arr = np.asarray(steps_t)
        s_rms = float(math.sqrt(float(np.mean(np.square(errs_all[settle_idx:])))))
        s_lock = float(np.mean(locks_all[settle_idx:]) * 100.0)
        s_flip = 0.5 * (_sign_flip_rate_deg(sp_arr[settle_idx:]) + _sign_flip_rate_deg(st_arr[settle_idx:]))
        full_flip = 0.5 * (_sign_flip_rate_deg(sp_arr) + _sign_flip_rate_deg(st_arr))
        p0_m = {
            "rms_deg": float(math.sqrt(float(np.mean(np.square(errs_all))))),
            "lock_pct": float(np.mean(locks_all) * 100.0),
            "flip_pct": full_flip,
            "settle_rms_deg": s_rms,
            "settle_lock_pct": s_lock,
            "settle_flip_pct": s_flip,
        }
        p0_penalties.append(compute_static_guard_penalty(p0_m))
        p0_settle_rms_list.append(s_rms)
        p0_settle_flip_list.append(s_flip)

    # 4. Yakin-kilit ters backlash stres testi
    nl_rms_list, nl_flips = [], []
    for idx, seed in enumerate(nl_seeds):
        env = _make_eval_env()
        env.reset(seed=seed)
        env.yolo_noise_std = 3.5
        env.enable_randomization = True
        env.trajectory_type = "near_lock"
        sign = 1.0 if (idx % 2 == 0) else -1.0
        env.target_pos_3d = np.array([sign * 0.042, sign * 0.015, 2.0], dtype=np.float32)
        env.target_vel_3d = np.zeros(3, dtype=np.float32)
        env.cmd_pan_deg = -sign * (0.5 * env.backlash_deg)
        env.servo_lag_pan_deg = env.cmd_pan_deg
        env.gear_dir_pan = -sign
        env.cmd_tilt_deg = -sign * (0.5 * env.backlash_deg)
        env.servo_lag_tilt_deg = env.cmd_tilt_deg
        env.gear_dir_tilt = -sign
        obs = _reseed_eval_obs(env)

        errs_tail, steps_p, steps_t = [], [], []
        for step_i in range(150):
            act, _ = model.predict(obs, deterministic=True)
            act = np.clip(np.asarray(act, dtype=np.float32).reshape(2), -1.0, 1.0)
            steps_p.append(float(act[0]) * env.max_step_pan_deg)
            steps_t.append(float(act[1]) * env.max_step_tilt_deg)
            obs, _, term, trunc, _ = env.step(act)
            if step_i >= 35:
                ep, et = _true_err_deg(env)
                errs_tail.append(math.hypot(ep, et))
            if term or trunc:
                break
        nl_rms_list.append(float(math.sqrt(float(np.mean(np.square(errs_tail))))))
        sp, st = np.asarray(steps_p[35:]), np.asarray(steps_t[35:])
        nl_flips.append(0.5 * (_sign_flip_rate_deg(sp) + _sign_flip_rate_deg(st)))

    dyn_rms_deg = float(math.sqrt(float(np.mean(np.square(dyn_errs_deg)))))
    dyn_lock_pct = float(100.0 * dyn_lock_frames / max(1, dyn_total_frames))
    dyn_flip_pct = float(np.mean(dyn_flips))
    dyn_jerk_deg = float(np.mean(dyn_jerks)) if dyn_jerks else 0.0

    corner_over_deg = float(np.mean(c_overshoots))
    corner_rms_deg = float(math.sqrt(float(np.mean(np.square(c_settle_errs)))))
    corner_lock_pct = float(100.0 * c_lock_frames / max(1, c_total_frames))
    corner_flip_pct = float(np.mean(c_flips)) if c_flips else 0.0

    p0_pen = float(np.mean(p0_penalties))
    p0_settle_rms = float(np.mean(p0_settle_rms_list))
    p0_settle_flip = float(np.mean(p0_settle_flip_list))

    nl_rms_deg = float(np.mean(nl_rms_list))
    nl_flip_pct = float(np.mean(nl_flips))

    # Webots ile uyumlu bilesik maliyet
    cost = (
        16.0 * dyn_rms_deg
        - 1.30 * dyn_lock_pct
        + 1.6 * dyn_flip_pct
        + 18.0 * dyn_jerk_deg
        + 12.0 * corner_rms_deg
        + 18.0 * corner_over_deg
        - 1.00 * corner_lock_pct
        + 1.6 * corner_flip_pct
        + 0.65 * p0_pen
        + 10.0 * p0_settle_rms
        + 14.0 * nl_rms_deg
        + 2.5 * nl_flip_pct
    )

    metrics = {
        "dyn_rms_deg": round(dyn_rms_deg, 4),
        "dyn_lock_pct": round(dyn_lock_pct, 2),
        "dyn_flip_pct": round(dyn_flip_pct, 2),
        "dyn_jerk_deg": round(dyn_jerk_deg, 4),
        "corner_over_deg": round(corner_over_deg, 4),
        "corner_rms_deg": round(corner_rms_deg, 4),
        "corner_lock_pct": round(corner_lock_pct, 2),
        "corner_flip_pct": round(corner_flip_pct, 2),
        "p0_pen": round(p0_pen, 3),
        "p0_settle_rms_deg": round(p0_settle_rms, 4),
        "p0_settle_flip_pct": round(p0_settle_flip, 2),
        "nl_rms_deg": round(nl_rms_deg, 4),
        "nl_flip_pct": round(nl_flip_pct, 2),
    }
    return float(cost), metrics


def _train_single_model(
    params: dict[str, float],
    timesteps: int,
    seed: int,
    n_envs: int,
    threads: int,
    save_zip_path: Path | None = None,
    export_npz: bool = False,
):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv
    from turret_fcs.rl.symmetric_policy import CAPSPPO, SymmetricTurretPolicy

    torch.set_num_threads(max(1, int(threads)))
    vec_env = DummyVecEnv([lambda: _make_train_env(params) for _ in range(max(1, int(n_envs)))])
    model = CAPSPPO(
        policy=SymmetricTurretPolicy,
        env=vec_env,
        learning_rate=make_cosine_lr(float(params["learning_rate"]), floor_lr=3e-5),
        n_steps=max(256, 2048 // max(1, int(n_envs))),
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0007,
        seed=int(seed),
        verbose=0,
        device="cpu",
        caps_lambda_s=float(params["caps_s"]),
        caps_lambda_t=float(params["caps_t"]),
        policy_kwargs={
            "hidden_dim": 96,
            "vf_hidden_dim": 256,
            "actor_obs_dim": 21,
        },
    )
    model.learn(total_timesteps=int(timesteps), progress_bar=False)
    vec_env.close()

    npz_path = None
    if save_zip_path is not None:
        save_zip_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_zip_path))
        if export_npz:
            npz_path = export(save_zip_path, symmetric=True)
    return model, npz_path


def _write_phase1_summary(study: optuna.Study, out_dir: Path, target_trials: int) -> dict[str, Any]:
    trials = study.get_trials(deepcopy=False)
    complete = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in trials if t.state == optuna.trial.TrialState.PRUNED]
    complete.sort(key=lambda t: float(t.value))

    records = []
    for t in sorted(trials, key=lambda x: x.number):
        if t.state not in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED):
            continue
        records.append(
            {
                "trial": int(t.number),
                "state": t.state.name,
                "cost": None if t.value is None else float(t.value),
                "params": {k: float(v) for k, v in t.params.items()},
                "metrics": t.user_attrs.get("metrics", {}),
                "wall_s": t.user_attrs.get("wall_s"),
            }
        )

    best = complete[0] if complete else None
    payload = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_trials": int(target_trials),
        "n_complete": len(complete),
        "n_pruned": len(pruned),
        "best_trial": int(best.number) if best is not None else None,
        "best_cost": float(best.value) if best is not None else None,
        "best_params": {k: float(v) for k, v in best.params.items()} if best is not None else {},
        "best_metrics": best.user_attrs.get("metrics", {}) if best is not None else {},
        "trials": records,
    }
    atomic_write_json(out_dir / "phase1_summary.json", payload)
    return payload


def _suggest_from_space(trial: optuna.Trial) -> dict[str, float]:
    out = {}
    for name, (lo, hi, is_log) in SEARCH_SPACE.items():
        out[name] = float(trial.suggest_float(name, lo, hi, log=is_log))
    return out


def _run_phase1_worker(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    db_path = out_dir / "phase1_optuna.db"
    lock_path = db_path.with_suffix(".lock")
    study_name = "zero_wrapper_21d_capsppo"

    storage = make_rdb_storage(db_path)
    sampler = optuna.samplers.TPESampler(
        seed=1001 + 37 * int(args.worker_id),
        n_startup_trials=max(4, min(20, int(args.trials) // 4)),
        multivariate=True,
    )
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=max(3, min(20, int(args.trials) // 4)),
        n_warmup_steps=0,
    )
    study = optuna.load_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        pruner=pruner,
    )

    for _ in range(int(args.worker_trials)):
        with CrossProcessFileLock(lock_path):
            trial = study.ask()
            params = _suggest_from_space(trial)
            trial_num = int(trial.number)

        t0 = time.perf_counter()
        seed1 = 100 + 2 * trial_num
        m1, _ = _train_single_model(
            params=params,
            timesteps=args.screen_steps,
            seed=seed1,
            n_envs=args.n_envs,
            threads=args.threads_per_worker,
        )
        c1, met1 = evaluate_zero_wrapper_21d(m1, fast_smoke=args.smoke)

        pruned = False
        if int(args.screen_seeds) >= 2:
            with CrossProcessFileLock(lock_path):
                trial.report(c1, step=0)
                pruned = bool(trial.should_prune())
                if pruned:
                    trial.set_user_attr("metrics", met1)
                    trial.set_user_attr("wall_s", round(time.perf_counter() - t0, 2))
                    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                    _write_phase1_summary(study, out_dir, args.trials)

        if pruned:
            print(
                f"[P1 W{args.worker_id} T#{trial_num:02d}] PRUNED after S1 (cost={c1:.2f}, "
                f"dyn_lock={met1['dyn_lock_pct']:.1f}%, p0_flip={met1['p0_settle_flip_pct']:.2f}%)",
                flush=True,
            )
            continue

        if int(args.screen_seeds) >= 2:
            seed2 = seed1 + 1
            m2, _ = _train_single_model(
                params=params,
                timesteps=args.screen_steps,
                seed=seed2,
                n_envs=args.n_envs,
                threads=args.threads_per_worker,
            )
            c2, met2 = evaluate_zero_wrapper_21d(m2, fast_smoke=args.smoke)
            final_cost = float(0.5 * (c1 + c2) + 0.25 * max(c1, c2))
            merged_met = {
                k: round(0.5 * (float(met1[k]) + float(met2[k])), 4) for k in met1
            }
            merged_met["c1"] = round(c1, 3)
            merged_met["c2"] = round(c2, 3)
        else:
            final_cost = float(c1)
            merged_met = met1

        wall_s = round(time.perf_counter() - t0, 2)
        with CrossProcessFileLock(lock_path):
            trial.set_user_attr("metrics", merged_met)
            trial.set_user_attr("wall_s", wall_s)
            study.tell(trial, final_cost)
            _write_phase1_summary(study, out_dir, args.trials)

        print(
            f"[P1 W{args.worker_id} T#{trial_num:02d}] cost={final_cost:.2f} | "
            f"dyn_lock={merged_met['dyn_lock_pct']:.1f}% | c_over={merged_met['corner_over_deg']:.2f}d | "
            f"p0_rms={merged_met['p0_settle_rms_deg']:.2f}d | p0_flip={merged_met['p0_settle_flip_pct']:.2f}% "
            f"({wall_s:.1f}s)",
            flush=True,
        )


def _norm_param_vec(params: dict[str, float]) -> np.ndarray:
    vals = []
    for k, (lo, hi, is_log) in SEARCH_SPACE.items():
        v = float(params[k])
        if is_log:
            u = (math.log(max(lo, v)) - math.log(lo)) / max(1e-9, math.log(hi) - math.log(lo))
        else:
            u = (v - lo) / max(1e-9, hi - lo)
        vals.append(max(0.0, min(1.0, u)))
    return np.asarray(vals, dtype=np.float64)


def select_diverse_top_k(summary_path: Path, top_k: int) -> list[dict[str, Any]]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    complete = [t for t in data.get("trials", []) if t.get("state") == "COMPLETE" and t.get("cost") is not None]
    complete.sort(key=lambda t: float(t["cost"]))
    if not complete:
        raise RuntimeError(f"Phase 1 complete trial bulunamadi: {summary_path}")

    chosen: list[dict[str, Any]] = []
    for min_dist in (0.20, 0.10, 0.0):
        for cand in complete:
            if len(chosen) >= int(top_k):
                break
            if any(c["trial"] == cand["trial"] for c in chosen):
                continue
            v_cand = _norm_param_vec(cand["params"])
            if all(float(np.linalg.norm(v_cand - _norm_param_vec(c["params"]))) >= min_dist for c in chosen):
                chosen.append(cand)
        if len(chosen) >= int(top_k):
            break
    return chosen[: int(top_k)]


def _run_phase2_worker(args: argparse.Namespace) -> None:
    manifest_path = Path(args.out_dir) / "phase2_manifest.json"
    jobs = json.loads(manifest_path.read_text(encoding="utf-8"))["jobs"]
    my_jobs = [j for idx, j in enumerate(jobs) if (idx % int(args.workers)) == int(args.worker_id)]

    for job in my_jobs:
        zip_path = Path(job["zip_path"])
        npz_path = Path(job["npz_path"])
        if zip_path.exists() and npz_path.exists():
            print(f"[P2 W{args.worker_id}] Resume skip: {npz_path.name}", flush=True)
            continue

        t0 = time.perf_counter()
        print(
            f"[P2 W{args.worker_id}] Training {job['model_id']} "
            f"(steps={job['timesteps']:,}, seed={job['seed']})...",
            flush=True,
        )
        _, out_npz = _train_single_model(
            params=job["params"],
            timesteps=int(job["timesteps"]),
            seed=int(job["seed"]),
            n_envs=int(args.n_envs),
            threads=int(args.threads_per_worker),
            save_zip_path=zip_path,
            export_npz=True,
        )
        print(
            f"[P2 W{args.worker_id}] Done {job['model_id']} -> {Path(out_npz).name} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )


def _summarize_webots_run(model_id: str, scenario_costs: list[float], scenario_metrics: dict[str, dict]) -> dict[str, Any]:
    robust_cost_9 = float(np.mean(scenario_costs) + 0.30 * np.max(scenario_costs))
    p0_m = scenario_metrics["p0_200cm"]
    static_pen = float(compute_static_guard_penalty(p0_m))
    total_cost = float(robust_cost_9 + static_pen)

    keys_9 = [f"p{prof}_{int(dist_m * 100)}cm" for prof, dist_m, _, _ in TUNING_SCENARIOS]
    m9 = [scenario_metrics[k] for k in keys_9]
    p8_keys = [k for k in keys_9 if k.startswith("p8_")]
    p3_keys = [k for k in keys_9 if k.startswith("p3_")]

    return {
        "model_id": model_id,
        "total_cost": round(total_cost, 4),
        "robust_cost_9": round(robust_cost_9, 4),
        "static_pen": round(static_pen, 4),
        "mean_rms_9": round(float(np.mean([m["rms_deg"] for m in m9])), 4),
        "mean_lock_9": round(float(np.mean([m["lock_pct"] for m in m9])), 2),
        "mean_flip_9": round(float(np.mean([m["flip_pct"] for m in m9])), 2),
        "mean_jerk_9": round(float(np.mean([m["jerk_deg"] for m in m9])), 4),
        "p8_mean_overshoot_deg": round(
            float(np.mean([scenario_metrics[k]["overshoot_deg"] for k in p8_keys])), 3
        ),
        "p3_mean_lock_pct": round(
            float(np.mean([scenario_metrics[k]["lock_pct"] for k in p3_keys])), 2
        ),
        "p0_settle_rms_deg": float(p0_m.get("settle_rms_deg", p0_m["rms_deg"])),
        "p0_settle_lock_pct": float(p0_m.get("settle_lock_pct", p0_m["lock_pct"])),
        "p0_settle_flip_pct": float(p0_m.get("settle_flip_pct", p0_m["flip_pct"])),
        "p0_full_flip_pct": float(p0_m["flip_pct"]),
        "scenarios": scenario_metrics,
    }


def run_webots_elimination(out_dir: Path, port: int) -> Path:
    manifest = json.loads((out_dir / "phase2_manifest.json").read_text(encoding="utf-8"))
    jobs = manifest["jobs"]
    results_path = out_dir / "phase2_webots_results.json"

    existing: dict[str, Any] = {}
    if results_path.exists():
        try:
            existing = json.loads(results_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    models_out: dict[str, Any] = dict(existing.get("models", {}))

    pending_jobs = [j for j in jobs if j["model_id"] not in models_out]
    if pending_jobs:
        setup_webots_python_env(ROOT)
        from ultralytics import YOLO  # noqa: E402
        from turret_fcs.fcs_manager import FCSManager  # noqa: E402
        from turret_fcs.rl_controller import RLController  # noqa: E402
        from turret_fcs.target_selector import resolve_target_classes  # noqa: E402
        from webots_hardware_interface import WebotsHardwareInterface  # noqa: E402

        tmp_world_dir = Path(tempfile.gettempdir()) / "turret_webots_extern_worlds"
        world_copy = create_extern_world(
            orig_world=WORLD,
            worlds_dir=ROOT / "webots" / "worlds",
            out_path=tmp_world_dir / f"turret_fcs_zw_elim_{port}.wbt",
            asset_folders=("turret_cad_v10", "tf_luna", "logitech_c270", "red_ballonn"),
            extern_controller="webots_turret_fcs",
            none_controllers=("balloon_mover",),
        )

        proc = None
        hw = None
        try:
            proc, extern_url = launch_webots_extern(world_copy, port=int(port), robot_name="turret_fcs")
            os.environ["WEBOTS_CONTROLLER_URL"] = extern_url
            hw = WebotsHardwareInterface()
            balloon_node = hw.robot.getFromDef("BALLOON")
            if balloon_node is None:
                raise RuntimeError("BALLOON DEF node not found in Webots world")
            trans_field = balloon_node.getField("translation")

            model_path = ROOT / CONFIG.paths.yolo_model
            engine_path = model_path.with_suffix(".engine")
            if engine_path.exists() and engine_path.stat().st_size > 1000:
                model_path = engine_path
            yolo = YOLO(str(model_path), task="detect")
            allowed_class_ids = resolve_target_classes(yolo.names) if getattr(yolo, "names", None) else None

            fx = CONFIG.optics.compute_fx(hw.w_cam)
            fy = CONFIG.optics.compute_fy(hw.h_cam)
            center_x, center_y = hw.w_cam // 2, hw.h_cam // 2
            jitter_px = float(os.environ.get("WEBOTS_BBOX_JITTER", "3.0"))

            def _eval_one_scenario(npz_path: Path, prof: int, dist_m: float, sim_t: float) -> tuple[float, dict]:
                snap_motors_to_zero(
                    robot=hw.robot,
                    step_fn=hw.step,
                    pan_motor=hw.pan_motor,
                    tilt_motor=hw.tilt_motor,
                    get_pos_deg_fn=hw.get_motor_positions_deg,
                    restore_pan_vel=hw.max_pan_velocity,
                    restore_tilt_vel=hw.max_tilt_velocity,
                    before_reset_cb=lambda: _set_balloon_pose(trans_field, prof, dist_m, 0.0),
                )
                hw.set_neutral()
                hw.observation_queue.clear()
                hw.has_obs = False
                hw.last_obs_sim_t = 0.0
                hw.last_obs_pan_deg = 0.0
                hw.last_obs_tilt_deg = 0.0
                hw.last_obs_dist_cm = 0
                hw.last_obs_strength = 0

                fcs = FCSManager(control_mode="RL", patrol_enabled=False)
                # GERCEK 0-WRAPPER: tum cikis sarmalayicilari kapali, 21-D tek ileri gecis
                fcs.rl_controller = RLController(
                    model_path=npz_path,
                    soft_deadband_enabled=False,
                    cmd_accel_pan_deg_s2=0.0,
                    cmd_accel_tilt_deg_s2=0.0,
                    asymmetric_braking=False,
                    in_flight_damping=0.0,
                    reversal_damping=1.0,
                )
                assert fcs.rl_controller.is_loaded, fcs.rl_controller.load_error
                _reset_bytetrack(yolo)

                det_t, det_ep, det_et, det_cp, det_ct, det_lk = [], [], [], [], [], []
                t0 = hw.get_time()
                while True:
                    cur_ep_t = hw.get_time() - t0
                    if cur_ep_t >= sim_t:
                        break
                    _set_balloon_pose(trans_field, prof, dist_m, cur_ep_t + hw.dt)
                    if hw.step() == -1:
                        raise RuntimeError("Webots stopped unexpectedly")

                    ep_t = hw.get_time() - t0
                    frame, curr_pan_deg, curr_tilt_deg, dist_cm, _ = hw.get_observation()
                    if frame is None:
                        continue

                    fcs.sync_turret_pose(curr_pan_deg, curr_tilt_deg)
                    results = yolo.track(
                        frame,
                        imgsz=CONFIG.selector.yolo_imgsz,
                        conf=fcs.selector.min_conf,
                        persist=True,
                        tracker=CONFIG.selector.tracker_config,
                        verbose=False,
                    )
                    boxes = results[0].boxes if len(results) > 0 else []
                    best_box = fcs.select_best_target(
                        boxes, center_x, center_y, dt=hw.dt, allowed_class_ids=allowed_class_ids
                    )
                    if best_box is not None and jitter_px > 0.0:
                        jx = jitter_px * (0.65 * math.sin(7.3 * ep_t) + 0.35 * math.sin(17.1 * ep_t))
                        jy = jitter_px * (0.60 * math.sin(9.7 * ep_t + 0.7) + 0.40 * math.sin(21.3 * ep_t))
                        b = list(best_box)
                        b[0] = min(max(0.0, float(hw.w_cam - 2)), max(0.0, b[0] + jx))
                        b[1] = min(max(0.0, float(hw.h_cam - 2)), max(0.0, b[1] + jy))
                        b[2] = min(float(hw.w_cam), max(b[0] + 2.0, b[2] + jx))
                        b[3] = min(float(hw.h_cam), max(b[1] + 2.0, b[3] + jy))
                        best_box = b

                    pan_cmd, tilt_cmd = fcs.update(
                        best_box,
                        center_x,
                        center_y,
                        fx,
                        fy,
                        hw.dt,
                        is_firing=False,
                        dist_cm=dist_cm,
                        slew_factor=0.0,
                        fire_phase=None,
                    )
                    hw.apply_delta_commands(pan_cmd, tilt_cmd, is_firing=False)

                    if best_box is not None:
                        det_t.append(ep_t)
                        det_ep.append(float(getattr(fcs, "last_pan_err_deg", 0.0)))
                        det_et.append(float(getattr(fcs, "last_tilt_err_deg", 0.0)))
                        det_cp.append(float(hw.cmd_pan_deg))
                        det_ct.append(float(hw.cmd_tilt_deg))
                        det_lk.append(1 if fcs.is_locked else 0)

                return _score_det_arrays(
                    sim_t=np.array(det_t, dtype=float),
                    err_p=np.array(det_ep, dtype=float),
                    err_t=np.array(det_et, dtype=float),
                    cmd_p=np.array(det_cp, dtype=float),
                    cmd_t=np.array(det_ct, dtype=float),
                    locked=np.array(det_lk, dtype=int),
                    profile=prof,
                    distance_m=dist_m,
                    sim_time_sec=sim_t,
                )

            for job in pending_jobs:
                mid = job["model_id"]
                npz_p = Path(job["npz_path"])
                t_m = time.perf_counter()
                costs, mets = [], {}
                for prof, dist_m, sim_t, weight in TUNING_SCENARIOS:
                    c, m = _eval_one_scenario(npz_p, prof=prof, dist_m=dist_m, sim_t=sim_t)
                    costs.append(c * weight)
                    mets[f"p{prof}_{int(dist_m * 100)}cm"] = m
                p0_prof, p0_dist, p0_t = STATIC_GUARD_SCENARIO
                _, p0_m = _eval_one_scenario(npz_p, prof=p0_prof, dist_m=p0_dist, sim_t=p0_t)
                mets["p0_200cm"] = p0_m

                summary = _summarize_webots_run(mid, costs, mets)
                summary["trial"] = job["trial"]
                summary["rank"] = job["rank"]
                summary["seed"] = job["seed"]
                summary["npz_path"] = str(npz_p)
                summary["params"] = job["params"]
                summary["wall_s"] = round(time.perf_counter() - t_m, 2)
                models_out[mid] = summary
                atomic_write_json(results_path, {"models": models_out})
                print(
                    f"[Webots 0-Wrap] {mid}: total={summary['total_cost']:.3f}, "
                    f"rob9={summary['robust_cost_9']:.3f}, stat_pen={summary['static_pen']:.3f}, "
                    f"lock9={summary['mean_lock_9']:.2f}%, p0_flip={summary['p0_settle_flip_pct']:.2f}%",
                    flush=True,
                )
        finally:
            cleanup_webots(hw.robot if hw is not None else None, proc)

    # Rapor ve sampiyon secimi
    rows = sorted(models_out.values(), key=lambda r: float(r["total_cost"]))
    by_trial: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_trial.setdefault(int(r["trial"]), []).append(r)

    config_stats = []
    for trial_id, group in by_trial.items():
        totals = [float(g["total_cost"]) for g in group]
        robs = [float(g["robust_cost_9"]) for g in group]
        best_seed_row = min(group, key=lambda g: float(g["total_cost"]))
        config_stats.append(
            {
                "trial": trial_id,
                "n_seeds": len(group),
                "mean_total_cost": round(float(np.mean(totals)), 3),
                "worst_total_cost": round(float(np.max(totals)), 3),
                "mean_rob9": round(float(np.mean(robs)), 3),
                "mean_lock9": round(float(np.mean([g["mean_lock_9"] for g in group])), 2),
                "mean_p0_flip": round(float(np.mean([g["p0_settle_flip_pct"] for g in group])), 2),
                "best_model_id": best_seed_row["model_id"],
                "best_model_cost": best_seed_row["total_cost"],
                "best_model_npz": best_seed_row["npz_path"],
            }
        )
    config_stats.sort(key=lambda x: (x["mean_total_cost"], x["worst_total_cost"]))
    champion = rows[0] if rows else None

    final_payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "champion": champion,
        "config_stats": config_stats,
        "models": models_out,
    }
    atomic_write_json(results_path, final_payload)

    report_lines = [
        "# 21-D Privileged CAPSPPO Gercek 0-Wrapper Gece Raporu",
        "",
        f"- Olusturulma: `{final_payload['generated_utc']}`",
        f"- Toplam Degerlendirilen Model: `{len(rows)}`",
        "",
        "## Konfigurasyon Bazli Coklu-Seed Ozeti",
        "",
        "| Trial | Seeds | Mean Total | Worst Total | Mean Rob9 | Mean Lock9 | Mean P0 Flip | En Iyi Model | En Iyi Cost |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for cs in config_stats:
        report_lines.append(
            f"| #{cs['trial']} | {cs['n_seeds']} | {cs['mean_total_cost']:.3f} | "
            f"{cs['worst_total_cost']:.3f} | {cs['mean_rob9']:.3f} | %{cs['mean_lock9']:.2f} | "
            f"%{cs['mean_p0_flip']:.2f} | `{cs['best_model_id']}` | {cs['best_model_cost']:.3f} |"
        )
    report_lines.extend(
        [
            "",
            "## Tum Modeller (Webots Gercek 0-Wrapper)",
            "",
            "| Sira | Model | Total Cost | Rob9 | Stat Pen | RMS9 (deg) | Lock9 | Flip9 | P8 Over | P3 Lock | P0 Settle RMS | P0 Settle Flip |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, r in enumerate(rows, start=1):
        report_lines.append(
            f"| {idx} | `{r['model_id']}` | {r['total_cost']:.3f} | {r['robust_cost_9']:.3f} | "
            f"{r['static_pen']:.3f} | {r['mean_rms_9']:.3f} | %{r['mean_lock_9']:.2f} | "
            f"%{r['mean_flip_9']:.2f} | {r['p8_mean_overshoot_deg']:.3f} | %{r['p3_mean_lock_pct']:.2f} | "
            f"{r['p0_settle_rms_deg']:.3f} | %{r['p0_settle_flip_pct']:.2f} |"
        )
    if champion is not None:
        report_lines.extend(
            [
                "",
                "## Sampiyon Model",
                f"- Model ID: `{champion['model_id']}`",
                f"- Total Cost: `{champion['total_cost']:.3f}` (Rob9: `{champion['robust_cost_9']:.3f}`, StatPen: `{champion['static_pen']:.3f}`)",
                f"- Artifact: `{champion['npz_path']}`",
                "- Not: Uretim `turret_fcs/rl/models/rl_v2-1_policy.npz` dosyasi otomatik ezilmedi.",
            ]
        )
    report_path = out_dir / "OVERNIGHT_REPORT.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\n[RAPOR HAZIR] {report_path}", flush=True)
    return report_path


def _launch_parallel_workers(worker_role: str, worker_args_list: list[list[str]]) -> None:
    procs: list[tuple[int, subprocess.Popen]] = []
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        for wid, extra_args in enumerate(worker_args_list):
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-role", worker_role, "--worker-id", str(wid), *extra_args]
            p = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
            procs.append((wid, p))
        failed = []
        for wid, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append(f"{worker_role} worker {wid} failed with rc={rc}")
        if failed:
            raise RuntimeError("; ".join(failed))
    finally:
        for _, p in procs:
            if p.poll() is None:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)


def run_coordinator(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "phase1_optuna.db"
    study_name = "zero_wrapper_21d_capsppo"

    if args.phase in ("all", "phase1"):
        study, _ = init_wal_study(
            db_path=db_path,
            study_name=study_name,
            enqueued_trials=WARM_START_TRIALS,
            fresh=bool(args.fresh),
            ckpt_path=out_dir / "phase1_summary.json",
        )
        finished = sum(
            1
            for t in study.trials
            if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
        )
        remaining = max(0, int(args.trials) - finished)
        print(
            f"[Phase 1] Target={args.trials}, Finished={finished}, Remaining={remaining}, "
            f"Workers={args.workers}, Steps={args.screen_steps:,} x {args.screen_seeds} seeds",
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
                    "--trials",
                    str(args.trials),
                    "--screen-seeds",
                    str(args.screen_seeds),
                    "--screen-steps",
                    str(args.screen_steps),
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
            _launch_parallel_workers("phase1", worker_args)
        _write_phase1_summary(
            optuna.load_study(study_name=study_name, storage=make_rdb_storage(db_path)),
            out_dir,
            args.trials,
        )

    if args.phase in ("all", "phase2"):
        top_cands = select_diverse_top_k(out_dir / "phase1_summary.json", int(args.top_k))
        jobs = []
        final_dir = out_dir / "final_models"
        final_dir.mkdir(parents=True, exist_ok=True)
        for rank, cand in enumerate(top_cands, start=1):
            t_num = int(cand["trial"])
            for s_idx in range(int(args.final_seeds)):
                seed = 500 + 10 * rank + s_idx
                model_id = f"r{rank}_t{t_num:03d}_s{seed}"
                zip_path = final_dir / f"{model_id}.zip"
                npz_path = final_dir / f"{model_id}_policy.npz"
                jobs.append(
                    {
                        "model_id": model_id,
                        "rank": rank,
                        "trial": t_num,
                        "seed": seed,
                        "timesteps": int(args.final_steps),
                        "params": cand["params"],
                        "zip_path": str(zip_path),
                        "npz_path": str(npz_path),
                    }
                )
        manifest = {
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "top_k": len(top_cands),
            "final_seeds": int(args.final_seeds),
            "final_steps": int(args.final_steps),
            "jobs": jobs,
        }
        atomic_write_json(out_dir / "phase2_manifest.json", manifest)
        print(
            f"[Phase 2] Training {len(jobs)} final models ({len(top_cands)} configs x {args.final_seeds} seeds x {args.final_steps:,} steps)...",
            flush=True,
        )
        n_w = min(int(args.workers), max(1, len(jobs)))
        worker_args = [
            [
                "--out-dir",
                str(out_dir),
                "--workers",
                str(n_w),
                "--n-envs",
                str(args.n_envs),
                "--threads-per-worker",
                str(args.threads_per_worker),
            ]
            for _ in range(n_w)
        ]
        _launch_parallel_workers("phase2", worker_args)

    if args.phase in ("all", "phase2", "webots"):
        run_webots_elimination(out_dir, port=int(args.webots_port))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="21-D Privileged CAPSPPO gece egitim ve Webots 0-wrapper eleme hatti.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--phase", choices=("all", "phase1", "phase2", "webots"), default="all")
    p.add_argument("--trials", type=int, default=80)
    p.add_argument("--screen-seeds", type=int, default=2)
    p.add_argument("--screen-steps", type=int, default=400_000)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--final-seeds", type=int, default=5)
    p.add_argument("--final-steps", type=int, default=1_200_000)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--threads-per-worker", type=int, default=2)
    p.add_argument("--webots-port", type=int, default=1397)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Hizli uctan uca duman testi.")
    p.add_argument("--worker-role", choices=("phase1", "phase2"), default=None)
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--worker-trials", type=int, default=0)
    args = p.parse_args()
    if args.smoke and args.worker_role is None:
        args.trials = 2
        args.screen_seeds = 1
        args.screen_steps = 4096
        args.top_k = 1
        args.final_seeds = 1
        args.final_steps = 4096
        args.workers = 1
        args.n_envs = 4
    return args


def main() -> None:
    args = parse_args()
    if args.worker_role == "phase1":
        _run_phase1_worker(args)
    elif args.worker_role == "phase2":
        _run_phase2_worker(args)
    else:
        run_coordinator(args)


if __name__ == "__main__":
    main()
