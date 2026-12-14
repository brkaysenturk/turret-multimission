#!/usr/bin/env python3
"""
================================================================================
DART CHALLENGE: PARALEL OPTUNA + COK-SEED SAF 21-D 0-WRAPPER & WEBOTS ELEME
================================================================================
`turret_fcs` katmanina hic dokunmadan `DartTrackerPanTiltEnv` (2-B soguk baslangic
CAPSPPO, tek olcekli ucus-sonrasi odul) ve `SymmetricTurretFirePolicy` (donmus
Pan/Tilt uzerine Klein-4 simetrili `FIRE = 1` zamanlayici basligi) ile:
  - Faz 1: 10-D arama uzayinda paralel Optuna TPE iscileri (SQLite WAL),
  - Faz 2: En iyi cesitli Top-K konfigurasyon x N seed (1M adim) + Fire Head
           kalibrasyonu + SB3 <-> NumPy / simetri dogrulamasi,
  - Faz 3: Gercek Webots R2025a kapali cevrim elemesi (statik BULL + sifir-oracle
           donen T20/D20 atislari + Webots 6-mesafe statik takip olcumu)
gerceklestirir ve tam karsilastirma raporu uretir.
================================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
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
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.eval_webots_closed_loop import (  # noqa: E402
    DART_CTRL,
    DART_WORLD,
    _build_controller_env,
    _load_runtime,
)
from analysis.turret_fcs.webots_optuna_runtime import (  # noqa: E402
    CrossProcessFileLock,
    atomic_write_json,
    init_wal_study,
    kill_process_tree,
    make_rdb_storage,
)
from turret_core.rl_tracker import StaticRLTrackerBase  # noqa: E402
from turret_dart.config import CONFIG as DART_CONFIG  # noqa: E402
from turret_dart.rl.dart_tracker_env import DartTrackerEnv, DartTrackerPanTiltEnv  # noqa: E402
from turret_dart.rl.eval_tracker_webots import evaluate_dart_trackers_in_webots  # noqa: E402
from turret_dart.rl_tracker import RLTracker as DartTracker  # noqa: E402
from turret_dart.rl.train_tracker import (  # noqa: E402
    SymmetricTurretFirePolicy,
    _refresh_fire_head_and_critic_bc,
    _run_offline_static_6dist,
    extract_dart_tracker_weights,
    make_cosine_lr,
    verify_exported_dart_policy,
)
from turret_fcs.rl.symmetric_policy import (  # noqa: E402
    CAPSPPO,
    SymmetricTurretPolicy,
    extract_equivariant_weights,
)

DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "turret_dart_zero_wrapper"

SEARCH_SPACE: dict[str, tuple[float, float, bool]] = {
    "caps_s": (0.015, 0.250, True),
    "caps_t": (0.005, 0.180, True),
    "l1_u": (0.001, 0.010, True),
    "l1_du": (0.003, 0.020, True),
    "hinge_tol_deg": (0.04, 0.14, False),
    "mu_du": (0.12, 0.65, True),
    "lambda_u": (0.003, 0.025, True),
    "progress_gain": (1.50, 3.00, False),
    "learning_rate": (2.5e-4, 6.5e-4, True),
    "spin_prob": (0.35, 0.62, False),
}

WARM_START_TRIALS: list[dict[str, float]] = [
    {
        "caps_s": 0.08,
        "caps_t": 0.04,
        "l1_u": 0.003,
        "l1_du": 0.008,
        "hinge_tol_deg": 0.07,
        "mu_du": 0.30,
        "lambda_u": 0.008,
        "progress_gain": 2.20,
        "learning_rate": 4.2e-4,
        "spin_prob": 0.48,
    },
    {
        "caps_s": 0.04,
        "caps_t": 0.02,
        "l1_u": 0.002,
        "l1_du": 0.006,
        "hinge_tol_deg": 0.05,
        "mu_du": 0.22,
        "lambda_u": 0.006,
        "progress_gain": 2.50,
        "learning_rate": 5.0e-4,
        "spin_prob": 0.55,
    },
    {
        "caps_s": 0.14,
        "caps_t": 0.07,
        "l1_u": 0.005,
        "l1_du": 0.012,
        "hinge_tol_deg": 0.09,
        "mu_du": 0.42,
        "lambda_u": 0.012,
        "progress_gain": 1.95,
        "learning_rate": 3.5e-4,
        "spin_prob": 0.42,
    },
    {
        "caps_s": 0.06,
        "caps_t": 0.03,
        "l1_u": 0.0025,
        "l1_du": 0.007,
        "hinge_tol_deg": 0.06,
        "mu_du": 0.26,
        "lambda_u": 0.007,
        "progress_gain": 2.35,
        "learning_rate": 4.6e-4,
        "spin_prob": 0.50,
    },
]


def _make_2d_train_env(params: dict[str, float], pure_spin: bool = False) -> Monitor:
    return Monitor(
        DartTrackerPanTiltEnv(
            hinge_tol_deg=float(params["hinge_tol_deg"]),
            lambda_u=float(params["lambda_u"]),
            mu_du=float(params["mu_du"]),
            l1_u=float(params["l1_u"]),
            l1_du=float(params["l1_du"]),
            progress_gain=float(params["progress_gain"]),
            error_gain=0.025,
            precision_gain=0.22,
            spin_prob=1.0 if pure_spin else float(params["spin_prob"]),
            pixel_quant=True,
            delay_range_s=(0.094, 0.130),
            ema_range=(0.74, 0.92),
            ode_tau_range_s=(0.003, 0.012),
            omega_range=(0.25, 1.20) if pure_spin else (0.35, 1.15),
            lead_aware=True,
            static_overshoot_tol_deg=0.03,
            static_overshoot_weight=0.0 if pure_spin else 0.80,
        )
    )


def _make_tracker_from_npz(npz_path: Path) -> StaticRLTrackerBase:
    return StaticRLTrackerBase(
        model_path=str(npz_path),
        zero_wrapper=True,
        compute_fx=DART_CONFIG.camera.compute_fx,
        compute_fy=DART_CONFIG.camera.compute_fy,
    )


def evaluate_dart_21d_candidate(
    policy: SymmetricTurretPolicy,
    fast_smoke: bool = False,
    pure_spin: bool = False,
) -> tuple[float, dict[str, float]]:
    """Statik 6-mesafe + sifir-oracle donen dilim kesme vekiliyle 2-B aday puanlar."""
    weights = extract_equivariant_weights(policy)
    with tempfile.TemporaryDirectory() as td:
        cand_npz = Path(td) / "cand_2d.npz"
        np.savez_compressed(cand_npz, **weights)
        tracker = _make_tracker_from_npz(cand_npz)
        if pure_spin:
            st_cost = 0.0
            st_rms = 0.0
            st_over = 0.0
            st_flip = 0.0
            st_lock = 100.0
        else:
            rob_ema3, m_ema3 = _run_offline_static_6dist(tracker, alpha_det=0.80, quant_px=True, delay_frames=3)
            rob_ema4, m_ema4 = _run_offline_static_6dist(tracker, alpha_det=0.78, quant_px=True, delay_frames=4)
            all_st = m_ema3 + m_ema4
            st_cost = float(0.50 * rob_ema3 + 0.50 * rob_ema4)
            st_rms = float(np.mean([m["tail_rms"] for m in all_st]))
            st_over = float(np.mean([m["overshoot_deg"] for m in all_st]))
            st_flip = float(np.mean([m["flip_rate"] for m in all_st]))
            st_lock = float(np.mean([m["tail_lock_pct"] for m in all_st]))

        spin_env = DartTrackerEnv(
            enable_randomization=False,
            max_steps=135,
            lock_tol_deg=0.80,
            stable_vel_dps=4.5,
            pixel_quant=True,
            omega_range=(0.25, 1.20) if pure_spin else (0.35, 1.15),
            lead_aware=True,
        )
        n_eps = 4 if fast_smoke else (24 if pure_spin else 16)
        lead_errs_all: list[float] = []
        spin_lock_hits = 0
        spin_lock_055_hits = 0
        spin_total = 0
        spin_flips: list[float] = []

        for ep in range(n_eps):
            obs, _ = spin_env.reset(seed=950 + ep, options={"trajectory_type": "circular_spin"})
            tracker.reset()
            max_p = float(spin_env.max_step_pan_deg)
            max_t = float(spin_env.max_step_tilt_deg)
            sp_list, st_list = [], []
            for step_idx in range(spin_env.max_steps):
                err_x, err_y = float(obs[0]), float(obs[1])
                dist_norm = float(obs[12])
                dist_m = spin_env.dist_min_m + 0.5 * (dist_norm + 1.0) * (spin_env.dist_max_m - spin_env.dist_min_m)
                cx = spin_env.center_x + err_x * (spin_env.screen_w / 2.0)
                cy = spin_env.center_y + err_y * (spin_env.screen_h / 2.0)
                dp, dt_s, _ = tracker.compute(
                    cx=cx,
                    cy=cy,
                    center_x=spin_env.center_x,
                    center_y=spin_env.center_y,
                    screen_w=spin_env.screen_w,
                    screen_h=spin_env.screen_h,
                    distance_m=dist_m,
                    dt=spin_env.dt,
                )
                act3 = np.array(
                    [
                        np.clip(dp / max(1e-6, max_p), -1.0, 1.0),
                        np.clip(dt_s / max(1e-6, max_t), -1.0, 1.0),
                        -1.0,
                    ],
                    dtype=np.float32,
                )
                obs, _, term, trunc, info = spin_env.step(act3)
                if step_idx >= 25:
                    le = float(info["lead_err_tot_deg"])
                    lead_errs_all.append(le)
                    spin_total += 1
                    if le <= 0.80:
                        spin_lock_hits += 1
                    if le <= 0.55:
                        spin_lock_055_hits += 1
                    sp_list.append(float(dp))
                    st_list.append(float(dt_s))
                if term or trunc:
                    break
            for arr_l in (sp_list, st_list):
                arr = np.asarray(arr_l, dtype=np.float64)
                moves = arr[np.abs(arr) >= 0.05]
                if moves.size >= 3:
                    spin_flips.append(float(np.mean(np.sign(moves[1:]) != np.sign(moves[:-1])) * 100.0))
        spin_env.close()

    spin_lead_rms = float(np.sqrt(np.mean(np.square(lead_errs_all)))) if lead_errs_all else 99.0
    spin_lock_080 = 100.0 * spin_lock_hits / max(1, spin_total)
    spin_lock_055 = 100.0 * spin_lock_055_hits / max(1, spin_total)
    spin_flip = float(np.mean(spin_flips)) if spin_flips else 0.0

    if pure_spin:
        cost = (
            24.0 * spin_lead_rms
            + 0.20 * (100.0 - spin_lock_080)
            + 1.5 * spin_flip
        )
    else:
        cost = (
            18.0 * spin_lead_rms
            + 0.12 * (100.0 - spin_lock_080)
            + 12.0 * st_rms
            + 25.0 * max(0.0, st_over - 0.08)
            + 8.0 * max(0.0, st_flip - 0.20)
            + 2.0 * max(0.0, 99.0 - st_lock)
            + 1.2 * spin_flip
        )
    metrics = {
        "cost": round(float(cost), 4),
        "spin_lead_rms": round(spin_lead_rms, 4),
        "spin_lock_055": round(spin_lock_055, 2),
        "spin_lock_080": round(spin_lock_080, 2),
        "spin_flip": round(spin_flip, 2),
        "st_cost": round(st_cost, 3),
        "st_rms": round(st_rms, 4),
        "st_over": round(st_over, 4),
        "st_flip": round(st_flip, 2),
        "st_lock": round(st_lock, 2),
    }
    return float(cost), metrics


def _train_2d_cold_start(
    params: dict[str, float],
    timesteps: int,
    seed: int,
    n_envs: int,
    threads: int,
    pure_spin: bool = False,
) -> CAPSPPO:
    torch.set_num_threads(max(1, int(threads)))
    torch.manual_seed(int(seed))
    n_envs_i = max(1, int(n_envs))
    vec_env = DummyVecEnv([lambda: _make_2d_train_env(params, pure_spin=pure_spin) for _ in range(n_envs_i)])
    model = CAPSPPO(
        policy=SymmetricTurretPolicy,
        env=vec_env,
        learning_rate=make_cosine_lr(float(params["learning_rate"]), floor_lr=3e-5),
        n_steps=max(256, 2048 // n_envs_i),
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.20,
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
    return model


def _attach_and_train_fire_head(
    model_2d: CAPSPPO,
    params: dict[str, float],
    fire_steps: int,
    seed: int,
    n_envs: int,
    threads: int,
    zip_path: Path,
    npz_path: Path,
    fast_smoke: bool = False,
    pure_spin: bool = False,
    lock_tol_deg: float = 0.55,
    stable_vel_dps: float = 4.2,
) -> dict[str, Any]:
    """2-B soguk baslangic Pan/Tilt agirliklarini koruyarak Klein-4 Fire basligini egitir ve aktarir."""
    torch.set_num_threads(max(1, int(threads)))
    n_envs_i = max(1, int(n_envs))

    def _make_fire_env():
        return Monitor(
            DartTrackerEnv(
                hinge_tol_deg=float(params["hinge_tol_deg"]),
                lambda_u=float(params["lambda_u"]),
                mu_du=float(params["mu_du"]),
                l1_u=float(params["l1_u"]),
                l1_du=float(params["l1_du"]),
                progress_gain=float(params["progress_gain"]),
                error_gain=0.025,
                precision_gain=0.22,
                lock_tol_deg=float(lock_tol_deg),
                stable_vel_dps=float(stable_vel_dps),
                spin_prob=1.0 if pure_spin else 0.75,
                fire_reward_weight=1.0,
                pixel_quant=True,
                delay_range_s=(0.094, 0.130),
                ema_range=(0.74, 0.92),
                ode_tau_range_s=(0.003, 0.012),
                omega_range=(0.25, 1.20) if pure_spin else (0.35, 1.15),
                lead_aware=True,
            )
        )

    vec_env_f = DummyVecEnv([_make_fire_env for _ in range(n_envs_i)])
    model_3d = CAPSPPO(
        policy=SymmetricTurretFirePolicy,
        env=vec_env_f,
        learning_rate=make_cosine_lr(1.2e-4, floor_lr=1e-5),
        n_steps=max(256, 2048 // n_envs_i),
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.12,
        ent_coef=0.0001,
        seed=int(seed),
        verbose=0,
        device="cpu",
        caps_lambda_s=0.01,
        caps_lambda_t=0.02,
        policy_kwargs={
            "hidden_dim": 96,
            "vf_hidden_dim": 256,
            "actor_obs_dim": 21,
            "fire_hidden_dim": 64,
            "log_std_init": -2.9,
        },
    )

    p2 = model_2d.policy
    p3: SymmetricTurretFirePolicy = model_3d.policy
    p3.mlp_extractor.pan_branch.load_state_dict(p2.mlp_extractor.pan_branch.state_dict())
    p3.mlp_extractor.tilt_branch.load_state_dict(p2.mlp_extractor.tilt_branch.state_dict())
    p3.action_net.pan_head.load_state_dict(p2.action_net.pan_head.state_dict())
    p3.action_net.tilt_head.load_state_dict(p2.action_net.tilt_head.state_dict())

    for mod in (
        p3.mlp_extractor.pan_branch,
        p3.mlp_extractor.tilt_branch,
        p3.action_net.pan_head,
        p3.action_net.tilt_head,
    ):
        for param in mod.parameters():
            param.requires_grad_(False)
    for param in p3.action_net.fire_mlp.parameters():
        param.requires_grad_(True)

    f_bc_eps = 16 if fast_smoke else 360
    f_loss, v_loss = _refresh_fire_head_and_critic_bc(
        model_3d,
        n_episodes=f_bc_eps,
        seed=int(seed) + 500,
        lead_aware=True,
        lock_tol_deg=float(lock_tol_deg),
        stable_vel_dps=float(stable_vel_dps),
        pure_spin=bool(pure_spin),
    )

    hook_handle = None
    if hasattr(p3, "log_std") and p3.log_std.shape[0] >= 3:
        with torch.no_grad():
            p3.log_std.data[0] = -4.5
            p3.log_std.data[1] = -4.5
            p3.log_std.data[2] = -1.1
        hook_handle = p3.log_std.register_hook(
            lambda g: g * torch.tensor([0.0, 0.0, 1.0], dtype=g.dtype, device=g.device)
        )
    trainable = [param for param in p3.parameters() if param.requires_grad]
    p3.optimizer = p3.optimizer_class(trainable, lr=1.0e-4, **p3.optimizer_kwargs)

    model_3d.learn(total_timesteps=int(fire_steps), progress_bar=False)
    if hook_handle is not None:
        hook_handle.remove()
    vec_env_f.close()

    for param in p3.parameters():
        param.requires_grad_(True)
    p3.optimizer = p3.optimizer_class(
        list(p3.parameters()),
        lr=1.0e-4,
        **p3.optimizer_kwargs,
    )

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    model_3d.save(str(zip_path))
    weights = extract_dart_tracker_weights(p3)
    np.savez_compressed(npz_path, **weights)
    checks = verify_exported_dart_policy(model_3d, npz_path)
    return {
        "fire_bc_loss": round(float(f_loss), 5),
        "critic_bc_mse": round(float(v_loss), 3),
        "checks": checks,
    }


def _suggest_from_space(trial: optuna.Trial, pure_spin: bool = False) -> dict[str, float]:
    out = {}
    for name, (lo, hi, is_log) in SEARCH_SPACE.items():
        if pure_spin and name == "spin_prob":
            out[name] = 1.0
        else:
            out[name] = float(trial.suggest_float(name, lo, hi, log=is_log))
    return out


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


def _run_phase1_worker(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    db_path = out_dir / "phase1_optuna.db"
    lock_path = db_path.with_suffix(".lock")
    pure_spin = bool(args.pure_spin)
    study_name = "dart_pure_spin_21d" if pure_spin else "dart_zero_wrapper_21d"

    storage = make_rdb_storage(db_path)
    sampler = optuna.samplers.TPESampler(
        seed=2026 + 37 * int(args.worker_id),
        n_startup_trials=max(4, min(12, int(args.trials) // 2)),
        multivariate=True,
    )
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=max(3, min(8, int(args.trials) // 2)),
        n_warmup_steps=0,
    )
    study = optuna.load_study(study_name=study_name, storage=storage, sampler=sampler, pruner=pruner)

    for _ in range(int(args.worker_trials)):
        with CrossProcessFileLock(lock_path):
            trial = study.ask()
            params = _suggest_from_space(trial, pure_spin=pure_spin)
            trial_num = int(trial.number)

        t0 = time.perf_counter()
        seed1 = 100 + 2 * trial_num
        m1 = _train_2d_cold_start(
            params=params,
            timesteps=int(args.screen_steps),
            seed=seed1,
            n_envs=int(args.n_envs),
            threads=int(args.threads_per_worker),
            pure_spin=pure_spin,
        )
        c1, met1 = evaluate_dart_21d_candidate(m1.policy, fast_smoke=bool(args.smoke), pure_spin=pure_spin)

        pruned = False
        if int(args.screen_seeds) >= 2:
            with CrossProcessFileLock(lock_path):
                trial.report(c1, step=0)
                pruned = bool(trial.should_prune())
                if pruned:
                    trial.set_user_attr("metrics", met1)
                    trial.set_user_attr("wall_s", round(time.perf_counter() - t0, 2))
                    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                    _write_phase1_summary(study, out_dir, int(args.trials))

        if pruned:
            print(
                f"[P1 W{args.worker_id} T#{trial_num:02d}] PRUNED S1 cost={c1:.2f} "
                f"(lead_rms={met1['spin_lead_rms']:.3f}, st_rms={met1['st_rms']:.3f})",
                flush=True,
            )
            continue

        if int(args.screen_seeds) >= 2:
            m2 = _train_2d_cold_start(
                params=params,
                timesteps=int(args.screen_steps),
                seed=seed1 + 1,
                n_envs=int(args.n_envs),
                threads=int(args.threads_per_worker),
                pure_spin=pure_spin,
            )
            c2, met2 = evaluate_dart_21d_candidate(m2.policy, fast_smoke=bool(args.smoke), pure_spin=pure_spin)
            final_cost = float(0.5 * (c1 + c2) + 0.25 * max(c1, c2))
            merged = {k: round(0.5 * (float(met1[k]) + float(met2[k])), 4) for k in met1}
        else:
            final_cost = float(c1)
            merged = met1

        wall_s = round(time.perf_counter() - t0, 2)
        with CrossProcessFileLock(lock_path):
            trial.set_user_attr("metrics", merged)
            trial.set_user_attr("wall_s", wall_s)
            study.tell(trial, final_cost)
            _write_phase1_summary(study, out_dir, int(args.trials))

        print(
            f"[P1 W{args.worker_id} T#{trial_num:02d}] cost={final_cost:.2f} | "
            f"lead_rms={merged['spin_lead_rms']:.3f} lock080={merged['spin_lock_080']:.1f}% | "
            f"st_rms={merged['st_rms']:.3f} st_over={merged['st_over']:.3f} st_flip={merged['st_flip']:.2f}% ({wall_s:.1f}s)",
            flush=True,
        )


def _norm_param_vec(params: dict[str, float]) -> np.ndarray:
    vals = []
    for k, (lo, hi, is_log) in SEARCH_SPACE.items():
        v = float(params.get(k, 1.0 if k == "spin_prob" else lo))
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
        raise RuntimeError(f"Phase 1 tamamlanan trial bulunamadi: {summary_path}")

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
    pure_spin = bool(args.pure_spin)

    for job in my_jobs:
        zip_path = Path(job["zip_path"])
        npz_path = Path(job["npz_path"])
        meta_path = Path(job["meta_path"])
        if zip_path.exists() and npz_path.exists() and meta_path.exists():
            print(f"[P2 W{args.worker_id}] Resume skip: {npz_path.name}", flush=True)
            continue

        t0 = time.perf_counter()
        print(
            f"[P2 W{args.worker_id}] Training {job['model_id']} (steps={job['timesteps']:,}, fire={job['fire_steps']:,}, seed={job['seed']})...",
            flush=True,
        )
        m2d = _train_2d_cold_start(
            params=job["params"],
            timesteps=int(job["timesteps"]),
            seed=int(job["seed"]),
            n_envs=int(args.n_envs),
            threads=int(args.threads_per_worker),
            pure_spin=pure_spin,
        )
        proxy_cost, proxy_met = evaluate_dart_21d_candidate(
            m2d.policy, fast_smoke=bool(args.smoke), pure_spin=pure_spin
        )
        fire_info = _attach_and_train_fire_head(
            model_2d=m2d,
            params=job["params"],
            fire_steps=int(job["fire_steps"]),
            seed=int(job["seed"]),
            n_envs=int(args.n_envs),
            threads=int(args.threads_per_worker),
            zip_path=zip_path,
            npz_path=npz_path,
            fast_smoke=bool(args.smoke),
            pure_spin=pure_spin,
        )
        wall_s = round(time.perf_counter() - t0, 1)
        meta = {
            "model_id": job["model_id"],
            "trial": job["trial"],
            "seed": job["seed"],
            "params": job["params"],
            "proxy_cost": round(proxy_cost, 4),
            "proxy_metrics": proxy_met,
            "fire_info": fire_info,
            "wall_s": wall_s,
            "zip_path": str(zip_path),
            "npz_path": str(npz_path),
        }
        atomic_write_json(meta_path, meta)
        print(
            f"[P2 W{args.worker_id}] Done {job['model_id']} | lead_rms={proxy_met['spin_lead_rms']:.3f} "
            f"st_rms={proxy_met['st_rms']:.3f} st_flip={proxy_met['st_flip']:.2f}% ({wall_s:.1f}s)",
            flush=True,
        )


def _run_webots_closed_loop_scenario(
    rt,
    world_copy: Path,
    model_npz: Path | None,
    *,
    target_spec: str,
    rotating_dps: float,
    max_sim_time_s: float,
    port: int,
) -> dict[str, Any]:
    proc = None
    try:
        proc, extern_url = rt.launch_webots_extern(world_copy, port=port, robot_name="turret_fcs")
        extra_env = {
            "DART_HEADLESS": "1",
            "DART_AUTO_FIRE": "1",
            "DART_MAX_SIM_TIME": f"{max_sim_time_s:.2f}",
            "DART_TARGET": target_spec,
            "DART_ROTATING_SPEED_DPS": f"{rotating_dps:.2f}",
        }
        if model_npz is not None:
            extra_env["DART_TRACKER_MODEL"] = str(model_npz)
        env = _build_controller_env(rt, extern_url, extra_env)
        res = subprocess.run(
            [sys.executable, "-B", str(DART_CTRL)],
            cwd=str(DART_CTRL.parent),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    finally:
        rt.cleanup_webots(None, proc)

    stdout = res.stdout or ""
    fires = re.findall(r"\[FIRE\] Dart #(\d+) released!", stdout)
    misses = len(re.findall(r"\[MISS\] Dart missed dartboard\.", stdout))
    impacts = []
    for m in re.finditer(
        r"\[IMPACT\] (\w+) \(\+(\d+) pts\) \[(TARGET HIT|OFF-TARGET)\] \| Target: (\w+) \| "
        r"dX: ([+-]?[\d.]+) cm \| dZ: ([+-]?[\d.]+) cm",
        stdout,
    ):
        dx = float(m.group(5))
        dz = float(m.group(6))
        impacts.append(
            {
                "ring": m.group(1),
                "score": int(m.group(2)),
                "target_hit": m.group(3) == "TARGET HIT",
                "rad_cm": round(math.hypot(dx, dz), 2),
            }
        )
    mean_score = float(np.mean([imp["score"] for imp in impacts])) if impacts else 0.0
    mean_rad = float(np.mean([imp["rad_cm"] for imp in impacts])) if impacts else 99.0
    target_hits = sum(1 for imp in impacts if imp["target_hit"])
    return {
        "shots": len(fires),
        "impacts": len(impacts),
        "misses": misses,
        "target_hits": target_hits,
        "mean_score": round(mean_score, 2),
        "mean_rad_cm": round(mean_rad, 2),
        "rings": [imp["ring"] for imp in impacts],
        "rads": [imp["rad_cm"] for imp in impacts],
    }


def run_webots_elimination(
    out_dir: Path,
    port_base: int = 1385,
    fast_smoke: bool = False,
    pure_spin: bool = False,
) -> Path:
    manifest = json.loads((out_dir / "phase2_manifest.json").read_text(encoding="utf-8"))
    jobs = manifest["jobs"]
    baseline_npz = ROOT / "turret_dart" / "rl" / "models" / (
        "dart_rotating_tracker_policy.npz" if pure_spin else "dart_tracker_policy.npz"
    )

    candidates: list[tuple[str, Path]] = [("baseline_current", baseline_npz)]
    for job in jobs:
        candidates.append((job["model_id"], Path(job["npz_path"])))

    if pure_spin:
        scenarios = [
            ("rot_t20_30", "T20", 30.0, 10.0 if fast_smoke else 16.0),
            ("rot_t20_45", "T20", 45.0, 10.0 if fast_smoke else 16.0),
            ("rot_d20_30", "D20", 30.0, 10.0 if fast_smoke else 16.0),
            ("rot_t20_neg30", "T20", -30.0, 10.0 if fast_smoke else 16.0),
        ]
    else:
        scenarios = [
            ("static_bull", "BULL", 0.0, 10.0 if fast_smoke else 14.0),
            ("rot_t20_30", "T20", 30.0, 10.0 if fast_smoke else 14.0),
            ("rot_t20_45", "T20", 45.0, 10.0 if fast_smoke else 14.0),
            ("rot_d20_30", "D20", 30.0, 10.0 if fast_smoke else 14.0),
        ]

    rt = _load_runtime()
    tmp_world_dir = Path(tempfile.gettempdir()) / "turret_webots_dart_elim"
    world_copy = rt.create_extern_world(
        orig_world=DART_WORLD,
        worlds_dir=ROOT / "webots" / "worlds",
        out_path=tmp_world_dir / "dart_elim.wbt",
        asset_folders=("turret_cad_v10", "tf_luna", "logitech_c270", "textures"),
        extern_controller="webots_turret_dart",
    )

    results_list: list[dict[str, Any]] = []
    for c_idx, (cand_id, npz_path) in enumerate(candidates):
        sc_out: dict[str, Any] = {}
        for s_idx, (sname, tgt, dps, dur) in enumerate(scenarios):
            sc_res = _run_webots_closed_loop_scenario(
                rt,
                world_copy,
                npz_path,
                target_spec=tgt,
                rotating_dps=dps,
                max_sim_time_s=dur,
                port=port_base + (c_idx * 4 + s_idx) % 20,
            )
            sc_out[sname] = sc_res

        r30 = sc_out["rot_t20_30"]
        r45 = sc_out["rot_t20_45"]
        d30 = sc_out["rot_d20_30"]

        if pure_spin:
            rn30 = sc_out["rot_t20_neg30"]
            rot_scs = (r30, r45, d30, rn30)
            rot_mean_rad = float(np.mean([sc["mean_rad_cm"] for sc in rot_scs]))
            rot_mean_score = float(np.mean([sc["mean_score"] for sc in rot_scs]))
            rot_tot_shots = sum(sc["impacts"] for sc in rot_scs)
            rot_tot_hits = sum(sc["target_hits"] for sc in rot_scs)
            rot_hit_pct = 100.0 * rot_tot_hits / max(1, rot_tot_shots)
            total_misses = sum(sc["misses"] for sc in rot_scs)
            rank_score = (
                rot_mean_rad
                + 0.04 * (100.0 - rot_hit_pct)
                - 0.015 * rot_mean_score
                + 8.0 * total_misses
            )
            row = {
                "model_id": cand_id,
                "npz_path": str(npz_path),
                "rank_score": round(rank_score, 3),
                "rot_mean_rad_cm": round(rot_mean_rad, 2),
                "rot_mean_score": round(rot_mean_score, 2),
                "rot_hit_pct": round(rot_hit_pct, 1),
                "total_misses": total_misses,
                "scenarios": sc_out,
            }
            results_list.append(row)
            print(
                f"[SPIN ELIM] {cand_id:20s} | mean_rad={rot_mean_rad:4.2f}cm score={rot_mean_score:5.1f} | "
                f"T20@30={r30['mean_rad_cm']:4.2f}cm T20@45={r45['mean_rad_cm']:4.2f}cm "
                f"D20@30={d30['mean_rad_cm']:4.2f}cm T20@-30={rn30['mean_rad_cm']:4.2f}cm | "
                f"miss={total_misses} rank={rank_score:.3f}",
                flush=True,
            )
        else:
            st = sc_out["static_bull"]
            rot_mean_rad = float(np.mean([r30["mean_rad_cm"], r45["mean_rad_cm"], d30["mean_rad_cm"]]))
            rot_tot_shots = r30["impacts"] + r45["impacts"] + d30["impacts"]
            rot_tot_hits = r30["target_hits"] + r45["target_hits"] + d30["target_hits"]
            rot_hit_pct = 100.0 * rot_tot_hits / max(1, rot_tot_shots)
            total_misses = st["misses"] + r30["misses"] + r45["misses"] + d30["misses"]
            rank_score = (
                rot_mean_rad
                + 0.04 * (100.0 - rot_hit_pct)
                + 0.15 * max(0.0, 45.0 - st["mean_score"])
                + 8.0 * total_misses
            )
            row = {
                "model_id": cand_id,
                "npz_path": str(npz_path),
                "rank_score": round(rank_score, 3),
                "rot_mean_rad_cm": round(rot_mean_rad, 2),
                "rot_hit_pct": round(rot_hit_pct, 1),
                "static_score": st["mean_score"],
                "static_rad_cm": st["mean_rad_cm"],
                "total_misses": total_misses,
                "scenarios": sc_out,
            }
            results_list.append(row)
            print(
                f"[WEBOTS ELIM] {cand_id:20s} | st={st['mean_score']:4.1f}pts({st['mean_rad_cm']:4.2f}cm) | "
                f"T20@30={r30['mean_rad_cm']:4.2f}cm({r30['target_hits']}/{r30['impacts']}) | "
                f"T20@45={r45['mean_rad_cm']:4.2f}cm({r45['target_hits']}/{r45['impacts']}) | "
                f"D20@30={d30['mean_rad_cm']:4.2f}cm({d30['target_hits']}/{d30['impacts']}) | "
                f"rank={rank_score:.3f}",
                flush=True,
            )

    results_list.sort(key=lambda r: float(r["rank_score"]))
    best_cand = next((r for r in results_list if r["model_id"] != "baseline_current"), results_list[0])
    if (not fast_smoke) and (not pure_spin):
        try:
            cand_path = Path(best_cand["npz_path"])
            st6 = evaluate_dart_trackers_in_webots(
                configs=[
                    {
                        "name": "baseline_current",
                        "factory": lambda p=baseline_npz: DartTracker(model_path=str(p), zero_wrapper=True),
                    },
                    {
                        "name": best_cand["model_id"],
                        "factory": lambda p=cand_path: DartTracker(model_path=str(p), zero_wrapper=True),
                    },
                ],
                port=port_base + 25,
                eval_rotating=False,
            )
            best_cand["webots_6dist"] = st6.get("static", {})
        except Exception as exc:
            best_cand["webots_6dist_error"] = str(exc)

    report = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ranked": results_list,
        "best_candidate": best_cand,
    }
    report_json = out_dir / "REPORT.json"
    atomic_write_json(report_json, report)
    print(f"\n[WEBOTS RAPORU KAYDEDILDI] {report_json}", flush=True)
    return report_json


def _launch_parallel_workers(worker_role: str, worker_args_list: list[list[str]]) -> None:
    procs: list[tuple[int, subprocess.Popen]] = []
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        for wid, extra_args in enumerate(worker_args_list):
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--worker-role",
                worker_role,
                "--worker-id",
                str(wid),
                *extra_args,
            ]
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
                kill_process_tree(p)


def run_coordinator(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "phase1_optuna.db"
    pure_spin = bool(args.pure_spin)
    study_name = "dart_pure_spin_21d" if pure_spin else "dart_zero_wrapper_21d"
    enqueued = (
        [{k: v for k, v in t.items() if k != "spin_prob"} for t in WARM_START_TRIALS]
        if pure_spin
        else WARM_START_TRIALS
    )

    if args.phase in ("all", "phase1"):
        study, _ = init_wal_study(
            db_path=db_path,
            study_name=study_name,
            enqueued_trials=enqueued,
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
            f"Workers={args.workers}, Steps={args.screen_steps:,} x {args.screen_seeds} seeds (pure_spin={pure_spin})",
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
                if pure_spin:
                    wa.append("--pure-spin")
                worker_args.append(wa)
            _launch_parallel_workers("phase1", worker_args)
        _write_phase1_summary(
            optuna.load_study(study_name=study_name, storage=make_rdb_storage(db_path)),
            out_dir,
            int(args.trials),
        )

    if args.phase in ("all", "phase2"):
        top_cands = select_diverse_top_k(out_dir / "phase1_summary.json", int(args.top_k))
        jobs = []
        final_dir = out_dir / "final_models"
        final_dir.mkdir(parents=True, exist_ok=True)
        for rank, cand in enumerate(top_cands, start=1):
            t_num = int(cand["trial"])
            for s_idx in range(int(args.final_seeds)):
                seed = 600 + 10 * rank + s_idx
                model_id = f"r{rank}_t{t_num:03d}_s{seed}"
                jobs.append(
                    {
                        "model_id": model_id,
                        "rank": rank,
                        "trial": t_num,
                        "seed": seed,
                        "timesteps": int(args.final_steps),
                        "fire_steps": int(args.fire_steps),
                        "params": cand["params"],
                        "zip_path": str(final_dir / f"{model_id}.zip"),
                        "npz_path": str(final_dir / f"{model_id}_policy.npz"),
                        "meta_path": str(final_dir / f"{model_id}_meta.json"),
                    }
                )
        atomic_write_json(
            out_dir / "phase2_manifest.json",
            {
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "jobs": jobs,
            },
        )
        print(
            f"[Phase 2] Training {len(jobs)} final models ({len(top_cands)} configs x {args.final_seeds} seeds x {args.final_steps:,} steps)...",
            flush=True,
        )
        n_w = min(int(args.workers), max(1, len(jobs)))
        worker_args = []
        for _ in range(n_w):
            wa = [
                "--out-dir",
                str(out_dir),
                "--workers",
                str(n_w),
                "--n-envs",
                str(args.n_envs),
                "--threads-per-worker",
                str(args.threads_per_worker),
            ]
            if args.smoke:
                wa.append("--smoke")
            if pure_spin:
                wa.append("--pure-spin")
            worker_args.append(wa)
        _launch_parallel_workers("phase2", worker_args)

    if args.phase in ("all", "phase2", "webots"):
        run_webots_elimination(
            out_dir=out_dir,
            port_base=int(args.webots_port),
            fast_smoke=bool(args.smoke),
            pure_spin=pure_spin,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dart 21-D 0-wrapper paralel Optuna + Webots eleme hatti.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--phase", choices=("all", "phase1", "phase2", "webots"), default="all")
    p.add_argument("--trials", type=int, default=12)
    p.add_argument("--screen-seeds", type=int, default=1)
    p.add_argument("--screen-steps", type=int, default=450_000)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--final-seeds", type=int, default=2)
    p.add_argument("--final-steps", type=int, default=1_000_000)
    p.add_argument("--fire-steps", type=int, default=120_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--threads-per-worker", type=int, default=2)
    p.add_argument("--webots-port", type=int, default=1385)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pure-spin", action="store_true", help="Saf dairesel uzman (spin_prob=1.0, statik ceza yok)")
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
        args.fire_steps = 4096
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
