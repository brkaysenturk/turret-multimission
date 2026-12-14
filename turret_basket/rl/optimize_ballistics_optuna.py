r"""
================================================================================
BASKET CHALLENGE: 2. MODEL PARALEL OPTUNA + COKLU-SEED + WEBOTS ELEMESI
================================================================================
Kupa Balistik 2. Model (Saf Direct PPO, calisma zamaninda sifir RK4) icin
uc asamali paralel optimizasyon yurutur:
  1. Asama (Paralel Optuna TPE): 4 isci, SQLite WAL calismasi uzerinden 24 deneme;
     sizintisiz dogrulama kumesinde (seed=20000: 400 DR + 200 Det atis) en yuksek
     basket % + dusuk merkez sapma + dusuk carpisma oranini veren cesitli Top-3
     konfigurasyonu secer.
  2. Asama (Coklu-Seed Final): Top-3 konfigurasyon x 3 tohum = 9 final aday,
     her biri 280,000 PPO adimi boyunca en iyi kontrol noktasini saklar ve
     SB3 <-> NumPy (< 1e-4) esitligini dogrular.
  3. Asama (1,000-Atis Olcut + Gercek Webots 5-Senaryo Elemesi):
     Resmi `eval_ballistics` (500 DR + 500 Det atis, seed=42) uzerinde
     `baseline_current` (`cup_ballistic_policy.npz`) ve 9 adayi kiyaslar;
     Top-4 adayi + `baseline_current` gercek Webots dijital ikizinde
     1.20..2.60 m senaryolarinda (`CUP_BALLISTIC_MODEL`) yaristirir ve
     tam `REPORT.json` uretir.

KULLANIM:
  .\venv\Scripts\python.exe -B turret_basket\rl\optimize_ballistics_optuna.py --smoke --fresh
  .\venv\Scripts\python.exe -B turret_basket\rl\optimize_ballistics_optuna.py --fresh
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
from analysis.eval_webots_closed_loop import run_basket_scenario  # noqa: E402
from analysis.turret_fcs.webots_optuna_runtime import (  # noqa: E402
    atomic_write_json,
    init_wal_study,
    kill_process_tree,
    run_locked_ask_tell_optimize,
)
from turret_basket.config import CONFIG  # noqa: E402
from turret_basket.rl.cup_env import BallisticBasketEnv, simulate_cup_shot  # noqa: E402
from turret_basket.rl.eval_ballistics import _evaluate_policy  # noqa: E402
from turret_basket.rl.train_rl import (  # noqa: E402
    _encode_action,
    _encode_obs,
    _extract_actor_weights,
    _numpy_forward,
    _restore_actor_weights,
    _save_weights_to_npz,
    _solve_centered_warmstart_target,
    _verify_sb3_numpy_parity,
    _warmstart_actor_and_critic,
)
from turret_basket.rl_ballistics import RLBallistics  # noqa: E402

DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "turret_basket_p2_optuna"
BASELINE_NPZ = PROJECT_ROOT / "turret_basket" / "rl" / "models" / "cup_ballistic_policy.npz"
STUDY_NAME = "basket_p2_ballistic_optuna"

BASKET_WEBOTS_SCENARIOS: list[dict[str, Any]] = [
    {"name": "cup_120cm_dz_neg10", "target_x": -0.08, "target_y": 1.20, "table_dz": -0.10},
    {"name": "cup_155cm_dz_000", "target_x": 0.00, "target_y": 1.55, "table_dz": 0.00},
    {"name": "cup_200cm_dz_pos10", "target_x": 0.12, "target_y": 2.00, "table_dz": 0.10},
    {"name": "cup_240cm_dz_neg15", "target_x": -0.10, "target_y": 2.40, "table_dz": -0.15},
    {"name": "cup_260cm_dz_000", "target_x": 0.06, "target_y": 2.60, "table_dz": 0.00},
]

SEARCH_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "hidden_dim": (128.0, 256.0, False),
    "learning_rate": (1.5e-5, 2.5e-4, True),
    "clip_range": (0.06, 0.22, False),
    "ent_coef": (1e-6, 1e-3, True),
    "log_std_init": (-3.6, -2.0, False),
    "n_epochs": (4.0, 8.0, False),
    "batch_size": (256.0, 512.0, False),
    "target_offset_m": (-0.004, 0.012, False),
}

ENQUEUED_TRIALS: list[dict[str, Any]] = [
    {
        "hidden_dim": 128,
        "learning_rate": 4.0e-5,
        "clip_range": 0.10,
        "ent_coef": 5e-6,
        "log_std_init": -3.2,
        "n_epochs": 4,
        "batch_size": 256,
        "target_offset_m": 0.004,
    },
    {
        "hidden_dim": 192,
        "learning_rate": 6.5e-5,
        "clip_range": 0.12,
        "ent_coef": 2e-5,
        "log_std_init": -2.8,
        "n_epochs": 6,
        "batch_size": 512,
        "target_offset_m": 0.002,
    },
    {
        "hidden_dim": 256,
        "learning_rate": 5.0e-5,
        "clip_range": 0.14,
        "ent_coef": 1e-5,
        "log_std_init": -3.0,
        "n_epochs": 6,
        "batch_size": 256,
        "target_offset_m": 0.007,
    },
]


def _build_warmstart_dataset_offset(
    target_offset_m: float,
    n_dist: int = 36,
    n_dz: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dists = np.linspace(1.0, 3.05, n_dist)
    dzs = np.linspace(-0.85, 0.35, n_dz)
    obs_list, act_list, rew_list = [], [], []
    for d in dists:
        for dz in dzs:
            d_f = float(d)
            dz_f = float(dz)
            tilt_deg, speed_mps = _solve_centered_warmstart_target(
                dist_m=d_f,
                delta_z_m=dz_f,
                target_offset_m=float(target_offset_m),
            )
            ok, miss_m, _, vy_rim, _, _ = simulate_cup_shot(
                dist_m=d_f,
                v0=speed_mps,
                theta_launch_rad=math.radians(tilt_deg),
                table_rel_y=dz_f - 0.1065,
                rim_rel_y=dz_f,
                dt=0.002,
            )
            if ok:
                speed_pen = float(CONFIG.rl.speed_penalty_weight * (speed_mps ** 2))
                center_bonus = 30.0 * math.exp(-0.5 * (miss_m / 0.015) ** 2)
                steep_bonus = min(15.0, abs(vy_rim) * 5.0)
                rew = float(CONFIG.rl.basket_reward + center_bonus + steep_bonus - speed_pen)
                obs_list.append(_encode_obs(d_f, dz_f))
                act_list.append(_encode_action(tilt_deg, speed_mps))
                rew_list.append(rew)
    return (
        np.asarray(obs_list, dtype=np.float32),
        np.asarray(act_list, dtype=np.float32),
        np.asarray(rew_list, dtype=np.float32),
    )


def _weights_to_predict_fn(weights: tuple[np.ndarray, ...]):
    t_min = float(CONFIG.rl.tilt_offset_min_deg)
    t_max = float(CONFIG.rl.tilt_offset_max_deg)
    s_min = float(CONFIG.rl.speed_min_mps)
    s_max = float(CONFIG.rl.speed_max_mps)

    def _predict(dist_m: float, delta_z_m: float) -> tuple[float, float]:
        obs = _encode_obs(dist_m, delta_z_m)
        act = _numpy_forward(obs, weights)
        t_deg = float(np.clip(t_min + 0.5 * (float(act[0]) + 1.0) * (t_max - t_min), t_min, t_max))
        s_mps = float(np.clip(s_min + 0.5 * (float(act[1]) + 1.0) * (s_max - s_min), s_min, s_max))
        return t_deg, s_mps

    return _predict


def _evaluate_val_weights(
    weights: tuple[np.ndarray, ...],
    n_dr: int = 400,
    n_det: int = 200,
    base_seed: int = 20000,
) -> tuple[float, dict[str, float]]:
    pred_fn = _weights_to_predict_fn(weights)
    m_dr = _evaluate_policy("val_dr", pred_fn, domain_randomization=True, n_shots=n_dr, seed=base_seed)
    m_det = _evaluate_policy("val_det", pred_fn, domain_randomization=False, n_shots=n_det, seed=base_seed + 1000)
    val_score = float(
        m_dr.basket_rate_pct
        + 0.5 * m_det.basket_rate_pct
        - 2.5 * m_dr.mean_miss_cm
        - 2.0 * m_det.mean_miss_cm
        - 0.8 * m_dr.collision_rate_pct
    )
    metrics = {
        "val_score": round(val_score, 4),
        "dr_rate_pct": round(m_dr.basket_rate_pct, 2),
        "dr_miss_cm": round(m_dr.mean_miss_cm, 3),
        "dr_coll_pct": round(m_dr.collision_rate_pct, 2),
        "det_rate_pct": round(m_det.basket_rate_pct, 2),
        "det_miss_cm": round(m_det.mean_miss_cm, 3),
    }
    return val_score, metrics


class _BestBasketCheckpointCallback(BaseCallback):
    """Periyodik DR+Det dogrulamasinda en iyi agirliklari saklar."""

    def __init__(self, eval_every: int, n_dr: int, n_det: int, base_seed: int = 20000):
        super().__init__(verbose=0)
        self.eval_every = max(4096, int(eval_every))
        self.n_dr = int(n_dr)
        self.n_det = int(n_det)
        self.base_seed = int(base_seed)
        self._last_eval = 0
        self.best_val_score = -1e9
        self.best_metrics: dict[str, float] = {}
        self.best_weights: tuple[np.ndarray, ...] = ()
        self.best_state_dict: dict[str, torch.Tensor] | None = None
        self.best_step = 0

    def record(self) -> None:
        w = _extract_actor_weights(self.model)
        v_score, met = _evaluate_val_weights(w, n_dr=self.n_dr, n_det=self.n_det, base_seed=self.base_seed)
        if v_score > self.best_val_score or not self.best_weights:
            self.best_val_score = v_score
            self.best_metrics = met
            self.best_weights = w
            self.best_state_dict = {
                k: v.detach().cpu().clone() for k, v in self.model.policy.state_dict().items()
            }
            self.best_step = int(self.num_timesteps)

    def _on_training_start(self) -> None:
        self.record()
        self._last_eval = int(self.num_timesteps)

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_eval) >= self.eval_every:
            self._last_eval = int(self.num_timesteps)
            self.record()
        return True

    def _on_training_end(self) -> None:
        self.record()


def _train_single_basket_run(
    params: dict[str, Any],
    total_steps: int,
    seed: int,
    n_envs: int,
    threads: int,
    n_dr: int,
    n_det: int,
    eval_every: int,
    smoke: bool = False,
) -> tuple[PPO, tuple[np.ndarray, ...], dict[str, float], int]:
    torch.set_num_threads(max(1, int(threads)))
    torch.manual_seed(int(seed))
    n_envs_i = max(1, int(n_envs))

    vec_env = DummyVecEnv(
        [
            lambda: BallisticBasketEnv(
                domain_randomization=True,
                dist_range=(1.10, 2.95),
                height_offset_range=(-0.50, 0.48),
            )
            for _ in range(n_envs_i)
        ]
    )
    try:
        hd = int(params["hidden_dim"])
        lr_base = float(params["learning_rate"])
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=lambda prog, b=lr_base: max(3e-6, b * prog),
            n_steps=max(512, 4096 // n_envs_i),
            batch_size=int(params["batch_size"]),
            n_epochs=int(params["n_epochs"]),
            gamma=0.0,
            gae_lambda=0.95,
            clip_range=float(params["clip_range"]),
            ent_coef=float(params["ent_coef"]),
            max_grad_norm=0.5,
            policy_kwargs={
                "net_arch": {"pi": [hd, hd], "vf": [hd, hd]},
                "activation_fn": torch.nn.Tanh,
                "log_std_init": float(params["log_std_init"]),
            },
            seed=int(seed),
            verbose=0,
            device="cpu",
        )

        obs_d, act_d, rew_d = _build_warmstart_dataset_offset(
            target_offset_m=float(params["target_offset_m"]),
            n_dist=16 if smoke else 36,
            n_dz=16 if smoke else 36,
        )
        _warmstart_actor_and_critic(
            model,
            obs_d,
            act_d,
            rew_d,
            actor_epochs=300 if smoke else 2500,
            critic_epochs=100 if smoke else 600,
        )

        cb = _BestBasketCheckpointCallback(eval_every=eval_every, n_dr=n_dr, n_det=n_det, base_seed=20000)
        model.learn(total_timesteps=int(total_steps), callback=cb, progress_bar=False)
        if cb.best_state_dict is not None:
            model.policy.load_state_dict(copy.deepcopy(cb.best_state_dict))
        if cb.best_weights:
            _restore_actor_weights(model, cb.best_weights)
        weights = _extract_actor_weights(model)
        return model, weights, dict(cb.best_metrics), int(cb.best_step)
    finally:
        vec_env.close()


def _suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "hidden_dim": trial.suggest_categorical("hidden_dim", [128, 192, 256]),
        "learning_rate": trial.suggest_float("learning_rate", 1.5e-5, 2.5e-4, log=True),
        "clip_range": trial.suggest_float("clip_range", 0.06, 0.22),
        "ent_coef": trial.suggest_float("ent_coef", 1e-6, 1e-3, log=True),
        "log_std_init": trial.suggest_float("log_std_init", -3.6, -2.0),
        "n_epochs": trial.suggest_categorical("n_epochs", [4, 6, 8]),
        "batch_size": trial.suggest_categorical("batch_size", [256, 512]),
        "target_offset_m": trial.suggest_float("target_offset_m", -0.004, 0.012),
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
    rows.sort(key=lambda r: float("inf") if r["cost"] is None else float(r["cost"]))
    atomic_write_json(out_dir / "phase1_summary.json", {"target_trials": int(target_trials), "trials": rows})


def _run_optuna_worker(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    db_path = out_dir / "optuna_basket_p2.db"
    lock_path = out_dir / "optuna_basket_p2.lock"
    study, _ = init_wal_study(db_path, STUDY_NAME, ENQUEUED_TRIALS, fresh=False)
    n_dr = 30 if args.smoke else 400
    n_det = 20 if args.smoke else 200
    eval_every = 4096 if args.smoke else 16384
    local_idx = [0]

    def _eval_trial(params: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        t0 = time.perf_counter()
        local_idx[0] += 1
        seed = 300 + int(args.worker_id) * 100 + local_idx[0]
        model, _, metrics, best_step = _train_single_basket_run(
            params=params,
            total_steps=int(args.trial_steps),
            seed=seed,
            n_envs=int(args.n_envs),
            threads=int(args.threads_per_worker),
            n_dr=n_dr,
            n_det=n_det,
            eval_every=eval_every,
            smoke=bool(args.smoke),
        )
        _ = model
        wall_s = round(time.perf_counter() - t0, 2)
        val_score = float(metrics["val_score"])
        print(
            f"[P1 W{args.worker_id}] val={val_score:.2f} | DR={metrics['dr_rate_pct']:.1f}%({metrics['dr_miss_cm']:.2f}cm) "
            f"Det={metrics['det_rate_pct']:.1f}%({metrics['det_miss_cm']:.2f}cm) coll={metrics['dr_coll_pct']:.1f}% | "
            f"hd={params['hidden_dim']} off={params['target_offset_m']*1000:+.1f}mm step={best_step} ({wall_s:.1f}s)",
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
    for min_dist in (0.30, 0.12, 0.0):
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


def _run_final_worker(args: argparse.Namespace) -> None:
    manifest_path = Path(args.out_dir) / "final_manifest.json"
    jobs = json.loads(manifest_path.read_text(encoding="utf-8"))["jobs"]
    my_jobs = [j for idx, j in enumerate(jobs) if (idx % int(args.workers)) == int(args.worker_id)]
    n_dr = 30 if args.smoke else 400
    n_det = 20 if args.smoke else 200
    eval_every = 4096 if args.smoke else 16384

    for job in my_jobs:
        npz_path = Path(job["npz_path"])
        zip_path = Path(job["zip_path"])
        meta_path = Path(job["meta_path"])
        if npz_path.exists() and zip_path.exists() and meta_path.exists():
            print(f"[P2 W{args.worker_id}] Resume skip: {npz_path.name}", flush=True)
            continue

        npz_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        model, weights, val_metrics, best_step = _train_single_basket_run(
            params=job["params"],
            total_steps=int(args.final_steps),
            seed=int(job["seed"]),
            n_envs=int(args.n_envs),
            threads=int(args.threads_per_worker),
            n_dr=n_dr,
            n_det=n_det,
            eval_every=eval_every,
            smoke=bool(args.smoke),
        )
        _save_weights_to_npz(weights, npz_path)
        parity_diff = _verify_sb3_numpy_parity(model, weights)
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
            f"[P2 W{args.worker_id}] {job['model_id']} | val={val_metrics['val_score']:.2f} | "
            f"DR={val_metrics['dr_rate_pct']:.1f}% ({val_metrics['dr_miss_cm']:.2f}cm) "
            f"Det={val_metrics['det_rate_pct']:.1f}% ({meta['wall_s']:.1f}s)",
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


def _bench_score(dr_m: dict[str, Any], det_m: dict[str, Any]) -> float:
    return float(
        float(dr_m["basket_rate_pct"])
        + 0.5 * float(det_m["basket_rate_pct"])
        - 2.5 * float(dr_m["mean_miss_cm"])
        - 2.0 * float(det_m["mean_miss_cm"])
        - 0.8 * float(dr_m["collision_rate_pct"])
    )


def _eval_and_eliminate(
    out_dir: Path,
    manifest_jobs: list[dict[str, Any]],
    n_shots_bench: int,
    webots_top_n: int,
    smoke: bool,
) -> Path:
    entries: list[tuple[str, Path]] = [("baseline_current", BASELINE_NPZ)]
    for job in manifest_jobs:
        entries.append((job["model_id"], Path(job["npz_path"])))

    bench_rows: list[dict[str, Any]] = []
    for model_id, npz_path in entries:
        ctrl = RLBallistics(models_dir=npz_path.parent, model_name=npz_path.name)

        def _pred(d: float, dz: float, c=ctrl) -> tuple[float, float]:
            lp = c.compute_launch_parameters(d, dz)
            return lp.tilt_offset_deg, lp.speed_mps

        m_dr = _evaluate_policy(model_id, _pred, domain_randomization=True, n_shots=n_shots_bench, seed=20042)
        m_det = _evaluate_policy(model_id, _pred, domain_randomization=False, n_shots=n_shots_bench, seed=20042)
        dr_d = dataclasses.asdict(m_dr)
        det_d = dataclasses.asdict(m_det)
        b_score = _bench_score(dr_d, det_d)
        row = {
            "model_id": model_id,
            "npz_path": str(npz_path),
            "bench_score": round(b_score, 4),
            "eval_bench": {"DR": dr_d, "DET": det_d},
        }
        bench_rows.append(row)
        print(
            f"[BENCH] {model_id:18s} | DR={dr_d['basket_rate_pct']:6.2f}% ({dr_d['mean_miss_cm']:.2f}cm, coll={dr_d['collision_rate_pct']:.2f}%) | "
            f"DET={det_d['basket_rate_pct']:6.2f}% ({det_d['mean_miss_cm']:.2f}cm) | score={b_score:.2f}",
            flush=True,
        )

    cands_only = [r for r in bench_rows if r["model_id"] != "baseline_current"]
    cands_only.sort(key=lambda r: float(r["bench_score"]), reverse=True)
    baseline_row = next(r for r in bench_rows if r["model_id"] == "baseline_current")

    webots_targets = [baseline_row, *cands_only[: int(webots_top_n)]]
    cl_rt = _load_cl_runtime()
    wb_scs = BASKET_WEBOTS_SCENARIOS[:1] if smoke else BASKET_WEBOTS_SCENARIOS

    for idx, row in enumerate(webots_targets):
        wb_out: dict[str, Any] = {}
        for s_idx, sc in enumerate(wb_scs):
            extra = {"CUP_BALLISTIC_MODEL": row["npz_path"]} if row["model_id"] != "baseline_current" else None
            wb_out[sc["name"]] = run_basket_scenario(
                cl_rt,
                port=1380 + (idx * 5 + s_idx) % 20,
                extra_env=extra,
                **sc,
            )
        n_sc = max(1, len(wb_out))
        scored_cnt = sum(1 for v in wb_out.values() if v.get("scored"))
        offs = [float(v["radial_off_cm"]) for v in wb_out.values() if v.get("radial_off_cm") is not None]
        mean_off = float(np.mean(offs)) if offs else 999.0
        row["webots_closed_loop"] = {
            "baskets": scored_cnt,
            "total": n_sc,
            "basket_pct": round(100.0 * scored_cnt / n_sc, 1),
            "mean_radial_off_cm": round(mean_off, 2),
            "scenarios": wb_out,
        }
        print(
            f"[WEBOTS] {row['model_id']:18s} | {scored_cnt}/{n_sc} ({row['webots_closed_loop']['basket_pct']:.1f}%) | "
            f"mean_off={mean_off:.2f} cm",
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
    db_path = out_dir / "optuna_basket_p2.db"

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
            seed = 910 + r_idx * 10 + s_idx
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

    _eval_and_eliminate(
        out_dir=out_dir,
        manifest_jobs=jobs,
        n_shots_bench=40 if args.smoke else 500,
        webots_top_n=1 if args.smoke else 4,
        smoke=bool(args.smoke),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Basket Policy 2 paralel Optuna + Webots optimizasyonu")
    p.add_argument("--role", choices=("orchestrator", "optuna-worker", "final-worker"), default="orchestrator")
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--worker-trials", type=int, default=6)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--final-workers", type=int, default=3)
    p.add_argument("--n-trials", type=int, default=24)
    p.add_argument("--trial-steps", type=int, default=90000)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--seeds-per-config", type=int, default=3)
    p.add_argument("--final-steps", type=int, default=280000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--threads-per-worker", type=int, default=2)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke and args.role == "orchestrator":
        args.workers = 2
        args.final_workers = 1
        args.n_trials = 4
        args.trial_steps = 4096
        args.top_k = 1
        args.seeds_per_config = 1
        args.final_steps = 4096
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
