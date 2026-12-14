r"""
================================================================================
BASKET CHALLENGE: 1. MODEL PARALEL OPTUNA + COKLU-SEED + WEBOTS 6-MESAFE ELEMESI
================================================================================
Kupa Takipcisi (21-D 0-wrapper Equivariant FiLM CAPSPPO, `cup_tracker_policy.npz`)
icin `turret_fcs` kalitesinde uc asamali paralel optimizasyon yurutur:
  1. Asama (Paralel Optuna TPE): 4 isci, SQLite WAL calismasi uzerinden 16 deneme x
     2 tohum x 250,000 adim (hem `use_bc=0` soguk baslangic hem `use_bc=1` BC
     on-egitimli); 6-mesafe Python simulatoruyle en iyi Top-3 cesitli ayari secer.
  2. Asama (Coklu-Seed Final): Top-3 konfigurasyon x 2 tohum = 6 final model,
     her biri 750,000 CAPSPPO adimi boyunca en iyi kontrol noktasini saklar ve
     SB3/NumPy/simetri/sizinti testlerinden gecirir.
  3. Asama (Gercek Webots 6-Mesafe Elemesi): `baseline_current` + 6 final adayi
     tek Webots dijital ikiz oturumunda 100..300 cm mesafelerde yaristirip
     `REPORT.json` uretir.

KULLANIM:
  .\venv\Scripts\python.exe -B turret_basket\rl\optimize_tracker_optuna.py --smoke --fresh
  .\venv\Scripts\python.exe -B turret_basket\rl\optimize_tracker_optuna.py --fresh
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

import numpy as np
import optuna
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.turret_fcs.webots_optuna_runtime import (  # noqa: E402
    CrossProcessFileLock,
    atomic_write_json,
    init_wal_study,
    kill_process_tree,
    make_rdb_storage,
)
from turret_basket.rl.cup_tracker_env import CupTrackerEnv  # noqa: E402
from turret_basket.rl.eval_tracker_webots import evaluate_trackers_in_webots  # noqa: E402
from turret_basket.rl.train_tracker import (  # noqa: E402
    _BestCupTrackerCallback,
    _collect_warmstart_rollouts,
    _warmstart_policy_bc,
    evaluate_policy_offline_6dist,
    make_cosine_lr,
    verify_exported_cup_policy,
)
from turret_basket.rl_tracker import (  # noqa: E402
    DEFAULT_CUP_TRACKER_POLICY_PATH,
    RLTracker as CupTracker,
)
from turret_fcs.rl.symmetric_policy import (  # noqa: E402
    CAPSPPO,
    SymmetricTurretPolicy,
    extract_equivariant_weights,
)

DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "turret_basket_p1_optuna"
STUDY_NAME = "basket_p1_zero_wrapper_21d"

SEARCH_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "use_bc": (0.0, 1.0, False),
    "learning_rate": (4e-5, 5e-4, True),
    "caps_s": (0.02, 0.25, True),
    "caps_t": (0.02, 0.35, True),
    "hinge_tol_deg": (0.04, 0.12, False),
    "lambda_u": (0.008, 0.060, True),
    "mu_du": (0.15, 0.70, True),
    "l1_u": (0.003, 0.025, True),
    "l1_du": (0.006, 0.040, True),
    "progress_gain": (1.20, 2.60, False),
    "precision_gain": (0.25, 0.90, False),
    "ent_coef": (5e-5, 1.0e-3, True),
}

WARM_START_TRIALS: list[dict[str, Any]] = [
    {
        "use_bc": 0,
        "learning_rate": 2.2e-4,
        "caps_s": 0.06,
        "caps_t": 0.14,
        "hinge_tol_deg": 0.075,
        "lambda_u": 0.022,
        "mu_du": 0.32,
        "l1_u": 0.009,
        "l1_du": 0.018,
        "progress_gain": 1.85,
        "precision_gain": 0.55,
        "ent_coef": 2.5e-4,
    },
    {
        "use_bc": 0,
        "learning_rate": 3.2e-4,
        "caps_s": 0.04,
        "caps_t": 0.10,
        "hinge_tol_deg": 0.060,
        "lambda_u": 0.016,
        "mu_du": 0.25,
        "l1_u": 0.006,
        "l1_du": 0.014,
        "progress_gain": 2.15,
        "precision_gain": 0.65,
        "ent_coef": 3.5e-4,
    },
    {
        "use_bc": 1,
        "learning_rate": 7e-5,
        "caps_s": 0.08,
        "caps_t": 0.20,
        "hinge_tol_deg": 0.085,
        "lambda_u": 0.030,
        "mu_du": 0.40,
        "l1_u": 0.012,
        "l1_du": 0.025,
        "progress_gain": 1.55,
        "precision_gain": 0.55,
        "ent_coef": 1.0e-4,
    },
    {
        "use_bc": 1,
        "learning_rate": 1.1e-4,
        "caps_s": 0.05,
        "caps_t": 0.14,
        "hinge_tol_deg": 0.070,
        "lambda_u": 0.024,
        "mu_du": 0.34,
        "l1_u": 0.010,
        "l1_du": 0.020,
        "progress_gain": 1.80,
        "precision_gain": 0.60,
        "ent_coef": 1.5e-4,
    },
]


def _suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "use_bc": trial.suggest_categorical("use_bc", [0, 1]),
        "learning_rate": trial.suggest_float("learning_rate", 4e-5, 5e-4, log=True),
        "caps_s": trial.suggest_float("caps_s", 0.02, 0.25, log=True),
        "caps_t": trial.suggest_float("caps_t", 0.02, 0.35, log=True),
        "hinge_tol_deg": trial.suggest_float("hinge_tol_deg", 0.04, 0.12),
        "lambda_u": trial.suggest_float("lambda_u", 0.008, 0.060, log=True),
        "mu_du": trial.suggest_float("mu_du", 0.15, 0.70, log=True),
        "l1_u": trial.suggest_float("l1_u", 0.003, 0.025, log=True),
        "l1_du": trial.suggest_float("l1_du", 0.006, 0.040, log=True),
        "progress_gain": trial.suggest_float("progress_gain", 1.20, 2.60),
        "precision_gain": trial.suggest_float("precision_gain", 0.25, 0.90),
        "ent_coef": trial.suggest_float("ent_coef", 5e-5, 1.0e-3, log=True),
    }


def _train_single_cup_run(
    params: dict[str, Any],
    timesteps: int,
    seed: int,
    n_envs: int,
    threads: int,
    smoke: bool = False,
) -> tuple[CAPSPPO, float, dict[str, float]]:
    torch.set_num_threads(max(1, int(threads)))
    torch.manual_seed(int(seed))
    n_envs_i = max(1, int(n_envs))

    def _make_env():
        return Monitor(
            CupTrackerEnv(
                hinge_tol_deg=float(params["hinge_tol_deg"]),
                lambda_u=float(params["lambda_u"]),
                mu_du=float(params["mu_du"]),
                l1_u=float(params["l1_u"]),
                l1_du=float(params["l1_du"]),
                progress_gain=float(params["progress_gain"]),
                precision_gain=float(params["precision_gain"]),
            )
        )

    vec_env = DummyVecEnv([_make_env for _ in range(n_envs_i)])
    try:
        use_bc = int(params["use_bc"]) == 1
        policy_kwargs: dict[str, Any] = {
            "hidden_dim": 96,
            "vf_hidden_dim": 256,
            "actor_obs_dim": 21,
        }
        if use_bc:
            policy_kwargs["log_std_init"] = -2.2

        model = CAPSPPO(
            policy=SymmetricTurretPolicy,
            env=vec_env,
            learning_rate=make_cosine_lr(float(params["learning_rate"]), floor_lr=5e-6),
            n_steps=max(256, 2048 // n_envs_i),
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.14,
            ent_coef=float(params["ent_coef"]),
            seed=int(seed),
            verbose=0,
            device="cpu",
            caps_lambda_s=float(params["caps_s"]),
            caps_lambda_t=float(params["caps_t"]),
            policy_kwargs=policy_kwargs,
        )

        if use_bc:
            bc_eps = 20 if smoke else 400
            obs_ds, act_ds, ret_ds = _collect_warmstart_rollouts(n_episodes=bc_eps, seed=int(seed) + 100)
            _warmstart_policy_bc(
                model,
                obs_ds,
                act_ds,
                ret_ds,
                actor_epochs=25 if smoke else 200,
                critic_epochs=15 if smoke else 80,
            )

        eval_freq = 4096 if smoke else 32768
        cb = _BestCupTrackerCallback(eval_freq=eval_freq, verbose=0)
        model.learn(total_timesteps=int(timesteps), callback=cb, progress_bar=False)

        final_cost, final_summary = evaluate_policy_offline_6dist(model.policy)
        if cb.best_state_dict is not None and cb.best_cost < final_cost:
            model.policy.load_state_dict(cb.best_state_dict)
            return model, float(cb.best_cost), dict(cb.best_summary)
        return model, float(final_cost), dict(final_summary)
    finally:
        vec_env.close()


def _write_phase1_summary(study: optuna.Study, out_dir: Path, target_trials: int) -> None:
    trials = study.get_trials(deepcopy=False)
    records = []
    for t in sorted(trials, key=lambda x: x.number):
        if t.state not in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED):
            continue
        records.append(
            {
                "trial": int(t.number),
                "state": t.state.name,
                "cost": None if t.value is None else round(float(t.value), 4),
                "params": dict(t.params),
                "metrics": t.user_attrs.get("metrics", {}),
                "wall_s": t.user_attrs.get("wall_s"),
            }
        )
    records.sort(key=lambda r: float("inf") if r["cost"] is None else float(r["cost"]))
    atomic_write_json(
        out_dir / "phase1_summary.json",
        {"target_trials": int(target_trials), "trials": records},
    )


def _run_phase1_worker(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    db_path = out_dir / "phase1_optuna.db"
    lock_path = db_path.with_suffix(".lock")
    storage = make_rdb_storage(db_path)
    sampler = optuna.samplers.TPESampler(
        seed=2026 + 37 * int(args.worker_id),
        n_startup_trials=max(4, min(10, int(args.trials) // 2)),
        multivariate=True,
    )
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=max(3, min(6, int(args.trials) // 2)),
        n_warmup_steps=0,
    )
    study = optuna.load_study(study_name=STUDY_NAME, storage=storage, sampler=sampler, pruner=pruner)

    for _ in range(int(args.worker_trials)):
        with CrossProcessFileLock(lock_path):
            trial = study.ask()
            params = _suggest_params(trial)
            trial_num = int(trial.number)

        t0 = time.perf_counter()
        seed1 = 100 + 2 * trial_num
        m1, c1, met1 = _train_single_cup_run(
            params=params,
            timesteps=int(args.screen_steps),
            seed=seed1,
            n_envs=int(args.n_envs),
            threads=int(args.threads_per_worker),
            smoke=bool(args.smoke),
        )
        _ = m1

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
                f"[P1 W{args.worker_id} T#{trial_num:02d}] PRUNED S1 cost={c1:.3f} "
                f"(rms={met1['mean_rms']:.3f} over={met1['mean_over']:.3f})",
                flush=True,
            )
            continue

        if int(args.screen_seeds) >= 2:
            m2, c2, met2 = _train_single_cup_run(
                params=params,
                timesteps=int(args.screen_steps),
                seed=seed1 + 1,
                n_envs=int(args.n_envs),
                threads=int(args.threads_per_worker),
                smoke=bool(args.smoke),
            )
            _ = m2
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
            f"[P1 W{args.worker_id} T#{trial_num:02d}] cost={final_cost:.3f} | bc={params['use_bc']} | "
            f"rms={merged['mean_rms']:.3f} lock={merged['mean_lock']:.1f}% | "
            f"over={merged['mean_over']:.3f} flip={merged['mean_flip']:.2f}% ({wall_s:.1f}s)",
            flush=True,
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
        raise RuntimeError(f"Phase 1 tamamlanan trial bulunamadi: {summary_path}")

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


def _run_phase2_worker(args: argparse.Namespace) -> None:
    manifest_path = Path(args.out_dir) / "phase2_manifest.json"
    jobs = json.loads(manifest_path.read_text(encoding="utf-8"))["jobs"]
    my_jobs = [j for idx, j in enumerate(jobs) if (idx % int(args.workers)) == int(args.worker_id)]

    for job in my_jobs:
        zip_path = Path(job["zip_path"])
        npz_path = Path(job["npz_path"])
        meta_path = Path(job["meta_path"])
        if zip_path.exists() and npz_path.exists() and meta_path.exists():
            print(f"[P2 W{args.worker_id}] Resume skip: {npz_path.name}", flush=True)
            continue

        t0 = time.perf_counter()
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"[P2 W{args.worker_id}] Training {job['model_id']} (steps={job['timesteps']:,}, bc={job['params']['use_bc']}, seed={job['seed']})...",
            flush=True,
        )
        model, off_cost, off_summary = _train_single_cup_run(
            params=job["params"],
            timesteps=int(job["timesteps"]),
            seed=int(job["seed"]),
            n_envs=int(args.n_envs),
            threads=int(args.threads_per_worker),
            smoke=bool(args.smoke),
        )
        model.save(str(zip_path))
        weights = extract_equivariant_weights(model.policy)
        np.savez_compressed(npz_path, **weights)
        checks = verify_exported_cup_policy(model, npz_path)

        wall_s = round(time.perf_counter() - t0, 2)
        meta = {
            "model_id": job["model_id"],
            "rank": int(job["rank"]),
            "trial": int(job["trial"]),
            "seed": int(job["seed"]),
            "params": job["params"],
            "offline_cost": round(off_cost, 4),
            "offline_summary": off_summary,
            "checks": checks,
            "wall_s": wall_s,
            "zip_path": str(zip_path),
            "npz_path": str(npz_path),
        }
        atomic_write_json(meta_path, meta)
        print(
            f"[P2 W{args.worker_id}] Done {job['model_id']} | off_cost={off_cost:.3f} | "
            f"rms={off_summary['mean_rms']:.3f} lock={off_summary['mean_lock']:.1f}% "
            f"over={off_summary['mean_over']:.3f} flip={off_summary['mean_flip']:.2f}% ({wall_s:.1f}s)",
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


def _webots_elim_score(wb: dict[str, Any]) -> float:
    return float(
        float(wb["robust_cost"])
        + 50.0 * max(0.0, 99.9 - float(wb["mean_lock_pct"]))
        + 25.0 * max(0.0, float(wb["mean_flip_rate"]) - 0.10)
        + 40.0 * max(0.0, float(wb["mean_overshoot"]) - 0.05)
    )


def _run_webots_elimination(out_dir: Path, port: int) -> Path:
    manifest = json.loads((out_dir / "phase2_manifest.json").read_text(encoding="utf-8"))
    jobs = manifest["jobs"]

    configs: list[dict[str, Any]] = [
        {
            "name": "baseline_current",
            "factory": lambda p=DEFAULT_CUP_TRACKER_POLICY_PATH: CupTracker(
                model_path=str(p),
                zero_wrapper=True,
            ),
        }
    ]
    id_to_job = {j["model_id"]: j for j in jobs}
    for j in jobs:
        npz_p = Path(j["npz_path"])
        configs.append(
            {
                "name": j["model_id"],
                "factory": lambda p=npz_p: CupTracker(model_path=str(p), zero_wrapper=True),
            }
        )

    wb_results = evaluate_trackers_in_webots(configs, port=int(port))
    baseline_wb = wb_results["baseline_current"]

    ranked = []
    for mid, wb in wb_results.items():
        if mid == "baseline_current":
            continue
        job = id_to_job[mid]
        meta = json.loads(Path(job["meta_path"]).read_text(encoding="utf-8"))
        score = _webots_elim_score(wb)
        ranked.append(
            {
                "model_id": mid,
                "npz_path": job["npz_path"],
                "zip_path": job["zip_path"],
                "elim_score": round(score, 4),
                "webots_6dist": wb,
                "offline_cost": meta.get("offline_cost"),
                "offline_summary": meta.get("offline_summary"),
                "params": job["params"],
            }
        )
        print(
            f"[WEBOTS ELIM] {mid:18s} | cost={wb['robust_cost']:6.3f} | rms={wb['mean_tail_rms']:.3f} | "
            f"lock={wb['mean_lock_pct']:5.1f}% | over={wb['mean_overshoot']:.3f} | "
            f"flip={wb['mean_flip_rate']:4.2f}% | settle={wb['mean_settling']:.3f}s | elim={score:.3f}",
            flush=True,
        )

    ranked.sort(key=lambda r: float(r["elim_score"]))
    print(
        f"[BASELINE]     {'baseline_current':18s} | cost={baseline_wb['robust_cost']:6.3f} | "
        f"rms={baseline_wb['mean_tail_rms']:.3f} | lock={baseline_wb['mean_lock_pct']:5.1f}% | "
        f"over={baseline_wb['mean_overshoot']:.3f} | flip={baseline_wb['mean_flip_rate']:4.2f}% | "
        f"settle={baseline_wb['mean_settling']:.3f}s",
        flush=True,
    )

    report = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline_current": {
            "model_id": "baseline_current",
            "npz_path": str(DEFAULT_CUP_TRACKER_POLICY_PATH),
            "elim_score": round(_webots_elim_score(baseline_wb), 4),
            "webots_6dist": baseline_wb,
        },
        "ranked": ranked,
        "best_candidate": ranked[0] if ranked else None,
    }
    report_path = out_dir / "REPORT.json"
    atomic_write_json(report_path, report)
    print(f"[WEBOTS RAPORU KAYDEDILDI] {report_path}", flush=True)
    return report_path


def run_orchestrator(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "phase1_optuna.db"

    study, _ = init_wal_study(
        db_path=db_path,
        study_name=STUDY_NAME,
        enqueued_trials=WARM_START_TRIALS,
        fresh=bool(args.fresh),
        ckpt_path=out_dir / "phase1_summary.json",
    )
    finished = sum(
        1 for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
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
        _launch_workers("phase1", worker_args)

    _write_phase1_summary(
        optuna.load_study(study_name=STUDY_NAME, storage=make_rdb_storage(db_path)),
        out_dir,
        int(args.trials),
    )

    top_cands = _select_diverse_top_k(out_dir / "phase1_summary.json", int(args.top_k))
    jobs = []
    final_dir = out_dir / "final_models"
    final_dir.mkdir(parents=True, exist_ok=True)
    for rank, cand in enumerate(top_cands, start=1):
        t_num = int(cand["trial"])
        for s_idx in range(int(args.final_seeds)):
            seed = 800 + 10 * rank + s_idx
            model_id = f"r{rank}_t{t_num:03d}_s{seed}"
            jobs.append(
                {
                    "model_id": model_id,
                    "rank": rank,
                    "trial": t_num,
                    "seed": seed,
                    "timesteps": int(args.final_steps),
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
        worker_args.append(wa)
    _launch_workers("phase2", worker_args)

    _run_webots_elimination(out_dir=out_dir, port=int(args.webots_port))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Basket Policy 1 paralel Optuna + Webots 6-mesafe eleme hatti")
    p.add_argument("--role", choices=("orchestrator", "phase1", "phase2"), default="orchestrator")
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--worker-trials", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--trials", type=int, default=16)
    p.add_argument("--screen-seeds", type=int, default=2)
    p.add_argument("--screen-steps", type=int, default=250_000)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--final-seeds", type=int, default=2)
    p.add_argument("--final-steps", type=int, default=750_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--threads-per-worker", type=int, default=2)
    p.add_argument("--webots-port", type=int, default=1355)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke and args.role == "orchestrator":
        args.workers = 2
        args.trials = 2
        args.screen_seeds = 1
        args.screen_steps = 4096
        args.top_k = 1
        args.final_seeds = 1
        args.final_steps = 4096
        args.n_envs = 4
    return args


def main() -> None:
    args = parse_args()
    if args.role == "phase1":
        _run_phase1_worker(args)
    elif args.role == "phase2":
        _run_phase2_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
