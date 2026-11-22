#!/usr/bin/env python3
"""
================================================================================
DART CHALLENGE: WEBOTS OPTUNA TPE BULLSEYE KILITLENME OPTIMIZASYONU (1. MODEL)
================================================================================
1. Model (DartTracker / RL Kilitlenme Motoru) parametrelerini 6 farkli mesafede
(100cm, 140cm, 180cm, 220cm, 260cm, 300cm) Webots simulatorunde kosturarak
optimize eder ve turret_dart/rl/models/dart_tracker_params_webots.json ile
dart_tracker_params.json dosyalarina kaydeder.
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

WEBOTS_EXE = r"C:\Program Files\Webots\msys64\mingw64\bin\webots.exe"
WORLD_PATH = PROJECT_ROOT / "webots" / "worlds" / "turret_dart.wbt"

SCENARIOS = [
    (1.00, -0.16, 1.8, 1.3),
    (1.40, +0.20, 1.8, 1.1),
    (1.80, -0.18, 1.8, 1.2),
    (2.20, +0.22, 1.8, 1.0),
    (2.60, -0.14, 1.8, 1.2),
    (3.00, +0.18, 1.8, 1.1),
]

SEARCH_SPACE = {
    "deadband_pan_deg": (0.10, 0.40),
    "deadband_tilt_deg": (0.08, 0.32),
    "taper_pan_deg": (0.10, 0.35),
    "taper_tilt_deg": (0.08, 0.28),
    "in_flight_damping": (0.15, 0.65),
    "reversal_damping": (0.20, 0.65),
}


def score_scenario_csv(csv_path: Path, weight: float = 1.0) -> tuple[float, dict]:
    """Senaryo telemetrisinden kararlilik, RMS ve kilitlenme metrigini cikarir."""
    if not csv_path.exists():
        return 999.0, {"error": "telemetry_missing"}

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    det_rows = [r for r in rows if int(r.get("target_detected", 0)) == 1]
    if len(det_rows) < 15:
        return 999.0, {"error": "insufficient_detections", "count": len(det_rows)}

    sim_t = np.array([float(r["sim_time_sec"]) for r in det_rows])
    err_pan = np.array([float(r["err_pan"]) for r in det_rows])
    err_tilt = np.array([float(r["err_tilt"]) for r in det_rows])
    is_locked = np.array([int(r["is_locked"]) for r in det_rows])
    cmd_pan = np.array([float(r["cmd_pan_deg"]) for r in det_rows])
    cmd_tilt = np.array([float(r["cmd_tilt_deg"]) for r in det_rows])

    err_tot = np.hypot(err_pan, err_tilt)
    locked_idx = np.where(is_locked == 1)[0]
    settling_time = float(sim_t[locked_idx[0]] - sim_t[0]) if len(locked_idx) > 0 else 1.8

    t_end = sim_t[-1]
    tail_mask = sim_t >= (t_end - 1.0)
    tail_rms = float(np.sqrt(np.mean(err_tot[tail_mask] ** 2))) if np.any(tail_mask) else float(np.sqrt(np.mean(err_tot ** 2)))

    diff_p = np.diff(cmd_pan)
    diff_t = np.diff(cmd_tilt)
    moves_p = diff_p[np.abs(diff_p) > 1e-4]
    moves_t = diff_t[np.abs(diff_t) > 1e-4]
    flip_p = float(np.mean(np.sign(moves_p[1:]) != np.sign(moves_p[:-1])) * 100.0) if len(moves_p) > 2 else 0.0
    flip_t = float(np.mean(np.sign(moves_t[1:]) != np.sign(moves_t[:-1])) * 100.0) if len(moves_t) > 2 else 0.0
    flip_rate = 0.5 * (flip_p + flip_t)

    tail_lock_pct = float(np.mean(is_locked[tail_mask]) * 100.0) if np.any(tail_mask) else 0.0

    cost = (
        2.5 * tail_rms
        + 1.0 * settling_time
        + 0.04 * flip_rate
        + 3.0 * (1.0 - tail_lock_pct / 100.0)
    ) * weight

    return float(cost), {
        "settling_time": round(settling_time, 3),
        "tail_rms": round(tail_rms, 3),
        "flip_rate": round(flip_rate, 2),
        "tail_lock_pct": round(tail_lock_pct, 1),
        "cost": round(cost, 3),
    }


def run_single_simulation(
    params: dict[str, float],
    target_y: float,
    target_x: float,
    sim_time: float,
    label: str,
    port: int = 1292,
) -> tuple[float, dict]:
    """Tek bir dart tahtasi senaryosu icin Webots'u headless kosturur."""
    tmp_dir = Path(tempfile.gettempdir()) / "dart_tracker_optuna"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    dist_tag = f"{int(target_y * 100)}cm"
    tuning_file = tmp_dir / f"tune_{label}_{dist_tag}.json"
    tuning_file.write_text(json.dumps(params, indent=2), encoding="utf-8")

    csv_out = tmp_dir / f"tlm_{label}_{dist_tag}.csv"
    if csv_out.exists():
        csv_out.unlink()

    env = os.environ.copy()
    env["PATH"] = r"C:\Program Files\Webots\msys64\mingw64\bin;" + env.get("PATH", "")
    env.update({
        "PYTHONUTF8": "1",
        "DART_HEADLESS": "1",
        "DART_MAX_SIM_TIME": str(sim_time),
        "DART_TARGET_X": str(target_x),
        "DART_TARGET_Y": str(target_y),
        "DART_TUNING_JSON": str(tuning_file),
        "DART_TELEMETRY_CSV": str(csv_out),
    })

    cmd = [
        WEBOTS_EXE,
        f"--port={port}",
        "--batch",
        "--minimize",
        "--mode=fast",
        "--stdout",
        "--stderr",
        str(WORLD_PATH),
    ]

    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        proc.wait(timeout=max(25.0, sim_time * 4.0))
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        time.sleep(0.5)

    return score_scenario_csv(csv_out)


def evaluate_trial_all_scenarios(params: dict[str, float], trial_idx: int) -> tuple[float, dict]:
    scenario_costs = []
    scenario_metrics = {}

    for target_y, target_x, sim_t, weight in SCENARIOS:
        dist_tag = f"{int(target_y * 100)}cm"
        cost, metrics = run_single_simulation(
            params=params,
            target_y=target_y,
            target_x=target_x,
            sim_time=sim_t,
            label=f"trial_{trial_idx}",
            port=1293,
        )
        scenario_costs.append(cost * weight)
        scenario_metrics[dist_tag] = metrics

    robust_cost = float(np.mean(scenario_costs) + 0.30 * np.max(scenario_costs))
    return robust_cost, scenario_metrics


def main():
    parser = argparse.ArgumentParser(description="Webots Dart Tracker Optuna Optimization")
    parser.add_argument("--trials", type=int, default=12, help="Number of Optuna trials (default: 12)")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "models"
    baseline_path = out_dir / "dart_tracker_params.json"
    baseline_params = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    if baseline_params:
        study.enqueue_trial({k: float(baseline_params[k]) for k in SEARCH_SPACE if k in baseline_params})

    def objective(trial: optuna.Trial) -> float:
        params = {k: trial.suggest_float(k, *bounds) for k, bounds in SEARCH_SPACE.items()}
        params["aim_center_ratio"] = 0.50
        cost, _ = evaluate_trial_all_scenarios(params, trial.number)
        print(f"[TRIAL {trial.number:02d}] Robust Cost: {cost:.3f}", flush=True)
        return cost

    study.optimize(objective, n_trials=args.trials)

    best_params = dict(study.best_params)
    best_params["aim_center_ratio"] = 0.50

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dart_tracker_params_webots.json").write_text(json.dumps(best_params, indent=4), encoding="utf-8")
    (out_dir / "dart_tracker_params.json").write_text(json.dumps(best_params, indent=4), encoding="utf-8")
    print(f"[SAVE] Webots optimize edilen parametreler kaydedildi: {out_dir}")


if __name__ == "__main__":
    main()
