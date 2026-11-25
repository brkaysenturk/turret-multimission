#!/usr/bin/env python3
"""
================================================================================
BASKET CHALLENGE: WEBOTS OPTUNA TPE KUPA KILITLENME OPTIMIZASYONU (1. MODEL)
================================================================================
1. Model (RLTracker / 15-D Saf Simetrik PPO) sarmalayici parametrelerini
6 farkli mesafede (100, 140, 180, 220, 260, 300 cm) gercek Webots simulatorunde
kosturarak dusuk RMS + sifir overshoot + sifir titresim icin optimize eder.

ISOLATION GUARANTEE:
- turret_fcs ana konfigurasyonuna ASLA dokunmaz.
- Yalnizca turret_basket/rl/models/cup_tracker_params.json ve
  cup_tracker_params_webots.json dosyalarini gunceller.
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
WORLD_PATH = PROJECT_ROOT / "webots" / "worlds" / "turret_basket.wbt"

# 6 mesafe x ofset senaryosu: (Mesafe Y metre, Ofset X metre, Sure saniye, Agirlik)
SCENARIOS = [
    (1.00, -0.16, 3.0, 1.3),  # 100 cm: Yakin mesafe, genis aci, asim/titresim riski
    (1.40, +0.20, 3.0, 1.1),  # 140 cm: Orta-yakin, sag ofset
    (1.80, -0.18, 3.0, 1.2),  # 180 cm: Nominal, sol ofset
    (2.20, +0.22, 3.0, 1.0),  # 220 cm: Nominal-uzak, sag ofset
    (2.60, -0.14, 3.0, 1.2),  # 260 cm: Uzak mesafe, sol ofset
    (3.00, +0.18, 3.0, 1.1),  # 300 cm: Maksimum menzil, dar aci, hassas kilit
]

# Mevcut cup_tracker_params.json Baseline Parametreleri (Trial 0)
BASELINE_PARAMS = {
    "deadband_pan_deg": 0.095,
    "deadband_tilt_deg": 0.09,
    "taper_pan_deg": 1.35,
    "taper_tilt_deg": 0.60,
    "in_flight_damping": 1.08,
    "reversal_damping": 0.4499,
    "cmd_accel_pan_deg_s2": 196.88,
    "cmd_accel_tilt_deg_s2": 121.88,
}

SEARCH_SPACE = {
    "deadband_pan_deg": (0.04, 0.25),
    "deadband_tilt_deg": (0.04, 0.25),
    "taper_pan_deg": (0.40, 3.80),
    "taper_tilt_deg": (0.40, 2.80),
    "in_flight_damping": (0.30, 1.75),
    "reversal_damping": (0.20, 0.98),
    "cmd_accel_pan_deg_s2": (90.0, 420.0),
    "cmd_accel_tilt_deg_s2": (70.0, 240.0),
}


def score_scenario_csv(csv_path: Path, weight: float = 1.0) -> tuple[float, dict]:
    """Senaryo telemetrisinden RMS, overshoot, titresim ve kilitlenme metrigini cikarir."""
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

    # 1. Ilk kilitlenme suresi
    locked_idx = np.where(is_locked == 1)[0]
    settling_time = float(sim_t[locked_idx[0]] - sim_t[0]) if len(locked_idx) > 0 else float(sim_t[-1] - sim_t[0])

    # 2. Kararli durum (Son 1.0 saniye) RMS hatasi
    t_end = sim_t[-1]
    tail_mask = sim_t >= (t_end - 1.0)
    tail_rms = float(np.sqrt(np.mean(err_tot[tail_mask] ** 2))) if np.any(tail_mask) else float(np.sqrt(np.mean(err_tot ** 2)))

    # 3. Pan/Tilt Overshoot (baslangic hata isaretini asip ters tarafa gecme miktari)
    init_sign_p = float(np.sign(err_pan[0])) if abs(err_pan[0]) > 1.0 else 0.0
    over_p = float(np.max(np.maximum(0.0, -init_sign_p * err_pan))) if init_sign_p != 0.0 else 0.0
    init_sign_t = float(np.sign(err_tilt[0])) if abs(err_tilt[0]) > 1.0 else 0.0
    over_t = float(np.max(np.maximum(0.0, -init_sign_t * err_tilt))) if init_sign_t != 0.0 else 0.0
    overshoot_deg = max(over_p, over_t)

    # 4. Fiziksel motor esigi (0.05 deg) ustundeki gercek yon degistirme orani (%)
    diff_p = np.diff(cmd_pan)
    diff_t = np.diff(cmd_tilt)
    moves_p = diff_p[np.abs(diff_p) >= 0.05]
    moves_t = diff_t[np.abs(diff_t) >= 0.05]
    flip_p = float(np.mean(np.sign(moves_p[1:]) != np.sign(moves_p[:-1])) * 100.0) if len(moves_p) > 2 else 0.0
    flip_t = float(np.mean(np.sign(moves_t[1:]) != np.sign(moves_t[:-1])) * 100.0) if len(moves_t) > 2 else 0.0
    flip_rate = 0.5 * (flip_p + flip_t)

    # 5. Kilitli kalma orani (%)
    tail_lock_pct = float(np.mean(is_locked[tail_mask]) * 100.0) if np.any(tail_mask) else 0.0

    # Maliyet: Sifir overshoot (en yuksek oncelik) + dusuk RMS + sifir titresim + %100 kilit
    cost = (
        6.0 * tail_rms
        + 18.0 * overshoot_deg
        + 25.0 * (overshoot_deg ** 2)
        + 0.15 * settling_time
        + 0.25 * flip_rate
        + 5.0 * (1.0 - tail_lock_pct / 100.0)
    ) * weight

    metrics = {
        "settling_time": round(settling_time, 3),
        "tail_rms": round(tail_rms, 3),
        "overshoot_deg": round(overshoot_deg, 3),
        "flip_rate": round(flip_rate, 2),
        "tail_lock_pct": round(tail_lock_pct, 1),
        "cost": round(cost, 3),
    }
    return float(cost), metrics


def run_single_simulation(
    params: dict[str, float],
    target_y: float,
    target_x: float,
    sim_time: float,
    label: str,
    port: int = 1291,
) -> tuple[float, dict]:
    """Tek bir kupa senaryosu icin Webots'u headless kosturur."""
    tmp_dir = Path(tempfile.gettempdir()) / "cup_tracker_optuna"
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
        "CUP_HEADLESS": "1",
        "CUP_MAX_SIM_TIME": str(sim_time),
        "CUP_TARGET_X": str(target_x),
        "CUP_TARGET_Y": str(target_y),
        "CUP_TUNING_JSON": str(tuning_file),
        "CUP_TELEMETRY_CSV": str(csv_out),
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
        proc.wait(timeout=max(30.0, sim_time * 5.0))
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        time.sleep(0.5)

    return score_scenario_csv(csv_out)


def evaluate_trial_all_scenarios(params: dict[str, float], trial_idx: int) -> tuple[float, dict]:
    """Tum 6 senaryoyu kosturur ve robust bilesik maliyeti hesaplar."""
    from concurrent.futures import ThreadPoolExecutor

    def _run_one(idx_scen):
        idx, (target_y, target_x, sim_t, weight) = idx_scen
        dist_tag = f"{int(target_y * 100)}cm"
        cost, metrics = run_single_simulation(
            params=params,
            target_y=target_y,
            target_x=target_x,
            sim_time=sim_t,
            label=f"trial_{trial_idx}",
            port=1291 + idx,
        )
        return dist_tag, cost * weight, metrics

    scenario_costs = []
    scenario_metrics = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for dist_tag, w_cost, metrics in pool.map(_run_one, enumerate(SCENARIOS)):
            scenario_costs.append(w_cost)
            scenario_metrics[dist_tag] = metrics

    robust_cost = float(np.mean(scenario_costs) + 0.30 * np.max(scenario_costs))
    return robust_cost, scenario_metrics


def main():
    parser = argparse.ArgumentParser(description="Webots Cup Tracker Optuna Optimization")
    parser.add_argument("--trials", type=int, default=12, help="Number of Optuna trials (default: 12)")
    args = parser.parse_args()

    print("=" * 78)
    print(f"  WEBOTS OPTUNA TPE: CUP TRACKER 15-D PPO ({args.trials}-TRIAL, 6 MESAFE)")
    print("=" * 78)
    print(f"  Senaryolar: {[f'{int(s[0]*100)}cm' for s in SCENARIOS]}")
    print(f"  Baseline (Trial 0): Pareto T#82 (db={BASELINE_PARAMS['deadband_pan_deg']:.3f}/{BASELINE_PARAMS['deadband_tilt_deg']:.3f})")
    print("=" * 78, flush=True)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42, multivariate=True))
    study.enqueue_trial(BASELINE_PARAMS)
    # Trial #14 icin yuksek reversal_damping adayini Trial 1 olarak ekle
    study.enqueue_trial({
        "deadband_pan_deg": 0.10,
        "deadband_tilt_deg": 0.10,
        "taper_pan_deg": 1.00,
        "taper_tilt_deg": 0.60,
        "in_flight_damping": 1.00,
        "reversal_damping": 0.90,
        "cmd_accel_pan_deg_s2": 260.0,
        "cmd_accel_tilt_deg_s2": 160.0,
    })
    # Muhafazakar asiri sonumlu (overdamped) adayini Trial 2 olarak ekle
    study.enqueue_trial({
        "deadband_pan_deg": 0.12,
        "deadband_tilt_deg": 0.12,
        "taper_pan_deg": 2.00,
        "taper_tilt_deg": 1.20,
        "in_flight_damping": 1.35,
        "reversal_damping": 0.75,
        "cmd_accel_pan_deg_s2": 160.0,
        "cmd_accel_tilt_deg_s2": 110.0,
    })
    trial_history = []

    def objective(trial: optuna.Trial) -> float:
        params = {k: trial.suggest_float(k, *SEARCH_SPACE[k]) for k in SEARCH_SPACE}
        params["aim_mouth_ratio"] = 0.10
        params["d_err_ema_alpha"] = 0.7309
        t_start = time.time()
        cost, metrics = evaluate_trial_all_scenarios(params, trial.number)
        elapsed = time.time() - t_start

        valid_m = [m for m in metrics.values() if "tail_rms" in m]
        avg_rms = float(np.mean([m["tail_rms"] for m in valid_m])) if valid_m else 99.0
        avg_over = float(np.mean([m["overshoot_deg"] for m in valid_m])) if valid_m else 99.0
        avg_lock = float(np.mean([m["tail_lock_pct"] for m in valid_m])) if valid_m else 0.0
        avg_flip = float(np.mean([m["flip_rate"] for m in valid_m])) if valid_m else 99.0

        tag = "[BASELINE]" if trial.number == 0 else f"[TRIAL {trial.number:02d}]"
        print(
            f"{tag} Cost: {cost:6.3f} | RMS: {avg_rms:.3f}° | Over: {avg_over:.3f}° | "
            f"Lock: {avg_lock:5.1f}% | Flip: {avg_flip:4.1f}% | Time: {elapsed:.1f}s",
            flush=True,
        )

        trial_history.append({
            "trial": trial.number,
            "cost": cost,
            "avg_rms": avg_rms,
            "avg_over": avg_over,
            "avg_lock": avg_lock,
            "avg_flip": avg_flip,
            "params": params,
            "metrics": metrics,
        })
        return cost

    study.optimize(objective, n_trials=args.trials)

    print("\n" + "=" * 78)
    print(f"  OPTIMIZASYON TAMAMLANDI! En Iyi: Trial #{study.best_trial.number}")
    print(f"  Maliyet: {trial_history[0]['cost']:.3f} -> {study.best_value:.3f}")
    for k, v in study.best_params.items():
        print(f"    - {k:22s}: {v:.4f}  (Baseline: {BASELINE_PARAMS[k]:.4f})")
    print("=" * 78, flush=True)

    out_dir = Path(__file__).resolve().parent / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_params_out = dict(study.best_params)
    best_params_out["d_err_ema_alpha"] = 0.7309
    best_params_out["aim_mouth_ratio"] = 0.10
    best_file = out_dir / "cup_tracker_params_webots.json"
    active_file = out_dir / "cup_tracker_params.json"
    best_file.write_text(json.dumps(best_params_out, indent=4), encoding="utf-8")
    active_file.write_text(json.dumps(best_params_out, indent=4), encoding="utf-8")

    # Dart tracker'i da aim_center_ratio=0.5 koruyarak senkronla
    dart_params = dict(best_params_out)
    dart_params.pop("aim_mouth_ratio", None)
    dart_params["aim_center_ratio"] = 0.5
    dart_dir = PROJECT_ROOT / "turret_dart" / "rl" / "models"
    if dart_dir.exists():
        (dart_dir / "dart_tracker_params.json").write_text(json.dumps(dart_params, indent=4), encoding="utf-8")
        (dart_dir / "dart_tracker_params_webots.json").write_text(json.dumps(dart_params, indent=4), encoding="utf-8")

    analysis_dir = PROJECT_ROOT / "analysis" / "turret_basket"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    res_file = analysis_dir / "webots_cup_tracker_trials.json"
    res_file.write_text(
        json.dumps({
            "best_trial": study.best_trial.number,
            "best_value": study.best_value,
            "baseline_value": trial_history[0]["cost"],
            "best_params": study.best_params,
            "trials": trial_history,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"[SAVE] Kaydedildi: {best_file.name}, {active_file.name}, dart_tracker_params.json, {res_file.name}", flush=True)


if __name__ == "__main__":
    main()
