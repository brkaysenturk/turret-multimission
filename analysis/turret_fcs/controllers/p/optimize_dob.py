#!/usr/bin/env python3
"""
================================================================================
MODUL: DISTURBANCE OBSERVER (DOB) OPTUNA TPE OPTIMIZASYONU (SIM + WEBOTS)
================================================================================
Gecikme hizalamali (3-kare) ve yumusak hiz olu bolgeli Tip-1 Disturbance
Observer (DOB) katsayilarini (dob_gain, dob_tau_s, max_dob_speed_deg_s,
dob_deadband_low_deg_s, dob_deadband_high_deg_s) 2-eksenli (Pan + Tilt)
olcumlerle Optuna TPE ile optimize eder.

KULLANIM:
  python analysis/turret_fcs/controllers/p/optimize_dob.py --trials 300
  python analysis/turret_fcs/controllers/p/optimize_dob.py --webots --trials 24
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.turret_fcs.optuna_utils import recommended_startup_trials
from turret_fcs.config import CONFIG
from turret_fcs.dob import DisturbanceObserver
from turret_fcs.p_controller import PController

WEBOTS = r"C:\Program Files\Webots\msys64\mingw64\bin\webots.exe"
WORLD = ROOT / "webots" / "worlds" / "turret_fcs.wbt"
OUT_JSON = ROOT / "analysis" / "turret_fcs" / "controllers" / "p" / "dob_optuna_results.json"


def _axis_flip_rate(seq: list[float], thresh: float = 0.05) -> float:
    """Fiziksel motor esigi (0.05 deg) ustundeki gercek yon degisimi (%)."""
    arr = np.asarray(seq, dtype=np.float64)
    moves = arr[np.abs(arr) >= thresh]
    if moves.size < 3:
        return 0.0
    return float(np.mean(np.sign(moves[1:]) != np.sign(moves[:-1])) * 100.0)


def simulate_plant_scenario(
    params: dict,
    scenario: str,
    dob_enabled: bool = True,
    seed: int = 42,
    steps: int = 420,
) -> dict:
    """Gercek donanim tesis modeli (96ms 3-kare gecikme, 30ms ZOH, 1.61 deg merkezli backlash, 0.1 deg quant, 3.5px YOLO)."""
    rng = np.random.default_rng(seed)
    dt = 0.032
    delay_frames = CONFIG.control.dob_delay_frames
    alpha_zoh = 1.0 - math.exp(-dt / CONFIG.mount.servo_tau)
    backlash = CONFIG.actuator.backlash_deg
    half_bl = 0.5 * backlash
    q_step = CONFIG.actuator.servo_deadband_deg
    fx_val = CONFIG.optics.compute_fx(1280)
    fy_val = CONFIG.optics.compute_fy(720)

    p_ctrl = PController()
    dob = DisturbanceObserver(
        enabled=dob_enabled,
        gain=float(params["dob_gain"]),
        tau_s=float(params["dob_tau_s"]),
        max_speed_deg_s=float(params["max_dob_speed_deg_s"]),
        delay_frames=delay_frames,
        deadband_low_deg_s=float(params["dob_deadband_low_deg_s"]),
        deadband_high_deg_s=float(params["dob_deadband_high_deg_s"]),
    )

    sign = 1.0 if seed % 2 == 0 else -1.0
    cmd_pan = lag_pan = bl_pan = 0.0
    cmd_tilt = lag_tilt = bl_tilt = 0.0
    if scenario in ("near_lock_static", "corner_step"):
        cmd_pan = lag_pan = -sign * half_bl

    obs_q = [(0.0, 0.0)] * (delay_frames + 1)
    errs, cmds_p, cmds_t, active_static = [], [], [], 0
    max_over = 0.0

    for k in range(steps):
        t = k * dt
        if scenario == "near_lock_static":
            tgt_p, tgt_t = sign * 1.2, sign * 0.4
        elif scenario == "corner_step":
            tgt_p = sign * max(0.0, 16.0 - 1.4 * t) + 0.18 * math.sin(5.3 * t)
            tgt_t = sign * max(0.0, 5.5 - 0.65 * t) + 0.15 * math.sin(7.7 * t + 0.4)
        elif scenario == "static_step":
            tgt_p, tgt_t = 12.0, 5.0
        elif scenario == "slow_sine":
            tgt_p, tgt_t = 10.0 * math.sin(0.70 * t), 3.0 * math.sin(0.55 * t + 0.4)
        elif scenario == "zigzag":
            period = 3.2
            phase = (t % period) / period
            tri = 4.0 * phase if phase < 0.25 else (2.0 - 4.0 * phase if phase < 0.75 else -4.0 + 4.0 * phase)
            tgt_p, tgt_t = 11.0 * tri, 2.8 * math.sin(0.9 * t)
        else:
            tgt_p, tgt_t = 0.0, 0.0

        true_ep = tgt_p - bl_pan
        true_et = tgt_t - bl_tilt
        if scenario == "corner_step":
            max_over = max(max_over, max(0.0, -sign * true_ep))
        elif scenario == "static_step":
            max_over = max(max_over, max(0.0, -true_ep))

        obs_q.append((true_ep, true_et))
        del_ep, del_et = obs_q.pop(0)

        px = 640.0 + math.tan(math.radians(del_ep)) * fx_val + rng.normal(0.0, 3.5)
        py = 360.0 - math.tan(math.radians(del_et)) * fy_val + rng.normal(0.0, 3.5)

        ep_f, et_f = p_ctrl.compute_angles(px, py, 640.0, 360.0, fx_val, fy_val, dt=dt)
        up_p, ut_p = p_ctrl.compute_p(ep_f, et_f, dt=dt, record_history=False)
        dp, dt_c = dob.estimate(ep_f, et_f, dt)
        up = float(np.clip(up_p + dp, -p_ctrl.max_step_for(dt, "pan"), p_ctrl.max_step_for(dt, "pan")))
        ut = float(np.clip(ut_p + dt_c, -p_ctrl.max_step_for(dt, "tilt"), p_ctrl.max_step_for(dt, "tilt")))
        p_ctrl.record_applied(up, ut, dt=dt)
        dob.record_applied(up, ut, dt)

        cmd_pan = float(np.clip(cmd_pan + up, -75.0, 75.0))
        cmd_tilt = float(np.clip(cmd_tilt + ut, -25.0, 25.0))
        qp = round(cmd_pan / q_step) * q_step
        qt = round(cmd_tilt / q_step) * q_step
        lag_pan += alpha_zoh * (qp - lag_pan)
        lag_tilt += alpha_zoh * (qt - lag_tilt)

        if lag_pan - bl_pan > half_bl:
            bl_pan = lag_pan - half_bl
        elif lag_pan - bl_pan < -half_bl:
            bl_pan = lag_pan + half_bl
        if lag_tilt - bl_tilt > half_bl:
            bl_tilt = lag_tilt - half_bl
        elif lag_tilt - bl_tilt < -half_bl:
            bl_tilt = lag_tilt + half_bl

        if k >= 60:
            errs.append(math.hypot(true_ep, true_et))
            cmds_p.append(up)
            cmds_t.append(ut)
            if abs(up) >= 0.05 or abs(ut) >= 0.05:
                active_static += 1

    errs_arr = np.asarray(errs, dtype=float)
    flip_pct = 0.5 * (_axis_flip_rate(cmds_p, thresh=0.05) + _axis_flip_rate(cmds_t, thresh=0.05))
    return {
        "rms_deg": float(np.sqrt(np.mean(errs_arr ** 2))),
        "lock_pct": float(np.mean(errs_arr <= CONFIG.lock.gate_slow_deg) * 100.0),
        "flip_pct": flip_pct,
        "active_pct": float(active_static / max(1, len(errs_arr)) * 100.0),
        "overshoot_deg": float(max_over),
    }


def evaluate_sim_trial(params: dict, seeds=(11, 23, 42, 101)) -> tuple[float, dict]:
    scenarios = ("near_lock_static", "static_step", "corner_step", "slow_sine", "zigzag")
    agg = {}
    for sc in scenarios:
        runs = [simulate_plant_scenario(params, sc, dob_enabled=True, seed=s) for s in seeds]
        agg[sc] = {
            k: float(np.mean([r[k] for r in runs]))
            for k in ("rms_deg", "lock_pct", "flip_pct", "active_pct", "overshoot_deg")
        }

    # Sabit/kose hedefte minimum titresim + overshoot korumasi, hareketli hedefte guclu takip
    static_protection = (
        12.0 * agg["near_lock_static"]["flip_pct"]
        + 10.0 * agg["static_step"]["flip_pct"]
        + 10.0 * agg["corner_step"]["flip_pct"]
        + 3.0 * agg["corner_step"]["overshoot_deg"]
        + 0.8 * agg["corner_step"]["rms_deg"]
        + 0.8 * agg["static_step"]["rms_deg"]
        + 0.10 * agg["near_lock_static"]["active_pct"]
    )
    moving_flip_pen = (
        2.5 * max(0.0, agg["slow_sine"]["flip_pct"] - 1.5)
        + 2.5 * max(0.0, agg["zigzag"]["flip_pct"] - 2.0)
    )
    moving_tracking = (
        1.6 * agg["slow_sine"]["rms_deg"]
        + 1.4 * agg["zigzag"]["rms_deg"]
        - 0.05 * (agg["slow_sine"]["lock_pct"] + agg["zigzag"]["lock_pct"])
    )
    cost = float(moving_tracking + moving_flip_pen + static_protection)
    return cost, agg


def run_sim_optimization(n_trials: int = 300):
    print("=" * 72, flush=True)
    print(f"GECIKME HIZALAMALI DOB 2-EKSENLI OPTUNA TPE OPTIMIZASYONU ({n_trials} DENEME)", flush=True)
    print("Senaryolar: near_lock_static, static_step, corner_step, slow_sine, zigzag", flush=True)
    print("=" * 72, flush=True)

    # Referans: DOB Kapali (Saf P)
    p_only = {}
    for sc in ("near_lock_static", "static_step", "corner_step", "slow_sine", "zigzag"):
        runs = [
            simulate_plant_scenario(
                {
                    "dob_gain": 0.0,
                    "dob_tau_s": 0.25,
                    "max_dob_speed_deg_s": 15.0,
                    "dob_deadband_low_deg_s": 2.5,
                    "dob_deadband_high_deg_s": 6.0,
                },
                sc,
                dob_enabled=False,
                seed=s,
            )
            for s in (11, 23, 42, 101)
        ]
        p_only[sc] = {
            k: float(np.mean([r[k] for r in runs]))
            for k in ("rms_deg", "lock_pct", "flip_pct", "overshoot_deg")
        }

    baseline_resolved = {
        "dob_gain": float(CONFIG.control.dob_gain),
        "dob_tau_s": float(CONFIG.control.dob_tau_s),
        "max_dob_speed_deg_s": float(CONFIG.control.max_dob_speed_deg_s),
        "dob_deadband_low_deg_s": float(CONFIG.control.dob_deadband_low_deg_s),
        "dob_deadband_high_deg_s": float(CONFIG.control.dob_deadband_high_deg_s),
    }
    baseline_dob_cost, baseline_dob_metrics = evaluate_sim_trial(baseline_resolved)
    print(
        f"[MEVCUT CONFIG DOB #0] cost={baseline_dob_cost:.3f} | "
        f"gain={baseline_resolved['dob_gain']:.4f} | tau={baseline_resolved['dob_tau_s']:.4f} | "
        f"max_spd={baseline_resolved['max_dob_speed_deg_s']:.2f}",
        flush=True,
    )

    n_startup = recommended_startup_trials(5, n_trials)
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=n_startup, multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial({
        "dob_deadband_low_deg_s": float(CONFIG.control.dob_deadband_low_deg_s),
        "dob_deadband_span_deg_s": max(
            1.5, float(CONFIG.control.dob_deadband_high_deg_s - CONFIG.control.dob_deadband_low_deg_s)
        ),
        "dob_gain": float(CONFIG.control.dob_gain),
        "dob_tau_s": float(CONFIG.control.dob_tau_s),
        "max_dob_speed_deg_s": float(CONFIG.control.max_dob_speed_deg_s),
    })

    def objective(trial: optuna.Trial) -> float:
        db_low = trial.suggest_float("dob_deadband_low_deg_s", 1.2, 6.0)
        db_span = trial.suggest_float("dob_deadband_span_deg_s", 1.5, 8.0)
        params = {
            "dob_gain": trial.suggest_float("dob_gain", 0.15, 0.85),
            "dob_tau_s": trial.suggest_float("dob_tau_s", 0.08, 0.40),
            "max_dob_speed_deg_s": trial.suggest_float("max_dob_speed_deg_s", 8.0, 28.0),
            "dob_deadband_low_deg_s": db_low,
            "dob_deadband_high_deg_s": db_low + db_span,
        }
        cost, metrics = evaluate_sim_trial(params)
        trial.set_user_attr("metrics", metrics)
        trial.set_user_attr("resolved_params", params)
        return cost

    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials)
    elapsed = time.perf_counter() - t0

    best = study.best_trial
    best_params = best.user_attrs["resolved_params"]
    best_metrics = best.user_attrs["metrics"]

    print(
        f"\n[OK] {n_trials} deneme {elapsed:.1f} s icinde tamamlandi! "
        f"En iyi Trial #{best.number + 1} (Cost={baseline_dob_cost:.3f} -> {best.value:.3f})",
        flush=True,
    )
    for k, v in best_params.items():
        print(f"    {k:26s} = {v:.4f}", flush=True)
    print("\n--- KARSILASTIRMA: SAF P (DOB=OFF) vs OPTUNA DOB (2-eksenli) ---", flush=True)
    for sc in ("near_lock_static", "static_step", "corner_step", "slow_sine", "zigzag"):
        po = p_only[sc]
        dm = best_metrics[sc]
        print(
            f"  {sc:17s} | P: RMS={po['rms_deg']:4.2f} Lock={po['lock_pct']:5.1f}% Flip={po['flip_pct']:4.1f}%  "
            f"->  P+DOB: RMS={dm['rms_deg']:4.2f} Lock={dm['lock_pct']:5.1f}% Flip={dm['flip_pct']:4.1f}%",
            flush=True,
        )

    payload = {
        "mode": "high_fidelity_plant_sim_2axis",
        "n_trials": n_trials,
        "baseline_dob_cost": float(baseline_dob_cost),
        "baseline_dob_metrics": baseline_dob_metrics,
        "best_trial": best.number + 1,
        "best_cost": float(best.value),
        "best_params": {k: round(float(v), 4) for k, v in best_params.items()},
        "p_only_baseline": p_only,
        "best_metrics": best_metrics,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[+] Sonuclar kaydedildi: {OUT_JSON}")
    return payload


def run_webots_subscenario(params: dict, profile: int, trial_label: str, sim_time_sec: float = 11.0, port: int = 1236) -> dict | None:
    tmp_dir = Path(tempfile.gettempdir()) / "webots_dob_optuna"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tuning_file = tmp_dir / f"tune_{trial_label}_p{profile}.json"
    csv_out = tmp_dir / f"tlm_{trial_label}_p{profile}.csv"
    if csv_out.exists():
        csv_out.unlink()

    payload = {
        "label": f"{trial_label}_p{profile}",
        "dob_enabled": 1.0,
        "dob_gain": float(params["dob_gain"]),
        "dob_tau_s": float(params["dob_tau_s"]),
        "max_dob_speed_deg_s": float(params["max_dob_speed_deg_s"]),
    }
    tuning_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["PATH"] = r"C:\Program Files\Webots\msys64\mingw64\bin;" + env.get("PATH", "")
    env.update(
        PYTHONUTF8="1",
        WEBOTS_CONTROL_MODE="P",
        WEBOTS_BALLOON_PROFILE=str(profile),
        WEBOTS_TUNING_JSON=str(tuning_file),
        WEBOTS_TELEMETRY_PATH=str(csv_out),
        WEBOTS_HEADLESS="1",
        WEBOTS_MAX_SIM_TIME=str(sim_time_sec),
        WEBOTS_IGNORE_PROFILE_LIMITS="1",
    )

    proc = subprocess.Popen(
        [WEBOTS, f"--port={port}", "--batch", "--minimize", "--mode=fast", "--stdout", "--stderr", str(WORLD)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        proc.wait(timeout=28)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)

    time.sleep(1.5)
    if not csv_out.exists() or csv_out.stat().st_size < 1000:
        return None

    with open(csv_out, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("target_detected") == "1"]
    if len(rows) < 40:
        return None

    err_p = np.array([float(r["angular_err_pan"]) for r in rows])
    cmd_p = np.array([float(r.get("cmd_pan_deg") or 0.0) for r in rows])
    cmd_t = np.array([float(r.get("cmd_tilt_deg") or 0.0) for r in rows])
    is_locked = np.array([1 if r["is_locked"] == "1" else 0 for r in rows])
    flip_rate = 0.5 * (
        _axis_flip_rate(np.diff(cmd_p).tolist(), thresh=0.05)
        + _axis_flip_rate(np.diff(cmd_t).tolist(), thresh=0.05)
    )

    return {
        "rms_pan": float(np.sqrt(np.mean(err_p ** 2))),
        "mae_pan": float(np.mean(np.abs(err_p))),
        "lock_pct": float(np.mean(is_locked) * 100.0),
        "flip_rate": flip_rate,
    }


def main():
    parser = argparse.ArgumentParser(description="DOB Optuna TPE Optimizasyonu")
    parser.add_argument("--webots", action="store_true", help="Webots uzerinde calistir")
    parser.add_argument("--trials", type=int, default=300, help="Optuna deneme sayisi")
    args = parser.parse_args()

    if not args.webots:
        run_sim_optimization(n_trials=args.trials)
        return

    print("Webots modu baslatiliyor...", flush=True)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    for i in range(args.trials):
        trial = study.ask()
        params = {
            "dob_gain": trial.suggest_float("dob_gain", 0.20, 0.85),
            "dob_tau_s": trial.suggest_float("dob_tau_s", 0.10, 0.35),
            "max_dob_speed_deg_s": trial.suggest_float("max_dob_speed_deg_s", 10.0, 26.0),
        }
        p2 = run_webots_subscenario(params, 2, f"t{i:03d}")
        p5 = run_webots_subscenario(params, 5, f"t{i:03d}")
        if p2 is None or p5 is None:
            cost = 999.0
        else:
            cost = (
                p2["rms_pan"] + 0.5 * p2["mae_pan"] - 0.015 * p2["lock_pct"] + max(0.0, p2["flip_rate"] - 1.5) * 0.6
                + 0.7 * (p5["rms_pan"] + 0.5 * p5["mae_pan"] - 0.015 * p5["lock_pct"] + max(0.0, p5["flip_rate"] - 2.0) * 0.6)
            )
        study.tell(trial, cost)
        print(f"  [Webots Trial {i+1}/{args.trials}] cost={cost:.3f} params={params}", flush=True)


if __name__ == "__main__":
    main()
