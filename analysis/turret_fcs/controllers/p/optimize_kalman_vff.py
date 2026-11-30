#!/usr/bin/env python3
"""
================================================================================
MODUL: KALMAN VELOCITY FEEDFORWARD (VFF) BAYESYEN ON TARAMASI (OPTUNA TPE)
================================================================================
Uretim `FCSManager(control_mode="P")` + `VelocityFeedforward` hattini gercek
donanim tesis dinamikleri (96 ms 3-kare kamera gecikmesi, 30 ms ZOH servo lag,
1.61 deg merkezli disli boslugu, 0.10 deg kuantalama, 3.5 px YOLO gurultusu)
altinda 6 senaryoda tarar ve izole presweep JSON dosyasi uretir.

Kanonik 4D Arama Uzayi (SSOT: analysis/optuna_registry.py):
  - vff_gain
  - vff_deadband_low_deg_s
  - vff_deadband_span_deg_s  (high = low + span)
  - vff_max_speed_deg_s
================================================================================
"""

from __future__ import annotations

import argparse
from collections import deque
import math
import sys
import time
from pathlib import Path

import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.optuna_registry import extract_top_k_distinct, get_study_spec, save_presweep_result
from analysis.turret_fcs.optuna_utils import recommended_startup_trials
from turret_fcs.config import CONFIG
from turret_fcs.fcs_manager import FCSManager


def _apply_backlash(cmd_deg: float, prev_out: float, bl: float) -> float:
    if bl <= 0.0:
        return cmd_deg
    half_bl = 0.5 * bl
    if cmd_deg - prev_out > half_bl:
        return cmd_deg - half_bl
    if cmd_deg - prev_out < -half_bl:
        return cmd_deg + half_bl
    return prev_out


def _sign_flip_rate(arr: np.ndarray, thresh: float = 0.05) -> float:
    a = np.asarray(arr, dtype=np.float32)
    moves = a[np.abs(a) >= thresh]
    if moves.size < 3:
        return 0.0
    return float(np.mean(np.sign(moves[1:]) != np.sign(moves[:-1])) * 100.0)


def _simulate_vff_scenario(
    params: dict[str, float],
    scenario: str,
    seed: int = 42,
    steps: int = 210,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    dt = 0.032
    delay_frames = 3
    bl = CONFIG.actuator.backlash_deg
    q_step = CONFIG.actuator.servo_deadband_deg
    alpha_zoh = 1.0 - math.exp(-dt / CONFIG.mount.servo_tau)
    alpha_ode = 1.0 - math.exp(-dt / 0.015)
    max_ode_pan = CONFIG.actuator.max_step_pan_deg * (dt / CONFIG.rl.nominal_dt_s)
    max_ode_tilt = CONFIG.actuator.max_step_tilt_deg * (dt / CONFIG.rl.nominal_dt_s)
    w, h = float(CONFIG.optics.default_width), float(CONFIG.optics.default_height)
    cx, cy = w / 2.0, h / 2.0
    fx = CONFIG.optics.compute_fx(int(w))
    fy = CONFIG.optics.compute_fy(int(h))

    fcs = FCSManager(control_mode="P", patrol_enabled=False)
    fcs.vff.enabled = True
    fcs.vff.gain = float(params["vff_gain"])
    fcs.vff.deadband_low_deg_s = float(params["vff_deadband_low_deg_s"])
    fcs.vff.deadband_high_deg_s = float(params["vff_deadband_low_deg_s"] + params["vff_deadband_span_deg_s"])
    fcs.vff.max_speed_deg_s = float(params["vff_max_speed_deg_s"])

    dist_m = 2.0
    dist_cm = int(dist_m * 100)
    bw = 2.0 * fx * (CONFIG.lock.target_radius_m / dist_m)
    bh = 2.0 * fy * (CONFIG.lock.target_radius_m / dist_m)

    cmd_p = cmd_t = lag_p = lag_t = out_p = out_t = ode_p = ode_t = 0.0
    sign = 1.0 if seed % 2 == 0 else -1.0
    if scenario in ("near_lock_static", "corner_step"):
        cmd_p = -sign * (0.5 * bl)
        lag_p = cmd_p

    obs_q: deque[tuple[float, float, float, float]] = deque(maxlen=delay_frames + 1)
    errs, cmds_p, cmds_t, locks = [], [], [], 0
    vff_speeds = []
    max_overshoot = 0.0

    for k in range(steps):
        t = k * dt
        if scenario == "static_guard":
            tgt_p, tgt_t = 0.0, 0.0
        elif scenario == "near_lock_static":
            tgt_p, tgt_t = sign * 1.2, sign * 0.4
        elif scenario == "corner_step":
            tgt_p = sign * max(0.0, 15.0 - 1.4 * t) + 0.16 * math.sin(5.3 * t)
            tgt_t = sign * max(0.0, 5.0 - 0.65 * t) + 0.14 * math.sin(7.7 * t + 0.4)
        elif scenario == "slow_sine":
            tgt_p, tgt_t = 10.0 * math.sin(0.70 * t), 3.0 * math.sin(0.55 * t + 0.4)
        elif scenario == "figure8":
            tgt_p, tgt_t = 11.0 * math.sin(0.60 * t), 3.5 * math.sin(1.20 * t)
        elif scenario == "zigzag":
            period = 3.2
            phase = (t % period) / period
            tri = 4.0 * phase if phase < 0.25 else (2.0 - 4.0 * phase if phase < 0.75 else -4.0 + 4.0 * phase)
            tgt_p, tgt_t = 11.0 * tri, 2.8 * math.sin(0.9 * t)
        else:
            tgt_p, tgt_t = 0.0, 0.0

        true_ep, true_et = tgt_p - ode_p, tgt_t - ode_t
        if scenario == "corner_step":
            max_overshoot = max(max_overshoot, max(0.0, -sign * true_ep))

        px = cx + math.tan(math.radians(true_ep)) * fx + float(rng.normal(0.0, 3.5))
        py = cy - math.tan(math.radians(true_et)) * fy + float(rng.normal(0.0, 3.5))
        obs_q.append((px, py, ode_p, ode_t))
        while len(obs_q) < delay_frames + 1:
            obs_q.append((px, py, ode_p, ode_t))

        d_px, d_py, d_out_p, d_out_t = obs_q[0]
        fcs.sync_turret_pose(d_out_p, d_out_t)
        box = (d_px - 0.5 * bw, d_py - 0.5 * bh, d_px + 0.5 * bw, d_py + 0.5 * bh)
        dp, dt_cmd = fcs.update(
            box,
            cx,
            cy,
            fx,
            fy,
            dt,
            is_firing=False,
            dist_cm=dist_cm,
            slew_factor=0.0,
            fire_phase=None,
        )

        cmd_p = float(np.clip(cmd_p + dp, -75.0, 75.0))
        cmd_t = float(np.clip(cmd_t + dt_cmd, -25.0, 25.0))
        qp, qt = round(cmd_p / q_step) * q_step, round(cmd_t / q_step) * q_step
        lag_p += alpha_zoh * (qp - lag_p)
        lag_t += alpha_zoh * (qt - lag_t)
        out_p = _apply_backlash(lag_p, out_p, bl)
        out_t = _apply_backlash(lag_t, out_t, bl)
        ode_p += float(np.clip(alpha_ode * (out_p - ode_p), -max_ode_pan, max_ode_pan))
        ode_t += float(np.clip(alpha_ode * (out_t - ode_t), -max_ode_tilt, max_ode_tilt))

        if k >= 40:
            err_deg = math.hypot(true_ep, true_et)
            errs.append(err_deg)
            cmds_p.append(dp)
            cmds_t.append(dt_cmd)
            vff_speeds.append(math.hypot(fcs.vff.last_vff_pan_deg_s, fcs.vff.last_vff_tilt_deg_s))
            if err_deg <= CONFIG.lock.gate_slow_deg:
                locks += 1

    arr_p = np.asarray(cmds_p, dtype=np.float64)
    arr_t = np.asarray(cmds_t, dtype=np.float64)
    flip_pct = 0.5 * (_sign_flip_rate(arr_p, thresh=0.05) + _sign_flip_rate(arr_t, thresh=0.05))
    jerk_p = float(np.mean(np.abs(np.diff(arr_p)))) if arr_p.size >= 2 else 0.0
    jerk_t = float(np.mean(np.abs(np.diff(arr_t)))) if arr_t.size >= 2 else 0.0
    return {
        "rms_deg": float(math.sqrt(float(np.mean(np.square(errs))))),
        "lock_pct": 100.0 * locks / max(1, len(errs)),
        "flip_pct": flip_pct,
        "jerk_deg": 0.5 * (jerk_p + jerk_t),
        "overshoot_deg": float(max_overshoot),
        "vff_rms_deg_s": float(math.sqrt(float(np.mean(np.square(vff_speeds))))) if vff_speeds else 0.0,
    }


def evaluate_vff_params(params: dict[str, float]) -> dict[str, float]:
    seeds = (11, 23)
    moving = ("corner_step", "slow_sine", "figure8", "zigzag")
    sc_summary = {}
    sc_costs = []
    for sc in moving:
        runs = [_simulate_vff_scenario(params, sc, seed=s) for s in seeds]
        agg = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        sc_summary[sc] = agg
        c = (
            15.0 * agg["rms_deg"]
            + 18.0 * agg["overshoot_deg"]
            + 1.6 * agg["flip_pct"]
            + 22.0 * agg["jerk_deg"]
            - 1.3 * agg["lock_pct"]
        )
        sc_costs.append(c)

    st_runs = [_simulate_vff_scenario(params, s_name, seed=s) for s_name in ("static_guard", "near_lock_static") for s in seeds]
    static_flip_pct = float(np.mean([r["flip_pct"] for r in st_runs]))
    static_vff_rms = float(np.mean([r["vff_rms_deg_s"] for r in st_runs]))

    robust_cost = float(np.mean(sc_costs) + 0.30 * np.max(sc_costs))
    total_cost = float(robust_cost + 10.0 * static_flip_pct + 2.0 * static_vff_rms)
    return {
        "cost": total_cost,
        "robust_cost": robust_cost,
        "moving_rms_deg": float(np.mean([sc_summary[s]["rms_deg"] for s in moving])),
        "moving_lock_pct": float(np.mean([sc_summary[s]["lock_pct"] for s in moving])),
        "moving_flip_pct": float(np.mean([sc_summary[s]["flip_pct"] for s in moving])),
        "corner_overshoot_deg": sc_summary["corner_step"]["overshoot_deg"],
        "static_flip_pct": static_flip_pct,
        "static_vff_rms_deg_s": static_vff_rms,
    }


def run_vff_presweep(n_trials: int | None = None, out_path: Path | None = None) -> dict:
    spec = get_study_spec("fcs_vff")
    space = spec.search_space
    if n_trials is None:
        n_trials = spec.default_presweep_trials

    print("=" * 74, flush=True)
    print(f"  TURRET FCS // KALMAN VFF 4D OPTUNA TPE ON TARAMA ({n_trials} DENEME)", flush=True)
    print("=" * 74, flush=True)

    baseline = {
        "vff_gain": float(CONFIG.control.vff_gain),
        "vff_deadband_low_deg_s": float(CONFIG.control.vff_deadband_low_deg_s),
        "vff_deadband_span_deg_s": float(
            CONFIG.control.vff_deadband_high_deg_s - CONFIG.control.vff_deadband_low_deg_s
        ),
        "vff_max_speed_deg_s": float(CONFIG.control.max_vff_speed_deg_s),
    }

    base_eval = evaluate_vff_params(baseline)
    print(
        f"[BASLANGIC] cost={base_eval['cost']:.3f} | mov_rms={base_eval['moving_rms_deg']:.2f} deg | "
        f"mov_lock=%{base_eval['moving_lock_pct']:.1f} | static_flip=%{base_eval['static_flip_pct']:.2f}",
        flush=True,
    )

    def objective(trial: optuna.Trial) -> float:
        p = {k: trial.suggest_float(k, *space[k]) for k in space}
        return evaluate_vff_params(p)["cost"]

    n_startup = recommended_startup_trials(len(space), n_trials)
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=n_startup, multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(baseline)

    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    elapsed = time.time() - t0

    best_p = dict(study.best_params)
    best_eval = evaluate_vff_params(best_p)
    resolved_best = dict(best_p)
    resolved_best["vff_deadband_high_deg_s"] = best_p["vff_deadband_low_deg_s"] + best_p["vff_deadband_span_deg_s"]

    print("\n" + "=" * 74, flush=True)
    print(f"  EN IYI KALMAN VFF ON TARAMA (Trial #{study.best_trial.number}, {elapsed:.1f}s)", flush=True)
    print("=" * 74, flush=True)
    for k, v in best_p.items():
        print(f"    - {k:24s}: {v:.4f} (eski: {baseline[k]:.4f})", flush=True)
    print("-" * 74, flush=True)
    print(f"    - Cost        : {base_eval['cost']:.3f} -> {best_eval['cost']:.3f}", flush=True)
    print(f"    - Moving RMS  : {base_eval['moving_rms_deg']:.2f} -> {best_eval['moving_rms_deg']:.2f} deg", flush=True)
    print(f"    - Moving Lock : %{base_eval['moving_lock_pct']:.1f} -> %{best_eval['moving_lock_pct']:.1f}", flush=True)
    print(f"    - Static Flip : %{base_eval['static_flip_pct']:.2f} -> %{best_eval['static_flip_pct']:.2f}", flush=True)
    print("=" * 74, flush=True)

    saved_path = save_presweep_result(
        "fcs_vff",
        n_trials=n_trials,
        best_trial_number=study.best_trial.number,
        baseline_cost=float(base_eval["cost"]),
        best_cost=float(best_eval["cost"]),
        baseline_params=baseline,
        best_params=best_p,
        top_k_params=extract_top_k_distinct(study, space, k=6, min_norm_dist=0.18),
        metrics_comparison={"baseline": base_eval, "optimized": best_eval},
        extra={"resolved_best_params": resolved_best},
        out_path=out_path,
    )
    print(f"[+] Kaydedildi: {saved_path}", flush=True)
    return {"best_trial": study.best_trial.number, "best_params": best_p, "out_path": str(saved_path)}


def main() -> None:
    spec = get_study_spec("fcs_vff")
    parser = argparse.ArgumentParser(description="Kalman VFF 4D Optuna TPE On Tarama")
    parser.add_argument("trials_pos", nargs="?", type=int, default=None, help="Deneme sayisi (konumsal)")
    parser.add_argument("--trials", type=int, default=spec.default_presweep_trials, help="Optuna deneme sayisi")
    parser.add_argument("--out", type=Path, default=None, help="Ozel presweep JSON cikti yolu")
    args = parser.parse_args()
    n_trials = args.trials_pos if args.trials_pos is not None else args.trials
    run_vff_presweep(n_trials=n_trials, out_path=args.out)


if __name__ == "__main__":
    main()
