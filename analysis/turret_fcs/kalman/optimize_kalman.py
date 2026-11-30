#!/usr/bin/env python3
"""
================================================================================
MODUL: KALMAN FILTRESI COK-DEGISKENLI BAYESYEN ON TARAMASI (OPTUNA TPE)
================================================================================
Hem sentetik kapali-cevrim yer-gercegi yorungelerinde (3-kare kamera gecikmesi,
30 ms ZOH servo lag, 1.61 deg merkezli disli boslugu, 0.10 deg kuantalama,
3.5 px YOLO gurultusu + tekil >120 px sicrama testi) hem de mevcutsa gercek
saha telemetri kaydinda Sabit Hizli (CV) Kalman + ego gozlemcisi parametrelerini
Optuna TPE ile tarar ve izole presweep JSON dosyasi uretir.

Kanonik 5D Arama Uzayi (SSOT: analysis/optuna_registry.py):
  - sigma_a       : Surec ivme gurultusu (px/s^2)
  - r_var         : Olcum gurultusu varyansi (px^2)
  - deadband_low  : Alt hiz olu bolgesi (px/s)
  - deadband_span : Ust hiz olu bolgesi genisligi (deadband_high = low + span)
  - ego_tau_s     : Ego-hareket servo zaman sabiti (s)
================================================================================
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.optuna_registry import extract_top_k_distinct, get_study_spec, save_presweep_result
from analysis.turret_fcs.optuna_utils import recommended_startup_trials
from turret_fcs.config import CONFIG
from turret_fcs.kalman_filter import KalmanFilter, ServoMotionEstimator, rotated_pixel_shift
from turret_fcs.p_controller import PController


def _apply_backlash(cmd_deg: float, prev_out: float, bl: float) -> float:
    if bl <= 0.0:
        return cmd_deg
    half_bl = 0.5 * bl
    if cmd_deg - prev_out > half_bl:
        return cmd_deg - half_bl
    if cmd_deg - prev_out < -half_bl:
        return cmd_deg + half_bl
    return prev_out


def load_telemetry_frames(csv_path: Path) -> list[dict[str, float]]:
    if not csv_path.exists():
        return []
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    frames = []
    for r in rows:
        if r.get("target_detected") == "1":
            frames.append(
                {
                    "cx": float(r["box_cx"]),
                    "cy": float(r["box_cy"]),
                    "dt": max(0.010, min(0.100, float(r["dt"]))),
                    "cmd_pan": float(r["cmd_pan"]),
                    "cmd_tilt": float(r["cmd_tilt"]),
                }
            )
    return frames


def _target_angles_deg(scenario: str, t: float) -> tuple[float, float]:
    if scenario == "static_guard":
        return 0.0, 0.0
    if scenario == "corner_step":
        return max(0.0, 14.0 - 1.5 * t), max(0.0, 4.5 - 0.6 * t)
    if scenario == "slow_sine":
        return 10.0 * math.sin(0.70 * t), 3.0 * math.sin(0.55 * t + 0.4)
    if scenario == "figure8":
        return 11.0 * math.sin(0.60 * t), 3.5 * math.sin(1.20 * t)
    if scenario == "zigzag":
        period = 3.2
        phase = (t % period) / period
        tri = 4.0 * phase if phase < 0.25 else (2.0 - 4.0 * phase if phase < 0.75 else -4.0 + 4.0 * phase)
        return 11.0 * tri, 2.8 * math.sin(0.9 * t)
    if scenario == "outlier_spike":
        return 9.0 * math.sin(0.65 * t), 2.5 * math.sin(0.80 * t)
    return 0.0, 0.0


def _simulate_synthetic_kalman(
    params: dict[str, float],
    scenario: str,
    seed: int = 42,
    steps: int = 220,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    dt = 0.032
    delay_frames = CONFIG.control.ego_delay_frames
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

    deadband_low = float(params["deadband_low"])
    deadband_high = deadband_low + float(params["deadband_span"])
    kf = KalmanFilter(
        sigma_a=float(params["sigma_a"]),
        r_var=float(params["r_var"]),
        deadband_low=deadband_low,
        deadband_high=deadband_high,
    )
    ego_model = ServoMotionEstimator(delay_frames=delay_frames)
    p_ctrl = PController()

    cmd_p = cmd_t = lag_p = lag_t = out_p = out_t = ode_p = ode_t = 0.0
    obs_q: deque[tuple[float, float, float, float, float]] = deque(maxlen=delay_frames + 1)
    ego_tau = float(params["ego_tau_s"])

    vel_errs, sign_mismatches, innovs = [], [], []
    est_vps, est_vts = [], []
    static_speeds = []

    for k in range(steps):
        t = k * dt
        tgt_p, tgt_t = _target_angles_deg(scenario, t)
        dt_fd = 0.01
        tgt_p_plus, tgt_t_plus = _target_angles_deg(scenario, t + dt_fd)
        tgt_p_minus, tgt_t_minus = _target_angles_deg(scenario, t - dt_fd)
        true_vp = (tgt_p_plus - tgt_p_minus) / (2.0 * dt_fd)
        true_vt = (tgt_t_plus - tgt_t_minus) / (2.0 * dt_fd)

        true_ep = tgt_p - ode_p
        true_et = tgt_t - ode_t
        px = cx + math.tan(math.radians(true_ep)) * fx + float(rng.normal(0.0, 3.5))
        py = cy - math.tan(math.radians(true_et)) * fy + float(rng.normal(0.0, 3.5))
        is_outlier = scenario == "outlier_spike" and (k in (70, 130, 175))
        if is_outlier:
            px += 165.0
            py -= 130.0

        obs_q.append((px, py, true_vp, true_vt, 1.0 if is_outlier else 0.0))
        while len(obs_q) < delay_frames + 1:
            obs_q.append((px, py, true_vp, true_vt, 0.0))

        d_px, d_py, d_vp, d_vt, d_out = obs_q[0]

        point = np.zeros(2, dtype=float)
        if kf.initialized:
            point = np.array([kf.x[0, 0] - cx, kf.x[1, 0] - cy], dtype=float)
        step_ego, _, var = ego_model.advance(dt, fx, fy, tau=ego_tau)
        shift = rotated_pixel_shift(point, step_ego[0], step_ego[1], fx, fy)

        _, _, kvx, kvy = kf.update(
            (d_px, d_py),
            dt=dt,
            ego_dx=float(shift[0]),
            ego_dy=float(shift[1]),
            ego_var_x=float(var[0]),
            ego_var_y=float(var[1]),
        )

        est_vp = math.degrees(kvx / fx)
        est_vt = math.degrees(-kvy / fy)

        if k >= 25:
            if d_out < 0.5 and kf.measurement_status == "accepted":
                innovs.append(float(kf.last_residual))
            if scenario == "static_guard":
                static_speeds.append(math.hypot(est_vp, est_vt))
            else:
                vel_errs.append(math.hypot(est_vp - d_vp, est_vt - d_vt))
                if abs(d_vp) > 3.0 and abs(est_vp) > 0.5:
                    sign_mismatches.append(1.0 if (est_vp * d_vp < 0.0) else 0.0)
                if abs(d_vt) > 2.0 and abs(est_vt) > 0.5:
                    sign_mismatches.append(1.0 if (est_vt * d_vt < 0.0) else 0.0)
            est_vps.append(est_vp)
            est_vts.append(est_vt)

        # Kapali cevrimde gercek P kontrolcuyle tareti sur
        pan_deg, tilt_deg = p_ctrl.compute_angles(d_px, d_py, cx, cy, fx, fy, dt=dt)
        dp, dt_cmd = p_ctrl.compute_p(pan_deg, tilt_deg, dt=dt, record_history=False)
        new_p = float(np.clip(cmd_p + dp, -75.0, 75.0))
        new_t = float(np.clip(cmd_t + dt_cmd, -25.0, 25.0))
        app_p, app_t = new_p - cmd_p, new_t - cmd_t
        cmd_p, cmd_t = new_p, new_t
        p_ctrl.record_applied(app_p, app_t, dt=dt)
        ego_model.command(app_p, app_t)

        qp, qt = round(cmd_p / q_step) * q_step, round(cmd_t / q_step) * q_step
        lag_p += alpha_zoh * (qp - lag_p)
        lag_t += alpha_zoh * (qt - lag_t)
        out_p = _apply_backlash(lag_p, out_p, bl)
        out_t = _apply_backlash(lag_t, out_t, bl)
        ode_p += float(np.clip(alpha_ode * (out_p - ode_p), -max_ode_pan, max_ode_pan))
        ode_t += float(np.clip(alpha_ode * (out_t - ode_t), -max_ode_tilt, max_ode_tilt))

    if scenario == "static_guard":
        sp = np.asarray(static_speeds, dtype=float)
        return {
            "static_leak_deg_s": float(np.sqrt(np.mean(sp**2))) if sp.size else 0.0,
            "static_nonzero_pct": float(np.mean(sp > 0.05) * 100.0) if sp.size else 0.0,
            "pos_innov_rmse_px": float(np.sqrt(np.mean(np.square(innovs)))) if innovs else 0.0,
        }

    vp_arr = np.asarray(est_vps, dtype=float)
    vt_arr = np.asarray(est_vts, dtype=float)
    jitter = (
        0.5 * (float(np.mean(np.abs(np.diff(vp_arr)))) + float(np.mean(np.abs(np.diff(vt_arr)))))
        if vp_arr.size >= 3
        else 0.0
    )
    return {
        "vel_rmse_deg_s": float(np.sqrt(np.mean(np.square(vel_errs)))) if vel_errs else 0.0,
        "sign_mismatch_pct": float(np.mean(sign_mismatches) * 100.0) if sign_mismatches else 0.0,
        "pos_innov_rmse_px": float(np.sqrt(np.mean(np.square(innovs)))) if innovs else 0.0,
        "vel_jitter_deg_s": jitter,
    }


def evaluate_kalman_replay(frames: list[dict[str, float]], params: dict[str, float]) -> dict[str, float]:
    """Gercek saha telemetri kaydi uzerinde Kalman filtre performansi (varsa)."""
    if not frames:
        return {"pos_rmse": 0.0, "jitter": 0.0, "max_jump": 0.0, "zero_ratio": 0.0}

    deadband_low = float(params["deadband_low"])
    deadband_high = deadband_low + float(params["deadband_span"])
    kf = KalmanFilter(
        sigma_a=float(params["sigma_a"]),
        r_var=float(params["r_var"]),
        deadband_low=deadband_low,
        deadband_high=deadband_high,
    )
    ego_model = ServoMotionEstimator(delay_frames=CONFIG.control.ego_delay_frames)
    fx = CONFIG.optics.compute_fx(CONFIG.optics.default_width)
    fy = CONFIG.optics.compute_fy(CONFIG.optics.default_height)
    cx0 = CONFIG.optics.default_width / 2.0
    cy0 = CONFIG.optics.default_height / 2.0
    ego_tau_s = float(params["ego_tau_s"])

    innovations, vxs, vys = [], [], []
    for fr in frames:
        cx, cy, dt = fr["cx"], fr["cy"], fr["dt"]
        ego_model.command(fr["cmd_pan"], fr["cmd_tilt"])
        point = np.array([kf.x[0, 0] - cx0, kf.x[1, 0] - cy0], dtype=float) if kf.initialized else np.zeros(2)
        step_ego, _, var = ego_model.advance(dt, fx, fy, tau=ego_tau_s)
        shift = rotated_pixel_shift(point, step_ego[0], step_ego[1], fx, fy)

        state = kf.update(
            (cx, cy),
            dt=dt,
            ego_dx=float(shift[0]),
            ego_dy=float(shift[1]),
            ego_var_x=float(var[0]),
            ego_var_y=float(var[1]),
        )
        if kf.measurement_status == "accepted":
            innovations.append(float(kf.last_residual))
        vxs.append(state[2])
        vys.append(state[3])

    innov_arr = np.asarray(innovations, dtype=float) if innovations else np.array([50.0])
    vx_arr = np.asarray(vxs, dtype=float)
    vy_arr = np.asarray(vys, dtype=float)
    diff_vx = np.abs(np.diff(vx_arr))
    diff_vy = np.abs(np.diff(vy_arr))
    speeds = np.hypot(vx_arr, vy_arr)
    return {
        "pos_rmse": float(np.sqrt(np.mean(innov_arr**2))),
        "jitter": float(np.median(diff_vx) + np.median(diff_vy)) if diff_vx.size else 0.0,
        "max_jump": float(np.max(diff_vx) + np.max(diff_vy)) if diff_vx.size else 0.0,
        "zero_ratio": float(np.mean(speeds == 0.0)),
    }


def evaluate_kalman_params(params: dict[str, float], frames: list[dict[str, float]]) -> dict[str, float]:
    moving_scenarios = ("corner_step", "slow_sine", "figure8", "zigzag", "outlier_spike")
    seeds = (11, 23)
    per_sc = {}
    sc_costs = []
    for sc in moving_scenarios:
        runs = [_simulate_synthetic_kalman(params, sc, seed=s) for s in seeds]
        agg = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        per_sc[sc] = agg
        sc_cost = (
            1.0 * agg["vel_rmse_deg_s"]
            + 0.12 * agg["sign_mismatch_pct"]
            + 0.08 * agg["pos_innov_rmse_px"]
            + 0.25 * agg["vel_jitter_deg_s"]
        )
        sc_costs.append(sc_cost)

    st_runs = [_simulate_synthetic_kalman(params, "static_guard", seed=s) for s in seeds]
    st_agg = {k: float(np.mean([r[k] for r in st_runs])) for k in st_runs[0]}
    robust_synth = float(np.mean(sc_costs) + 0.30 * np.max(sc_costs))
    static_pen = 8.0 * st_agg["static_leak_deg_s"] + 0.40 * st_agg["static_nonzero_pct"]

    csv_metrics = evaluate_kalman_replay(frames, params) if frames else {}
    csv_cost = 0.0
    if frames:
        csv_cost = 0.15 * (
            csv_metrics["pos_rmse"]
            + 0.4 * csv_metrics["jitter"]
            - 5.0 * csv_metrics["zero_ratio"]
        )

    total_cost = float(robust_synth + static_pen + csv_cost)
    return {
        "cost": total_cost,
        "robust_synth_cost": robust_synth,
        "vel_rmse_deg_s": float(np.mean([per_sc[s]["vel_rmse_deg_s"] for s in moving_scenarios])),
        "sign_mismatch_pct": float(np.mean([per_sc[s]["sign_mismatch_pct"] for s in moving_scenarios])),
        "pos_innov_rmse_px": float(np.mean([per_sc[s]["pos_innov_rmse_px"] for s in moving_scenarios])),
        "vel_jitter_deg_s": float(np.mean([per_sc[s]["vel_jitter_deg_s"] for s in moving_scenarios])),
        "static_leak_deg_s": st_agg["static_leak_deg_s"],
        "static_nonzero_pct": st_agg["static_nonzero_pct"],
        "csv_frames": len(frames),
        "csv_pos_rmse": csv_metrics.get("pos_rmse", 0.0),
    }


def _resolve_csv_path(explicit: Path | None) -> Path | None:
    if explicit is not None and explicit.exists():
        return explicit
    for cand in (
        PROJECT_ROOT / "logs" / "turret_fcs" / "2026-10-25" / "telemetry_test_20261025_054723.csv",
        PROJECT_ROOT / "turret_fcs" / "logs" / "2026-10-25" / "telemetry_test_20261025_054723.csv",
    ):
        if cand.exists():
            return cand
    return None


def run_kalman_optimization(
    n_trials: int | None = None,
    csv_path: Path | None = None,
    out_path: Path | None = None,
) -> dict:
    spec = get_study_spec("fcs_kalman")
    space = spec.search_space
    if n_trials is None:
        n_trials = spec.default_presweep_trials

    resolved_csv = _resolve_csv_path(csv_path)
    frames = load_telemetry_frames(resolved_csv) if resolved_csv is not None else []
    print("=" * 74, flush=True)
    print(f"  TURRET FCS // CV KALMAN 5D OPTUNA TPE ON TARAMA ({n_trials} DENEME)", flush=True)
    if resolved_csv is not None and frames:
        print(f"  Kaynak: Sentetik Kapali-Cevrim + Saha CSV ({resolved_csv.name}, {len(frames)} kare)", flush=True)
    else:
        print("  Kaynak: Sentetik Kapali-Cevrim (saha CSV bulunamadi, sentetik mod aktif)", flush=True)
    print("=" * 74, flush=True)

    baseline = {
        "sigma_a": float(CONFIG.kalman.sigma_a),
        "r_var": float(CONFIG.kalman.r_var),
        "deadband_low": float(CONFIG.kalman.velocity_deadband_low_px_s),
        "deadband_span": float(
            CONFIG.kalman.velocity_deadband_high_px_s - CONFIG.kalman.velocity_deadband_low_px_s
        ),
        "ego_tau_s": float(CONFIG.control.ego_tau_s),
    }
    base_eval = evaluate_kalman_params(baseline, frames)
    print(
        f"[BASLANGIC] cost={base_eval['cost']:.3f} | vel_rmse={base_eval['vel_rmse_deg_s']:.2f} deg/s | "
        f"sign_mis=%{base_eval['sign_mismatch_pct']:.1f} | static_leak={base_eval['static_leak_deg_s']:.2f} deg/s",
        flush=True,
    )

    def objective(trial: optuna.Trial) -> float:
        params = {k: trial.suggest_float(k, *space[k]) for k in space}
        return evaluate_kalman_params(params, frames)["cost"]

    n_startup = recommended_startup_trials(len(space), n_trials)
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=n_startup, multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(baseline)

    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    elapsed = time.time() - t0

    best_p = dict(study.best_params)
    best_eval = evaluate_kalman_params(best_p, frames)
    best_resolved = dict(best_p)
    best_resolved["deadband_high"] = best_p["deadband_low"] + best_p["deadband_span"]

    print("\n" + "=" * 74, flush=True)
    print(f"  KALMAN OPTUNA TPE EN IYI SONUCLARI (Trial #{study.best_trial.number}, {elapsed:.1f}s)", flush=True)
    print("=" * 74, flush=True)
    for k, v in best_p.items():
        print(f"    - {k:16s}: {v:.4f} (eski: {baseline[k]:.4f})", flush=True)
    print("-" * 74, flush=True)
    print(f"    - Maliyet        : {base_eval['cost']:.3f} -> {best_eval['cost']:.3f}", flush=True)
    print(f"    - Hiz RMSE       : {base_eval['vel_rmse_deg_s']:.2f} -> {best_eval['vel_rmse_deg_s']:.2f} deg/s", flush=True)
    print(f"    - Isaret Hatasi  : %{base_eval['sign_mismatch_pct']:.1f} -> %{best_eval['sign_mismatch_pct']:.1f}", flush=True)
    print(f"    - Statik Sızınti : {base_eval['static_leak_deg_s']:.2f} -> {best_eval['static_leak_deg_s']:.2f} deg/s", flush=True)
    print("=" * 74, flush=True)

    saved_path = save_presweep_result(
        "fcs_kalman",
        n_trials=n_trials,
        best_trial_number=study.best_trial.number,
        baseline_cost=float(base_eval["cost"]),
        best_cost=float(best_eval["cost"]),
        baseline_params=baseline,
        best_params=best_p,
        top_k_params=extract_top_k_distinct(study, space, k=6, min_norm_dist=0.18),
        metrics_comparison={"baseline": base_eval, "optimized": best_eval},
        extra={
            "resolved_best_params": best_resolved,
            "csv_source": str(resolved_csv) if resolved_csv is not None else None,
        },
        out_path=out_path,
    )
    print(f"[+] Kaydedildi: {saved_path}", flush=True)
    return {"best_trial": study.best_trial.number, "best_params": best_p, "out_path": str(saved_path)}


def main() -> None:
    spec = get_study_spec("fcs_kalman")
    parser = argparse.ArgumentParser(description="CV Kalman Filtresi Optuna TPE On Tarama")
    parser.add_argument("trials_pos", nargs="?", type=int, default=None, help="Deneme sayisi (konumsal)")
    parser.add_argument("--trials", type=int, default=spec.default_presweep_trials, help="Optuna deneme sayisi")
    parser.add_argument("--csv", type=Path, default=None, help="Opsiyonel saha telemetri CSV yolu")
    parser.add_argument("--out", type=Path, default=None, help="Ozel presweep JSON cikti yolu")
    args = parser.parse_args()
    n_trials = args.trials_pos if args.trials_pos is not None else args.trials
    run_kalman_optimization(n_trials=n_trials, csv_path=args.csv, out_path=args.out)


if __name__ == "__main__":
    main()
