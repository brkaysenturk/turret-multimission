#!/usr/bin/env python3
"""
================================================================================
MODUL: RL SARMALAYICI (WRAPPER) BAYESYEN OPTIMIZASYONU (OPTUNA TPE)
================================================================================
Stage 2 Webots ile hizali hizli Python dijital ikiz (9 TUNING_SCENARIOS:
1.5 m / 2.0 m / 3.0 m x P8/P7/P2/P3 + P0_200cm statik koruma, 3-kare kamera
gecikmesi, 30 ms ZOH servo lag, 1.61 deg merkezli backlash, 15 ms ODE motor
kaskadi, 0.10 deg kuantalama ve YOLO jitter) uzerinde RLController
sarmalayicisinin 6 parametresini Optuna TPE ile tarar ve izole
`fcs_rl_python_presweep.json` dosyasini uretir.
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

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "analysis" / "turret_fcs") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "analysis" / "turret_fcs"))
if str(PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "analysis" / "turret_fcs" / "controllers" / "p"))

from analysis.optuna_registry import extract_top_k_distinct, get_study_spec, save_presweep_result  # noqa: E402
from analysis.turret_fcs.optuna_utils import recommended_startup_trials  # noqa: E402
from optimize_p_controller_webots import (  # noqa: E402
    BALLOON_FIXED_Z,
    BALLOON_OFFSET_X,
    BALLOON_OFFSET_Y,
    BALLOON_OFFSET_Z,
    BALLOON_PROFILES,
    BALLOON_START_X,
    BALLOON_TREMOR_M,
    STATIC_GUARD_SCENARIO,
    TUNING_SCENARIOS,
    TURRET_CAM_Y_M,
    TURRET_CAM_Z_M,
    _balloon_target_offsets,
    _score_det_arrays,
    compute_static_guard_penalty,
)
from turret_fcs.config import CONFIG  # noqa: E402
from turret_fcs.lock_manager import LockManager  # noqa: E402
from turret_fcs.rl_controller import RLController  # noqa: E402


def _apply_backlash(cmd_deg: float, prev_out: float, bl: float) -> float:
    if bl <= 0.0:
        return cmd_deg
    half_bl = 0.5 * bl
    if cmd_deg - prev_out > half_bl:
        return cmd_deg - half_bl
    if cmd_deg - prev_out < -half_bl:
        return cmd_deg + half_bl
    return prev_out


def _balloon_cam_angles(prof: int, dist_m: float, t: float) -> tuple[float, float] | None:
    dx, dz = _balloon_target_offsets(prof, t, dist_m)
    if dx is None or dz is None:
        return None
    if BALLOON_PROFILES[prof]["kind"] != "static":
        dx += BALLOON_TREMOR_M * math.sin(5.3 * t)
        dz += BALLOON_TREMOR_M * math.sin(7.7 * t + 0.4)
    gx = BALLOON_START_X + dx + BALLOON_OFFSET_X
    gy = max(0.20, dist_m + BALLOON_OFFSET_Y - TURRET_CAM_Y_M)
    gz = (BALLOON_FIXED_Z + dz + BALLOON_OFFSET_Z) - TURRET_CAM_Z_M
    az = math.degrees(math.atan2(gx, gy))
    el = math.degrees(math.atan2(gz, math.hypot(gx, gy)))
    return az, el


def simulate_rl_scenario(
    controller: RLController,
    prof: int,
    dist_m: float,
    sim_t: float,
    seed: int = 42,
) -> tuple[float, dict]:
    """Stage-2 Webots senaryo ve skorlamasiyla hizali hizli Python RL simulasyonu."""
    rng = np.random.default_rng(seed + prof * 31 + int(round(dist_m * 100)))
    dt = 0.032
    delay_frames = 3
    bl = CONFIG.actuator.backlash_deg
    q = CONFIG.actuator.servo_deadband_deg
    alpha_zoh = 1.0 - math.exp(-dt / CONFIG.mount.servo_tau)
    alpha_ode = 1.0 - math.exp(-dt / 0.015)
    max_ode_pan = CONFIG.actuator.max_step_pan_deg * (dt / CONFIG.rl.nominal_dt_s)
    max_ode_tilt = CONFIG.actuator.max_step_tilt_deg * (dt / CONFIG.rl.nominal_dt_s)

    w, h = float(CONFIG.optics.default_width), float(CONFIG.optics.default_height)
    cx, cy = w / 2.0, h / 2.0
    fx = CONFIG.optics.compute_fx(int(w))
    fy = CONFIG.optics.compute_fy(int(h))

    controller.reset()
    lock_mgr = LockManager()
    cmd_p = cmd_t = lag_p = lag_t = out_p = out_t = ode_p = ode_t = 0.0
    obs_q: deque[tuple[float, float, float, float, bool]] = deque(maxlen=delay_frames + 1)
    det_t, det_ep, det_et, det_cp, det_ct, det_lk = [], [], [], [], [], []
    lost_frames = 0

    n_steps = max(30, int(round(sim_t / dt)))
    for k in range(n_steps):
        ep_t = (k + 1) * dt
        angles = _balloon_cam_angles(prof, dist_m, ep_t)
        if angles is None:
            obs_q.append((cx, cy, 0.0, 0.0, False))
        else:
            tgt_p, tgt_t = angles
            true_ep = tgt_p - ode_p
            true_et = tgt_t - ode_t
            jx = 3.0 * (0.65 * math.sin(7.3 * ep_t) + 0.35 * math.sin(17.1 * ep_t)) + float(rng.normal(0.0, 1.5))
            jy = 3.0 * (0.60 * math.sin(9.7 * ep_t + 0.7) + 0.40 * math.sin(21.3 * ep_t)) + float(rng.normal(0.0, 1.5))
            px = float(np.clip(cx + math.tan(math.radians(true_ep)) * fx + jx, 0.0, w - 1.0))
            py = float(np.clip(cy - math.tan(math.radians(true_et)) * fy + jy, 0.0, h - 1.0))
            meas_ep = math.degrees(math.atan((px - cx) / max(fx, 1e-6)))
            meas_et = math.degrees(math.atan(-(py - cy) / max(fy, 1e-6)))
            obs_q.append((px, py, meas_ep, meas_et, True))

        d_px, d_py, d_ep, d_et, visible = obs_q[0]
        if not visible:
            lost_frames += 1
            if lost_frames > CONFIG.selector.max_lost_frames:
                controller.on_target_lost()
                lock_mgr.reset()
            continue

        lost_frames = 0
        dp, dt_cmd = controller.predict_angles(
            d_px, d_py, cx, cy, w, h, 0.0, 0.0, dist_m, d_ep, d_et, dt, record_history=False
        )
        new_p = float(np.clip(cmd_p + dp, CONFIG.mount.pan_limit_min, CONFIG.mount.pan_limit_max))
        new_t = float(np.clip(cmd_t + dt_cmd, CONFIG.mount.tilt_limit_min, CONFIG.mount.tilt_limit_max))
        app_p, app_t = new_p - cmd_p, new_t - cmd_t
        cmd_p, cmd_t = new_p, new_t
        controller.record_applied(app_p, app_t, dt)

        qp = round(cmd_p / q) * q if q > 0.0 else cmd_p
        qt = round(cmd_t / q) * q if q > 0.0 else cmd_t
        lag_p += alpha_zoh * (qp - lag_p)
        lag_t += alpha_zoh * (qt - lag_t)
        out_p = _apply_backlash(lag_p, out_p, bl)
        out_t = _apply_backlash(lag_t, out_t, bl)
        ode_p += float(np.clip(alpha_ode * (out_p - ode_p), -max_ode_pan, max_ode_pan))
        ode_t += float(np.clip(alpha_ode * (out_t - ode_t), -max_ode_tilt, max_ode_tilt))

        angular_err = math.hypot(d_ep, d_et)
        lock_mgr.update(
            angular_err,
            np.zeros(2, dtype=float),
            is_firing=False,
            dist_m=dist_m,
            fx=fx,
            fy=fy,
            target_pos_deg=(d_ep, d_et),
        )

        det_t.append(ep_t)
        det_ep.append(d_ep)
        det_et.append(d_et)
        det_cp.append(cmd_p)
        det_ct.append(cmd_t)
        det_lk.append(1 if lock_mgr.is_locked else 0)

    return _score_det_arrays(
        sim_t=np.asarray(det_t, dtype=float),
        err_p=np.asarray(det_ep, dtype=float),
        err_t=np.asarray(det_et, dtype=float),
        cmd_p=np.asarray(det_cp, dtype=float),
        cmd_t=np.asarray(det_ct, dtype=float),
        locked=np.asarray(det_lk, dtype=int),
        profile=prof,
        distance_m=dist_m,
        sim_time_sec=sim_t,
    )


def evaluate_wrapper(
    deadband_pan_deg: float,
    deadband_tilt_deg: float,
    taper_pan_deg: float,
    taper_tilt_deg: float,
    reversal_damping: float,
    in_flight_damping: float,
    d_err_ema_alpha: float | None = None,
    model_path=None,
) -> dict:
    ctrl = RLController(
        model_path=model_path,
        auto_load=True,
        soft_deadband_enabled=True,
        deadband_pan_deg=deadband_pan_deg,
        deadband_tilt_deg=deadband_tilt_deg,
        taper_pan_deg=taper_pan_deg,
        taper_tilt_deg=taper_tilt_deg,
        reversal_damping=reversal_damping,
        in_flight_damping=in_flight_damping,
        d_err_ema_alpha=(CONFIG.rl.d_err_ema_alpha if d_err_ema_alpha is None else d_err_ema_alpha),
    )

    scenario_costs = []
    scenario_metrics = {}
    for prof, dist_m, sim_t, weight in TUNING_SCENARIOS:
        c, m = simulate_rl_scenario(ctrl, prof=prof, dist_m=dist_m, sim_t=sim_t)
        scenario_costs.append(c * weight)
        scenario_metrics[f"p{prof}_{int(dist_m * 100)}cm"] = m

    robust_cost_9 = float(np.mean(scenario_costs) + 0.30 * np.max(scenario_costs))
    p0_prof, p0_dist, p0_t = STATIC_GUARD_SCENARIO
    _, p0_m = simulate_rl_scenario(ctrl, prof=p0_prof, dist_m=p0_dist, sim_t=p0_t)
    scenario_metrics["p0_200cm"] = p0_m

    static_pen = compute_static_guard_penalty(p0_m)
    total_cost = float(robust_cost_9 + static_pen)

    vals = [v for k, v in scenario_metrics.items() if k != "p0_200cm"]
    return {
        "cost": total_cost,
        "robust_cost_9": robust_cost_9,
        "mean_rms_deg": float(np.mean([v["rms_deg"] for v in vals])),
        "mean_lock_pct": float(np.mean([v["lock_pct"] for v in vals])),
        "mean_flip_pct": float(np.mean([v["flip_pct"] for v in vals])),
        "p8_150cm_overshoot_deg": float(scenario_metrics["p8_150cm"]["overshoot_deg"]),
        "p0_flip_pct": float(p0_m["flip_pct"]),
        "p0_rms_deg": float(p0_m["rms_deg"]),
        "p0_settle_flip_pct": float(p0_m.get("settle_flip_pct", p0_m["flip_pct"])),
        "p0_settle_rms_deg": float(p0_m.get("settle_rms_deg", p0_m["rms_deg"])),
        "p0_settle_lock_pct": float(p0_m.get("settle_lock_pct", p0_m["lock_pct"])),
        "scenarios": scenario_metrics,
    }


def run_rl_wrapper_optimization(
    n_trials: int | None = None,
    d_err_ema_alpha: float | None = None,
    out_path: Path | None = None,
):
    spec = get_study_spec("fcs_rl")
    space = spec.search_space
    if n_trials is None:
        n_trials = spec.default_presweep_trials

    print("=" * 72, flush=True)
    print(f"  TURRET FCS // 15-D SIMETRIK RL SARMALAYICI ON TARAMA ({n_trials} DENEME, WEBOTS-ALIGNED)", flush=True)
    print("=" * 72, flush=True)

    baseline = {
        "rl_deadband_pan_deg": float(CONFIG.rl.deadband_pan_deg),
        "rl_deadband_tilt_deg": float(CONFIG.rl.deadband_tilt_deg),
        "taper_pan_deg": float(CONFIG.rl.taper_pan_deg),
        "taper_tilt_deg": float(CONFIG.rl.taper_tilt_deg),
        "reversal_damping": float(CONFIG.rl.reversal_damping),
        "rl_in_flight_damping": float(CONFIG.rl.in_flight_damping),
    }

    base_eval = evaluate_wrapper(
        deadband_pan_deg=baseline["rl_deadband_pan_deg"],
        deadband_tilt_deg=baseline["rl_deadband_tilt_deg"],
        taper_pan_deg=baseline["taper_pan_deg"],
        taper_tilt_deg=baseline["taper_tilt_deg"],
        reversal_damping=baseline["reversal_damping"],
        in_flight_damping=baseline["rl_in_flight_damping"],
        d_err_ema_alpha=d_err_ema_alpha,
    )
    print(
        f"[BASLANGIC] cost={base_eval['cost']:.3f} (rob9={base_eval['robust_cost_9']:.2f}) | "
        f"rms={base_eval['mean_rms_deg']:.2f} deg | lock=%{base_eval['mean_lock_pct']:.1f} | "
        f"p0_sflip=%{base_eval['p0_settle_flip_pct']:.2f} | p0_slock=%{base_eval['p0_settle_lock_pct']:.1f}",
        flush=True,
    )

    def objective(trial: optuna.Trial) -> float:
        p = {k: trial.suggest_float(k, *space[k]) for k in space}
        return evaluate_wrapper(
            deadband_pan_deg=p["rl_deadband_pan_deg"],
            deadband_tilt_deg=p["rl_deadband_tilt_deg"],
            taper_pan_deg=p["taper_pan_deg"],
            taper_tilt_deg=p["taper_tilt_deg"],
            reversal_damping=p["reversal_damping"],
            in_flight_damping=p["rl_in_flight_damping"],
            d_err_ema_alpha=d_err_ema_alpha,
        )["cost"]

    n_startup = recommended_startup_trials(len(space), n_trials)
    sampler = optuna.samplers.TPESampler(seed=42, multivariate=True, n_startup_trials=n_startup)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(baseline)
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    elapsed = time.time() - t0

    best_p = dict(study.best_params)
    best_eval = evaluate_wrapper(
        deadband_pan_deg=best_p["rl_deadband_pan_deg"],
        deadband_tilt_deg=best_p["rl_deadband_tilt_deg"],
        taper_pan_deg=best_p["taper_pan_deg"],
        taper_tilt_deg=best_p["taper_tilt_deg"],
        reversal_damping=best_p["reversal_damping"],
        in_flight_damping=best_p["rl_in_flight_damping"],
        d_err_ema_alpha=d_err_ema_alpha,
    )

    print("\n" + "=" * 72, flush=True)
    print(f"  EN IYI RL SARMALAYICI (Trial #{study.best_trial.number}, {elapsed:.1f}s)", flush=True)
    print("=" * 72, flush=True)
    for k, v in best_p.items():
        print(f"    - {k:22s}: {v:.4f} (eski: {baseline[k]:.4f})", flush=True)
    print("-" * 72, flush=True)
    print(
        f"    - Cost       : {base_eval['cost']:.3f} -> {best_eval['cost']:.3f}\n"
        f"    - Mean RMS   : {base_eval['mean_rms_deg']:.2f} -> {best_eval['mean_rms_deg']:.2f} deg\n"
        f"    - Mean Lock  : %{base_eval['mean_lock_pct']:.1f} -> %{best_eval['mean_lock_pct']:.1f}\n"
        f"    - Mean Flip  : %{base_eval['mean_flip_pct']:.2f} -> %{best_eval['mean_flip_pct']:.2f}\n"
        f"    - P0 S-Flip  : %{base_eval['p0_settle_flip_pct']:.2f} -> %{best_eval['p0_settle_flip_pct']:.2f}\n"
        f"    - P0 S-Lock  : %{base_eval['p0_settle_lock_pct']:.1f} -> %{best_eval['p0_settle_lock_pct']:.1f}",
        flush=True,
    )
    print("=" * 72, flush=True)

    saved_path = save_presweep_result(
        "fcs_rl",
        n_trials=n_trials,
        best_trial_number=study.best_trial.number,
        baseline_cost=float(base_eval["cost"]),
        best_cost=float(best_eval["cost"]),
        baseline_params=baseline,
        best_params=best_p,
        top_k_params=extract_top_k_distinct(study, space, k=6, min_norm_dist=0.18),
        metrics_comparison={"baseline": base_eval, "optimized": best_eval},
        extra={
            "d_err_ema_alpha": CONFIG.rl.d_err_ema_alpha if d_err_ema_alpha is None else d_err_ema_alpha,
            "ode_tau_s": 0.015,
        },
        out_path=out_path,
    )
    print(f"[+] Kaydedildi: {saved_path}", flush=True)
    return {"best_trial": study.best_trial.number, "best_params": best_p, "out_path": str(saved_path)}


def main() -> None:
    spec = get_study_spec("fcs_rl")
    parser = argparse.ArgumentParser(description="15-D RL Sarmalayici Optuna TPE On Tarama")
    parser.add_argument("trials_pos", nargs="?", type=int, default=None, help="Deneme sayisi (konumsal)")
    parser.add_argument("--trials", type=int, default=spec.default_presweep_trials, help="Optuna deneme sayisi")
    parser.add_argument("--d-err-ema-alpha", type=float, default=None, help="Opsiyonel d_err EMA katsayisi")
    parser.add_argument("--out", type=Path, default=None, help="Ozel presweep JSON cikti yolu")
    args = parser.parse_args()
    n_trials = args.trials_pos if args.trials_pos is not None else args.trials
    run_rl_wrapper_optimization(
        n_trials=n_trials,
        d_err_ema_alpha=args.d_err_ema_alpha,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
