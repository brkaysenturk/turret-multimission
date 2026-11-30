#!/usr/bin/env python3
"""
================================================================================
MODUL: P KONTROLCU 8-PARAMETRE BAYESYEN TPE OPTIMIZASYONU (HIZLI ON TARAMA)
================================================================================
Stage 2 Webots ile hizali hizli Python dijital ikiz (9 TUNING_SCENARIOS:
1.5 m / 2.0 m / 3.0 m x P8/P7/P2/P3 + P0_200cm statik koruma, 3-kare kamera
gecikmesi, 30 ms ZOH servo lag, 1.61 deg merkezli backlash, 15 ms ODE motor
kaskadi, 0.10 deg kuantalama ve YOLO jitter) uzerinde PController'in 8
parametresini Optuna TPE ile tarar ve izole `fcs_p_python_presweep.json`
dosyasini uretir.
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
from turret_fcs.p_controller import PController  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)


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


def _simulate_webots_aligned_p(
    params: dict[str, float],
    prof: int,
    dist_m: float,
    sim_t: float,
    seed: int = 42,
) -> tuple[float, dict]:
    """Stage-2 Webots senaryo ve skorlamasiyla hizali hizli Python kapali-cevrim simulasyonu."""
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

    p = PController(
        kp_pan=params["kp_pan"],
        kp_tilt=params["kp_tilt"],
        deadband_pan=params["deadband_pan_deg"],
        deadband_tilt=params["deadband_tilt_deg"],
        alpha=params["alpha_filter"],
        cmd_accel_pan_deg_s2=params["cmd_accel_pan_deg_s2"],
        cmd_accel_tilt_deg_s2=params["cmd_accel_tilt_deg_s2"],
        in_flight_damping=params["in_flight_damping"],
    )
    lock_mgr = LockManager()

    cmd_p = cmd_t = lag_p = lag_t = out_p = out_t = ode_p = ode_t = 0.0
    obs_q: deque[tuple[float, float, float, float, bool]] = deque(maxlen=delay_frames + 1)
    det_t, det_ep, det_et, det_cp, det_ct, det_lk = [], [], [], [], [], []
    was_lost = True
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
            obs_q.append((px, py, true_ep, true_et, True))

        d_px, d_py, d_true_ep, d_true_et, visible = obs_q[0]
        if not visible:
            lost_frames += 1
            if lost_frames > CONFIG.selector.max_lost_frames:
                p.on_target_lost()
                lock_mgr.reset()
                was_lost = True
            continue

        lost_frames = 0
        was_lost = False
        pan_deg, tilt_deg = p.compute_angles(d_px, d_py, cx, cy, fx, fy, dt=dt)
        dp, dt_cmd = p.compute_p(pan_deg, tilt_deg, dt=dt, record_history=False)

        new_p = float(np.clip(cmd_p + dp, CONFIG.mount.pan_limit_min, CONFIG.mount.pan_limit_max))
        new_t = float(np.clip(cmd_t + dt_cmd, CONFIG.mount.tilt_limit_min, CONFIG.mount.tilt_limit_max))
        app_p, app_t = new_p - cmd_p, new_t - cmd_t
        cmd_p, cmd_t = new_p, new_t
        p.record_applied(app_p, app_t, dt=dt)

        qp = round(cmd_p / q) * q if q > 0.0 else cmd_p
        qt = round(cmd_t / q) * q if q > 0.0 else cmd_t
        lag_p += alpha_zoh * (qp - lag_p)
        lag_t += alpha_zoh * (qt - lag_t)
        out_p = _apply_backlash(lag_p, out_p, bl)
        out_t = _apply_backlash(lag_t, out_t, bl)
        ode_p += float(np.clip(alpha_ode * (out_p - ode_p), -max_ode_pan, max_ode_pan))
        ode_t += float(np.clip(alpha_ode * (out_t - ode_t), -max_ode_tilt, max_ode_tilt))

        raw_err_p = math.degrees(math.atan((d_px - cx) / max(fx, 1e-6)))
        raw_err_t = math.degrees(math.atan(-(d_py - cy) / max(fy, 1e-6)))
        angular_err = math.hypot(pan_deg, tilt_deg)
        lock_mgr.update(
            angular_err,
            np.zeros(2, dtype=float),
            is_firing=False,
            dist_m=dist_m,
            fx=fx,
            fy=fy,
            target_pos_deg=(pan_deg, tilt_deg),
        )

        if not was_lost:
            det_t.append(ep_t)
            det_ep.append(raw_err_p)
            det_et.append(raw_err_t)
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


def evaluate_p_params(params: dict[str, float]) -> dict:
    """Stage-2 Webots ile ayni 9 senaryo + P0 statik koruma uzerinde 8 P parametresini degerlendirir."""
    scenario_costs = []
    scenario_metrics = {}
    for prof, dist_m, sim_t, weight in TUNING_SCENARIOS:
        c, m = _simulate_webots_aligned_p(params, prof=prof, dist_m=dist_m, sim_t=sim_t)
        scenario_costs.append(c * weight)
        scenario_metrics[f"p{prof}_{int(dist_m * 100)}cm"] = m

    robust_cost_9 = float(np.mean(scenario_costs) + 0.30 * np.max(scenario_costs))
    p0_prof, p0_dist, p0_t = STATIC_GUARD_SCENARIO
    _, p0_m = _simulate_webots_aligned_p(params, prof=p0_prof, dist_m=p0_dist, sim_t=p0_t)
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


def main() -> None:
    spec = get_study_spec("fcs_p")
    space = spec.search_space
    parser = argparse.ArgumentParser(description="P Kontrolcu 8-Parametre Optuna TPE On Tarama")
    parser.add_argument("trials_pos", nargs="?", type=int, default=None, help="Deneme sayisi (konumsal)")
    parser.add_argument("--trials", type=int, default=spec.default_presweep_trials, help="Optuna deneme sayisi")
    parser.add_argument("--out", type=Path, default=None, help="Ozel presweep JSON cikti yolu")
    args = parser.parse_args()

    n_trials = args.trials_pos if args.trials_pos is not None else args.trials
    print("=" * 80, flush=True)
    print(f" P KONTROLCU 8-PARAMETRE OPTUNA TPE ON TARAMA ({n_trials} DENEME, WEBOTS-ALIGNED)", flush=True)
    print(
        f" Tesis: Backlash={CONFIG.actuator.backlash_deg:.2f} deg | Delay=3f (96 ms) | "
        f"ZOH Tau={CONFIG.mount.servo_tau*1000:.1f} ms + ODE 15 ms",
        flush=True,
    )
    print("=" * 80, flush=True)

    baseline = {
        "kp_pan": float(CONFIG.control.kp_pan),
        "kp_tilt": float(CONFIG.control.kp_tilt),
        "in_flight_damping": float(CONFIG.control.in_flight_damping),
        "deadband_pan_deg": float(CONFIG.control.deadband_pan_deg),
        "deadband_tilt_deg": float(CONFIG.control.deadband_tilt_deg),
        "cmd_accel_pan_deg_s2": float(CONFIG.control.cmd_accel_pan_deg_s2),
        "cmd_accel_tilt_deg_s2": float(CONFIG.control.cmd_accel_tilt_deg_s2),
        "alpha_filter": float(CONFIG.control.alpha_filter),
    }

    cur = evaluate_p_params(baseline)
    cur_cost = float(cur["cost"])
    print(
        f"[MEVCUT CONFIG #0] cost={cur_cost:.2f} (rob9={cur['robust_cost_9']:.2f}) | "
        f"rms={cur['mean_rms_deg']:.2f} deg | lock=%{cur['mean_lock_pct']:.1f} | "
        f"p0_sflip=%{cur['p0_settle_flip_pct']:.2f} | p0_slock=%{cur['p0_settle_lock_pct']:.1f} | "
        f"p8_150_ov={cur['p8_150cm_overshoot_deg']:.2f} deg",
        flush=True,
    )
    print("-" * 80, flush=True)

    def objective(trial: optuna.Trial) -> float:
        params = {k: trial.suggest_float(k, *space[k]) for k in space}
        m = evaluate_p_params(params)
        for k, v in m.items():
            if k != "scenarios":
                trial.set_user_attr(k, float(v))
        trial.set_user_attr("scenarios", m["scenarios"])
        return float(m["cost"])

    n_startup = recommended_startup_trials(len(space), n_trials)
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=n_startup, multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(baseline)

    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    elapsed = time.time() - t0

    best = study.best_trial
    bm = best.user_attrs
    print(f"\n[OK] {n_trials} Deneme Tamamlandi ({elapsed:.1f}s) | En Iyi: Trial #{best.number}", flush=True)
    print(f"Maliyet: {cur_cost:.2f} -> {best.value:.2f}", flush=True)
    print("-" * 80, flush=True)
    for k, v in best.params.items():
        print(f"   - {k:24s}: {v:.4f} (eski: {baseline[k]:.4f})", flush=True)
    print("-" * 80, flush=True)
    print(
        f"   - Mean RMS   : {cur['mean_rms_deg']:.2f} -> {bm['mean_rms_deg']:.2f} deg\n"
        f"   - Mean Lock  : %{cur['mean_lock_pct']:.1f} -> %{bm['mean_lock_pct']:.1f}\n"
        f"   - Mean Flip  : %{cur['mean_flip_pct']:.2f} -> %{bm['mean_flip_pct']:.2f}\n"
        f"   - P0 S-Flip  : %{cur['p0_settle_flip_pct']:.2f} -> %{bm['p0_settle_flip_pct']:.2f}\n"
        f"   - P0 S-Lock  : %{cur['p0_settle_lock_pct']:.1f} -> %{bm['p0_settle_lock_pct']:.1f}",
        flush=True,
    )
    print("=" * 80, flush=True)

    out_path = save_presweep_result(
        "fcs_p",
        n_trials=n_trials,
        best_trial_number=best.number,
        baseline_cost=cur_cost,
        best_cost=float(best.value),
        baseline_params=baseline,
        best_params=best.params,
        top_k_params=extract_top_k_distinct(study, space, k=6, min_norm_dist=0.18),
        metrics_comparison={"baseline": cur, "optimized": dict(bm)},
        extra={
            "plant": {
                "backlash_deg": CONFIG.actuator.backlash_deg,
                "latency_frames": 3,
                "latency_ms": 96.0,
                "servo_tau_s": CONFIG.mount.servo_tau,
                "ode_tau_s": 0.015,
            }
        },
        out_path=args.out,
    )
    print(f"[+] Kaydedildi: {out_path}", flush=True)


if __name__ == "__main__":
    main()
