#!/usr/bin/env python3
"""
================================================================================
MODUL: RL SARMALAYICI (WRAPPER) BAYESYEN OPTIMIZASYONU (OPTUNA TPE)
================================================================================
Egitilmis 15-D Saf Simetrik PPO politikasi dondurulduktan sonra gercek donanim
fiziksel plantinda (96 ms 3-kare kamera gecikmesi + 30 ms ZOH servo lag +
1.61 deg disli boslugu + 0.10 deg STM32 kuantalama + 3.5 px YOLO gurultusu)
5 senaryo (near_lock_static, static_step, corner_step, slow_sine, zigzag)
uzerinde RLController sarmalayicisinin TUM katsayilarini Optuna TPE ile bulur:
- deadband_pan_deg, deadband_tilt_deg
- taper_pan_deg, taper_tilt_deg
- reversal_damping
- in_flight_damping
================================================================================
"""

import argparse
from collections import deque
import math
import sys
from pathlib import Path
import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.optuna_registry import extract_top_k_distinct, get_study_spec, save_presweep_result
from analysis.turret_fcs.optuna_utils import recommended_startup_trials
from turret_fcs.config import CONFIG
from turret_fcs.rl_controller import RLController


def _apply_backlash(cmd_deg: float, prev_out: float, bl: float) -> float:
    if bl <= 0.0:
        return cmd_deg
    half_bl = 0.5 * bl
    if cmd_deg - prev_out > half_bl:
        return cmd_deg - half_bl
    if cmd_deg - prev_out < -half_bl:
        return cmd_deg + half_bl
    return prev_out


def simulate_rl_scenario(controller: RLController, scenario: str, seed: int = 42, steps: int = 240):
    """Gercek donanim plantinda (3f delay + 30ms ZOH + 1.61 deg backlash + 0.1 quant + 3.5px YOLO) tek senaryo."""
    rng = np.random.default_rng(seed)
    dt = 0.032
    delay_frames = 3
    servo_tau = CONFIG.mount.servo_tau
    bl = CONFIG.actuator.backlash_deg
    q = CONFIG.actuator.servo_deadband_deg
    alpha_zoh = 1.0 - math.exp(-dt / servo_tau)
    w, h = float(CONFIG.optics.default_width), float(CONFIG.optics.default_height)
    cx, cy = w / 2.0, h / 2.0
    fx = CONFIG.optics.compute_fx(int(w))
    fy = CONFIG.optics.compute_fy(int(h))

    controller.reset()
    cmd_p, cmd_t = 0.0, 0.0
    lag_p, lag_t = 0.0, 0.0
    out_p, out_t = 0.0, 0.0

    if scenario in ("near_lock_static", "corner_step"):
        # Ters yone yasli 1.61 deg disli boslugu
        sign = 1.0 if seed % 2 == 0 else -1.0
        cmd_p = -sign * (0.5 * bl)
        lag_p = cmd_p
        controller.gear_dir_pan = -sign
        controller._bl_cmd_pan = cmd_p

    obs_q = deque(maxlen=delay_frames + 1)

    errs = []
    cmds_p = []
    cmds_t = []
    locks = 0
    eval_start = 45
    max_over = 0.0

    for k in range(steps):
        t = k * dt
        if scenario == "near_lock_static":
            sign = 1.0 if seed % 2 == 0 else -1.0
            tgt_p, tgt_t = sign * 1.2, sign * 0.4
        elif scenario == "corner_step":
            sign = 1.0 if seed % 2 == 0 else -1.0
            tgt_p = sign * max(0.0, 16.0 - 1.4 * t) + 0.18 * math.sin(5.3 * t)
            tgt_t = sign * max(0.0, 5.5 - 0.65 * t) + 0.15 * math.sin(7.7 * t + 0.4)
        elif scenario == "static_step":
            tgt_p, tgt_t = 8.0, 2.5
        elif scenario == "slow_sine":
            tgt_p = 10.0 * math.sin(0.70 * t)
            tgt_t = 0.25 * math.sin(0.55 * t + 0.4)
        elif scenario == "zigzag":
            period = 3.2
            phase = (t % period) / period
            tri = 4.0 * phase if phase < 0.25 else (2.0 - 4.0 * phase if phase < 0.75 else -4.0 + 4.0 * phase)
            tgt_p = 11.0 * tri
            tgt_t = 2.0 * math.sin(0.9 * t)
        else:
            tgt_p, tgt_t = 0.0, 0.0

        true_ep = tgt_p - out_p
        true_et = tgt_t - out_t
        px = cx + math.tan(math.radians(true_ep)) * fx + float(rng.normal(0.0, 3.5))
        py = cy - math.tan(math.radians(true_et)) * fy + float(rng.normal(0.0, 3.5))
        meas_ep = math.degrees(math.atan((px - cx) / fx))
        meas_et = math.degrees(math.atan(-(py - cy) / fy))
        obs_q.append((px, py, meas_ep, meas_et))
        while len(obs_q) < delay_frames + 1:
            obs_q.append((px, py, meas_ep, meas_et))

        d_px, d_py, d_ep, d_et = obs_q[0]
        dp, dt_cmd = controller.predict_angles(
            d_px, d_py, cx, cy, w, h, 0.0, 0.0, 2.0, d_ep, d_et, dt
        )

        cmd_p = float(np.clip(cmd_p + dp, -75.0, 75.0))
        cmd_t = float(np.clip(cmd_t + dt_cmd, -25.0, 25.0))
        qp = round(cmd_p / q) * q
        qt = round(cmd_t / q) * q
        lag_p += alpha_zoh * (qp - lag_p)
        lag_t += alpha_zoh * (qt - lag_t)
        out_p = _apply_backlash(lag_p, out_p, bl)
        out_t = _apply_backlash(lag_t, out_t, bl)

        if scenario == "corner_step":
            init_sign = 1.0 if seed % 2 == 0 else -1.0
            max_over = max(max_over, max(0.0, -init_sign * true_ep))
        elif scenario == "static_step":
            max_over = max(max_over, max(0.0, -true_ep))

        if k >= eval_start:
            err_deg = math.hypot(true_ep, true_et)
            errs.append(err_deg)
            cmds_p.append(dp)
            cmds_t.append(dt_cmd)
            if err_deg <= 1.70:
                locks += 1

    rms_deg = float(math.sqrt(float(np.mean(np.square(errs)))))
    lock_pct = 100.0 * locks / max(1, len(errs))

    def _axis_flip(seq):
        arr = np.asarray(seq, dtype=np.float64)
        nz = arr[np.abs(arr) >= 0.05]
        return float(np.mean(np.sign(nz[1:]) != np.sign(nz[:-1])) * 100.0) if nz.size >= 3 else 0.0

    arr_p = np.asarray(cmds_p, dtype=np.float64)
    arr_t = np.asarray(cmds_t, dtype=np.float64)
    pan_flip_pct = _axis_flip(arr_p)
    tilt_flip_pct = _axis_flip(arr_t)
    flip_pct = 0.5 * (pan_flip_pct + tilt_flip_pct)
    jerk_p = float(np.mean(np.abs(np.diff(arr_p)))) if arr_p.size >= 2 else 0.0
    jerk_t = float(np.mean(np.abs(np.diff(arr_t)))) if arr_t.size >= 2 else 0.0
    jerk = 0.5 * (jerk_p + jerk_t)
    return {
        "rms_deg": rms_deg,
        "lock_pct": lock_pct,
        "flip_pct": flip_pct,
        "pan_flip_pct": pan_flip_pct,
        "tilt_flip_pct": tilt_flip_pct,
        "max_axis_flip_pct": max(pan_flip_pct, tilt_flip_pct),
        "jerk": jerk,
        "overshoot_deg": float(max_over),
    }


def evaluate_wrapper(
    deadband_pan_deg,
    deadband_tilt_deg,
    taper_pan_deg,
    taper_tilt_deg,
    reversal_damping,
    in_flight_damping,
    d_err_ema_alpha=None,
    model_path=None,
):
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
    scenarios = ("near_lock_static", "static_step", "corner_step", "slow_sine", "zigzag")
    seeds = (11, 23, 42, 77)
    metric_keys = (
        "rms_deg",
        "lock_pct",
        "flip_pct",
        "pan_flip_pct",
        "tilt_flip_pct",
        "max_axis_flip_pct",
        "jerk",
        "overshoot_deg",
    )
    per_sc = {}
    for sc in scenarios:
        res_list = [simulate_rl_scenario(ctrl, sc, seed=s) for s in seeds]
        per_sc[sc] = {k: float(np.mean([r[k] for r in res_list])) for k in metric_keys}

    nl = per_sc["near_lock_static"]
    st = per_sc["static_step"]
    cs = per_sc["corner_step"]
    moving_rms = float(np.mean([per_sc[s]["rms_deg"] for s in ("slow_sine", "zigzag")]))
    moving_lock = float(np.mean([per_sc[s]["lock_pct"] for s in ("slow_sine", "zigzag")]))
    moving_flip = float(np.mean([per_sc[s]["flip_pct"] for s in ("slow_sine", "zigzag")]))
    static_flip = float(np.mean([nl["flip_pct"], st["flip_pct"], cs["flip_pct"]]))
    static_rms = float(np.mean([nl["rms_deg"], st["rms_deg"], cs["rms_deg"]]))
    static_lock = float(np.mean([nl["lock_pct"], st["lock_pct"], cs["lock_pct"]]))
    max_static_axis_flip = float(
        np.mean([per_sc[s]["max_axis_flip_pct"] for s in ("near_lock_static", "static_step", "corner_step")])
    )
    max_moving_axis_flip = float(
        np.mean([per_sc[s]["max_axis_flip_pct"] for s in ("slow_sine", "zigzag")])
    )
    corner_over = float(cs["overshoot_deg"])
    mean_jerk = float(np.mean([per_sc[s]["jerk"] for s in scenarios]))

    static_flip_pen = (
        0.80 * static_flip
        + 0.40 * (max(0.0, static_flip - 0.2) ** 2)
        + 0.30 * (max(0.0, max_static_axis_flip - 0.5) ** 2)
    )
    moving_flip_pen = (
        0.40 * moving_flip
        + 0.35 * (max(0.0, moving_flip - 1.5) ** 2)
        + 0.25 * (max(0.0, max_moving_axis_flip - 2.0) ** 2)
    )
    cost = (
        3.5 * corner_over
        + 4.0 * (max(0.0, corner_over - 0.50) ** 2)
        + 2.5 * static_rms
        + static_flip_pen
        + moving_flip_pen
        + 0.45 * per_sc["slow_sine"]["rms_deg"]
        + 0.15 * moving_rms
        + 2.0 * mean_jerk
        - 0.030 * static_lock
        - 0.010 * per_sc["slow_sine"]["lock_pct"]
    )
    return {
        "cost": float(cost),
        "corner_over_deg": corner_over,
        "static_lock_pct": static_lock,
        "moving_rms_deg": moving_rms,
        "moving_lock_pct": moving_lock,
        "moving_flip_pct": moving_flip,
        "static_rms_deg": static_rms,
        "static_flip_pct": static_flip,
        "max_static_axis_flip_pct": max_static_axis_flip,
        "max_moving_axis_flip_pct": max_moving_axis_flip,
        "mean_jerk": mean_jerk,
        "scenarios": per_sc,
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
    print(f"  TURRET FCS // 15-D SIMETRIK RL SARMALAYICI ON TARAMA ({n_trials} DENEME)", flush=True)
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
        f"[BASLANGIC] cost={base_eval['cost']:.3f} | mov_rms={base_eval['moving_rms_deg']:.2f} deg | "
        f"mov_lock=%{base_eval['moving_lock_pct']:.1f} | st_flip=%{base_eval['static_flip_pct']:.2f} | "
        f"mov_flip=%{base_eval['moving_flip_pct']:.2f} (max_ax=%{base_eval['max_moving_axis_flip_pct']:.2f})",
        flush=True,
    )

    def objective(trial: optuna.Trial):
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
    sampler = optuna.samplers.TPESampler(
        seed=42, multivariate=True, n_startup_trials=n_startup
    )
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(baseline)
    study.optimize(objective, n_trials=n_trials)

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
    print(f"  EN IYI RL SARMALAYICI (Trial #{study.best_trial.number})", flush=True)
    print("=" * 72, flush=True)
    for k, v in best_p.items():
        print(f"    - {k:22s}: {v:.4f}", flush=True)
    print("-" * 72, flush=True)
    print(
        f"    - Cost             : {best_eval['cost']:.3f} (Eski: {base_eval['cost']:.3f})\n"
        f"    - Kose Overshoot   : {best_eval['corner_over_deg']:.2f} deg (Eski: {base_eval['corner_over_deg']:.2f})\n"
        f"    - Statik RMS       : {best_eval['static_rms_deg']:.2f} deg (Eski: {base_eval['static_rms_deg']:.2f})\n"
        f"    - Statik Flip      : %{best_eval['static_flip_pct']:.2f} (Eski: %{base_eval['static_flip_pct']:.2f})\n"
        f"    - Hareketli RMS    : {best_eval['moving_rms_deg']:.2f} deg (Eski: {base_eval['moving_rms_deg']:.2f})\n"
        f"    - Hareketli Kilit  : %{best_eval['moving_lock_pct']:.1f} (Eski: %{base_eval['moving_lock_pct']:.1f})\n"
        f"    - Hareketli Flip   : %{best_eval['moving_flip_pct']:.2f} (Eski: %{base_eval['moving_flip_pct']:.2f})",
        flush=True,
    )
    for sc, vals in best_eval["scenarios"].items():
        print(
            f"      [{sc:16s}] rms={vals['rms_deg']:.2f} deg | lock=%{vals['lock_pct']:5.1f} | "
            f"flip=%{vals['flip_pct']:5.2f} (P=%{vals['pan_flip_pct']:4.2f} T=%{vals['tilt_flip_pct']:4.2f}) | "
            f"jerk={vals['jerk']:.3f}",
            flush=True,
        )

    saved_path = save_presweep_result(
        "fcs_rl",
        n_trials=n_trials,
        best_trial_number=study.best_trial.number,
        baseline_cost=float(base_eval["cost"]),
        best_cost=float(best_eval["cost"]),
        baseline_params=baseline,
        best_params=best_p,
        top_k_params=extract_top_k_distinct(study, space, k=3),
        metrics_comparison={"baseline": base_eval, "optimized": best_eval},
        extra={
            "d_err_ema_alpha": CONFIG.rl.d_err_ema_alpha if d_err_ema_alpha is None else d_err_ema_alpha,
        },
        out_path=out_path,
    )
    print(f"[+] Kaydedildi: {saved_path}", flush=True)
    return {"best_trial": study.best_trial.number, "best_params": best_p, "out_path": str(saved_path)}


def main():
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
