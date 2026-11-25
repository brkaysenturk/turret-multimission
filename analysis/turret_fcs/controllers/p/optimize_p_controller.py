#!/usr/bin/env python3
"""
================================================================================
MODUL: P KONTROLCU 8-PARAMETRE BAYESYEN TPE OPTIMIZASYONU (HIZLI ON TARAMA)
================================================================================
Gercek donanim tesis dinamikleri (96 ms 3-kare kamera gecikmesi, 30 ms ZOH servo
lag, +/-0.805 deg merkezli 1.61 deg disli boslugu, 0.10 deg STM32 kuantalama,
3.5 px YOLO gurultusu) altinda PController'in TUM 8 parametresini 2-eksenli
(Pan + Tilt) olcumlerle Optuna TPE (multivariate) ile optimize eder:

1. kp_pan, kp_tilt             : Pan/Tilt oransal kazanclar (30 FPS bazinda)
2. deadband_pan_deg, tilt_deg  : Yumusak olu bolge esikleri (derece)
3. alpha_filter                : Giris EMA filtresi agirligi
4. cmd_accel_pan/tilt_deg_s2   : Komut ivme sinirlari (deg/s^2)
5. in_flight_damping           : 3-kare yoldaki komut yaklasim sonumlemesi

Sonuclar `p_optuna_results.json` dosyasina yazilir ve istenirse
`optimize_p_controller_webots.py` tarafindan warm-start olarak okunur.
================================================================================
"""

import argparse
from collections import deque
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import optuna

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "turret_fcs" / "rl") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "turret_fcs" / "rl"))

from analysis.turret_fcs.optuna_utils import recommended_startup_trials
from turret_fcs.config import CONFIG
from turret_fcs.dob import DisturbanceObserver
from turret_fcs.p_controller import PController
from turret_fcs.rl.turret_env import TurretEnv

optuna.logging.set_verbosity(optuna.logging.WARNING)

EVAL_SEEDS = list(range(100, 120))  # 20 sabit tohum (karma TurretEnv senaryolari)


def _apply_backlash(cmd_deg: float, prev_out: float, bl: float) -> float:
    if bl <= 0.0:
        return cmd_deg
    half_bl = 0.5 * bl
    if cmd_deg - prev_out > half_bl:
        return cmd_deg - half_bl
    if cmd_deg - prev_out < -half_bl:
        return cmd_deg + half_bl
    return prev_out


def sign_flip_rate(arr: np.ndarray, thresh: float = 0.05) -> float:
    """Fiziksel motor esigi (0.05 deg) ustundeki gercek yon degistirme yuzdesi."""
    a = np.asarray(arr, dtype=np.float32)
    moves = a[np.abs(a) >= thresh]
    if moves.size < 3:
        return 0.0
    return float(np.mean(np.sign(moves[1:]) != np.sign(moves[:-1])) * 100.0)


def _simulate_deterministic_scenario(
    params: dict[str, float],
    scenario: str,
    dob_enabled: bool,
    seed: int = 42,
    steps: int = 240,
) -> dict[str, float]:
    """Gercek donanim plantinda (3f delay + 30ms ZOH + 1.61 deg backlash + 3.5px YOLO) tek senaryo."""
    rng = np.random.default_rng(seed)
    dt = 0.032
    delay_frames = 3
    bl = CONFIG.actuator.backlash_deg
    q = CONFIG.actuator.servo_deadband_deg
    alpha_zoh = 1.0 - math.exp(-dt / CONFIG.mount.servo_tau)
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
    dob = DisturbanceObserver(enabled=dob_enabled)

    cmd_p = cmd_t = lag_p = lag_t = out_p = out_t = 0.0
    sign = 1.0 if seed % 2 == 0 else -1.0
    if scenario in ("near_lock_static", "corner_step"):
        cmd_p = -sign * (0.5 * bl)
        lag_p = cmd_p

    obs_q = deque(maxlen=delay_frames + 1)
    errs, cmds_p, cmds_t, locks = [], [], [], 0
    max_overshoot = 0.0

    for k in range(steps):
        t = k * dt
        if scenario == "near_lock_static":
            tgt_p, tgt_t = sign * 1.2, sign * 0.4
        elif scenario == "corner_step":
            tgt_p = sign * max(0.0, 16.0 - 1.4 * t) + 0.18 * math.sin(5.3 * t)
            tgt_t = sign * max(0.0, 5.5 - 0.65 * t) + 0.15 * math.sin(7.7 * t + 0.4)
        elif scenario == "static_step":
            tgt_p, tgt_t = 8.0, 2.5
        elif scenario == "slow_sine":
            tgt_p, tgt_t = 10.0 * math.sin(0.70 * t), 3.0 * math.sin(0.55 * t + 0.4)
        elif scenario == "zigzag":
            period = 3.2
            phase = (t % period) / period
            tri = 4.0 * phase if phase < 0.25 else (2.0 - 4.0 * phase if phase < 0.75 else -4.0 + 4.0 * phase)
            tgt_p, tgt_t = 11.0 * tri, 2.8 * math.sin(0.9 * t)
        else:
            tgt_p, tgt_t = 0.0, 0.0

        true_ep, true_et = tgt_p - out_p, tgt_t - out_t
        if scenario == "corner_step":
            max_overshoot = max(max_overshoot, max(0.0, -sign * true_ep))
        elif scenario == "static_step":
            max_overshoot = max(max_overshoot, max(0.0, -true_ep))

        px = cx + math.tan(math.radians(true_ep)) * fx + float(rng.normal(0.0, 3.5))
        py = cy - math.tan(math.radians(true_et)) * fy + float(rng.normal(0.0, 3.5))
        obs_q.append((px, py))
        while len(obs_q) < delay_frames + 1:
            obs_q.append((px, py))

        d_px, d_py = obs_q[0]
        pan_deg, tilt_deg = p.compute_angles(d_px, d_py, cx, cy, fx, fy, dt=dt)
        dp_p, dt_p = p.compute_p(pan_deg, tilt_deg, dt=dt, record_history=False)
        if dob_enabled:
            dob_p, dob_t = dob.estimate(pan_deg, tilt_deg, dt)
        else:
            dob_p, dob_t = 0.0, 0.0
        dp = float(np.clip(dp_p + dob_p, -p.max_step_for(dt, "pan"), p.max_step_for(dt, "pan")))
        dt_cmd = float(np.clip(dt_p + dob_t, -p.max_step_for(dt, "tilt"), p.max_step_for(dt, "tilt")))
        p.record_applied(dp, dt_cmd, dt=dt)
        if dob_enabled:
            dob.record_applied(dp, dt_cmd, dt)

        cmd_p = float(np.clip(cmd_p + dp, -75.0, 75.0))
        cmd_t = float(np.clip(cmd_t + dt_cmd, -25.0, 25.0))
        qp, qt = round(cmd_p / q) * q, round(cmd_t / q) * q
        lag_p += alpha_zoh * (qp - lag_p)
        lag_t += alpha_zoh * (qt - lag_t)
        out_p = _apply_backlash(lag_p, out_p, bl)
        out_t = _apply_backlash(lag_t, out_t, bl)

        if k >= 45:
            err_deg = math.hypot(true_ep, true_et)
            errs.append(err_deg)
            cmds_p.append(dp)
            cmds_t.append(dt_cmd)
            if err_deg <= CONFIG.lock.gate_slow_deg:
                locks += 1

    arr_p = np.asarray(cmds_p, dtype=np.float64)
    arr_t = np.asarray(cmds_t, dtype=np.float64)
    flip_pct = 0.5 * (sign_flip_rate(arr_p, thresh=0.05) + sign_flip_rate(arr_t, thresh=0.05))
    jerk_p = float(np.mean(np.abs(np.diff(arr_p)))) if arr_p.size >= 2 else 0.0
    jerk_t = float(np.mean(np.abs(np.diff(arr_t)))) if arr_t.size >= 2 else 0.0
    return {
        "rms_deg": float(math.sqrt(float(np.mean(np.square(errs))))),
        "lock_pct": 100.0 * locks / max(1, len(errs)),
        "flip_pct": flip_pct,
        "jerk_deg": 0.5 * (jerk_p + jerk_t),
        "overshoot_deg": float(max_overshoot),
    }


def evaluate_p_params(
    params: dict[str, float],
    dob_enabled: bool = CONFIG.control.dob_enabled,
    seeds: list[int] = EVAL_SEEDS,
) -> dict[str, float]:
    """8 P parametresini hem TurretEnv (20 tohum) hem 5 stres senaryosunda 2-eksenli test eder."""
    # 1. TurretEnv karma dagilim (20 tohum, Domain Randomization acik)
    rms_list, med_list, pan_flips, tilt_flips, pan_jerks, tilt_jerks = [], [], [], [], [], []
    lock_steps = total_steps = 0

    for seed in seeds:
        env = TurretEnv(
            render_mode=None,
            latency_steps=3,
            backlash_deg=CONFIG.actuator.backlash_deg,
            enable_randomization=True,
        )
        obs, _ = env.reset(seed=seed)
        p_ctrl = PController(
            kp_pan=params["kp_pan"],
            kp_tilt=params["kp_tilt"],
            deadband_pan=params["deadband_pan_deg"],
            deadband_tilt=params["deadband_tilt_deg"],
            alpha=params["alpha_filter"],
            cmd_accel_pan_deg_s2=params["cmd_accel_pan_deg_s2"],
            cmd_accel_tilt_deg_s2=params["cmd_accel_tilt_deg_s2"],
            in_flight_damping=params["in_flight_damping"],
        )
        dob = DisturbanceObserver(enabled=dob_enabled)

        ep_err_px, ep_u_pan, ep_u_tilt = [], [], []
        for _ in range(env.max_steps):
            bx = env.center_x + float(obs[0]) * (env.screen_w / 2.0)
            by = env.center_y + float(obs[1]) * (env.screen_h / 2.0)
            pan_deg, tilt_deg = p_ctrl.compute_angles(
                bx, by, env.center_x, env.center_y, env.fx, env.fy, dt=env.dt
            )
            dp_p, dt_p = p_ctrl.compute_p(pan_deg, tilt_deg, dt=env.dt, record_history=False)
            if dob_enabled:
                dob_p, dob_t = dob.estimate(pan_deg, tilt_deg, env.dt)
            else:
                dob_p, dob_t = 0.0, 0.0
            u_pan_deg = float(
                np.clip(dp_p + dob_p, -p_ctrl.max_step_for(env.dt, "pan"), p_ctrl.max_step_for(env.dt, "pan"))
            )
            u_tilt_deg = float(
                np.clip(dt_p + dob_t, -p_ctrl.max_step_for(env.dt, "tilt"), p_ctrl.max_step_for(env.dt, "tilt"))
            )
            p_ctrl.record_applied(u_pan_deg, u_tilt_deg, dt=env.dt)
            if dob_enabled:
                dob.record_applied(u_pan_deg, u_tilt_deg, env.dt)

            action = np.array(
                [u_pan_deg / env.max_step_pan_deg, u_tilt_deg / env.max_step_tilt_deg],
                dtype=np.float32,
            )
            obs, _, terminated, truncated, info = env.step(action)
            err_norm = float(info.get("pixel_dist", 0.0))
            ep_err_px.append(err_norm * (env.screen_w / 2.0))
            ep_u_pan.append(u_pan_deg)
            ep_u_tilt.append(u_tilt_deg)
            if err_norm < 0.05:
                lock_steps += 1
            total_steps += 1
            if terminated or truncated:
                break

        e_arr = np.asarray(ep_err_px, dtype=np.float32)
        u_p = np.asarray(ep_u_pan, dtype=np.float32)
        u_t = np.asarray(ep_u_tilt, dtype=np.float32)
        rms_list.append(float(np.sqrt(np.mean(e_arr ** 2))))
        med_list.append(float(np.median(e_arr)))
        pan_flips.append(sign_flip_rate(u_p))
        tilt_flips.append(sign_flip_rate(u_t))
        pan_jerks.append(float(np.mean(np.abs(np.diff(u_p)))) if u_p.size >= 2 else 0.0)
        tilt_jerks.append(float(np.mean(np.abs(np.diff(u_t)))) if u_t.size >= 2 else 0.0)

    # 2. Gercek donanim 5-senaryo stres testi (3 tohum)
    stress_seeds = (11, 23, 42)
    sc_names = ("near_lock_static", "static_step", "corner_step", "slow_sine", "zigzag")
    sc_summary = {}
    for sc in sc_names:
        runs = [_simulate_deterministic_scenario(params, sc, dob_enabled, seed=s) for s in stress_seeds]
        sc_summary[sc] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}

    static_rms = float(np.mean([sc_summary[s]["rms_deg"] for s in ("near_lock_static", "static_step", "corner_step")]))
    static_flip = float(np.mean([sc_summary[s]["flip_pct"] for s in ("near_lock_static", "static_step", "corner_step")]))
    static_lock = float(np.mean([sc_summary[s]["lock_pct"] for s in ("near_lock_static", "static_step", "corner_step")]))
    corner_overshoot = sc_summary["corner_step"]["overshoot_deg"]
    step_overshoot = sc_summary["static_step"]["overshoot_deg"]
    slow_sine_rms = sc_summary["slow_sine"]["rms_deg"]
    slow_sine_lock = sc_summary["slow_sine"]["lock_pct"]
    moving_rms = float(np.mean([sc_summary[s]["rms_deg"] for s in ("slow_sine", "zigzag")]))
    moving_lock = float(np.mean([sc_summary[s]["lock_pct"] for s in ("slow_sine", "zigzag")]))
    moving_flip = float(np.mean([sc_summary[s]["flip_pct"] for s in ("slow_sine", "zigzag")]))
    env_mean_jerk = 0.5 * (float(np.mean(pan_jerks)) + float(np.mean(tilt_jerks)))

    return {
        "env_rms_px": float(np.mean(rms_list)),
        "env_med_px": float(np.mean(med_list)),
        "env_lock_pct": float(lock_steps / max(1, total_steps) * 100.0),
        "env_pan_flip_pct": float(np.mean(pan_flips)),
        "env_tilt_flip_pct": float(np.mean(tilt_flips)),
        "env_mean_jerk_deg": env_mean_jerk,
        "static_rms_deg": static_rms,
        "static_lock_pct": static_lock,
        "static_flip_pct": static_flip,
        "corner_overshoot_deg": corner_overshoot,
        "step_overshoot_deg": step_overshoot,
        "slow_sine_rms_deg": slow_sine_rms,
        "slow_sine_lock_pct": slow_sine_lock,
        "moving_rms_deg": moving_rms,
        "moving_lock_pct": moving_lock,
        "moving_flip_pct": moving_flip,
        "scenarios": sc_summary,
    }


def compute_cost(m: dict[str, float]) -> float:
    """Statik kose girisi (minimum overshoot + sifir 2-eksen salinim) ve yavas suzulme odakli maliyet."""
    corner_over = m["corner_overshoot_deg"]
    step_over = m["step_overshoot_deg"]
    overshoot_pen = (
        14.0 * corner_over
        + 25.0 * (max(0.0, corner_over - 0.50) ** 2)
        + 6.0 * step_over
        + 12.0 * (max(0.0, step_over - 0.50) ** 2)
    )
    static_flip_pen = 6.0 * m["static_flip_pct"] + 20.0 * (max(0.0, m["static_flip_pct"] - 0.5) ** 2)
    moving_flip_pen = 2.5 * m["moving_flip_pct"] + 8.0 * (max(0.0, m["moving_flip_pct"] - 2.0) ** 2)
    env_flip_pen = 3.5 * (m["env_pan_flip_pct"] + m["env_tilt_flip_pct"])
    return float(
        0.35 * m["env_rms_px"]
        + 16.0 * m["static_rms_deg"]
        + 14.0 * m["slow_sine_rms_deg"]
        + 8.0 * m["moving_rms_deg"]
        + overshoot_pen
        + static_flip_pen
        + moving_flip_pen
        + env_flip_pen
        + 50.0 * m["env_mean_jerk_deg"]
        - 0.65 * m["static_lock_pct"]
        - 0.60 * m["slow_sine_lock_pct"]
        - 0.30 * m["moving_lock_pct"]
        - 0.35 * m["env_lock_pct"]
    )


def main():
    parser = argparse.ArgumentParser(description="P Kontrolcu 8-Parametre Optuna TPE Optimizasyonu")
    parser.add_argument("trials_pos", nargs="?", type=int, default=None, help="Deneme sayisi (konumsal)")
    parser.add_argument("--trials", type=int, default=400, help="Optuna deneme sayisi")
    dob_group = parser.add_mutually_exclusive_group()
    dob_group.add_argument("--dob-on", action="store_true", help="Optimizasyonu DOB acik iken calistir")
    dob_group.add_argument("--dob-off", action="store_true", help="Optimizasyonu DOB kapali (Saf P) calistir")
    args = parser.parse_args()

    n_trials = args.trials_pos if args.trials_pos is not None else args.trials
    if args.dob_on:
        dob_enabled = True
    elif args.dob_off:
        dob_enabled = False
    else:
        dob_enabled = CONFIG.control.dob_enabled

    dob_label = "ACIK" if dob_enabled else "KAPALI"
    print("=" * 80, flush=True)
    print(f" P KONTROLCU 8-PARAMETRE OPTUNA TPE ({n_trials} DENEME, DOB={dob_label})", flush=True)
    print(f" Tesis: Backlash={CONFIG.actuator.backlash_deg:.2f} deg | Delay=3f (96 ms) | ZOH Tau={CONFIG.mount.servo_tau*1000:.1f} ms", flush=True)
    print("=" * 80, flush=True)

    baseline = {
        "kp_pan": CONFIG.control.kp_pan,
        "kp_tilt": CONFIG.control.kp_tilt,
        "deadband_pan_deg": CONFIG.control.deadband_pan_deg,
        "deadband_tilt_deg": CONFIG.control.deadband_tilt_deg,
        "alpha_filter": CONFIG.control.alpha_filter,
        "cmd_accel_pan_deg_s2": CONFIG.control.cmd_accel_pan_deg_s2,
        "cmd_accel_tilt_deg_s2": CONFIG.control.cmd_accel_tilt_deg_s2,
        "in_flight_damping": CONFIG.control.in_flight_damping,
    }

    cur = evaluate_p_params(baseline, dob_enabled=dob_enabled)
    cur_cost = compute_cost(cur)
    print(
        f"[MEVCUT CONFIG #0] cost={cur_cost:.2f} | env_rms={cur['env_rms_px']:.1f}px | "
        f"st_rms={cur['static_rms_deg']:.2f} deg | st_lock=%{cur['static_lock_pct']:.1f} | "
        f"st_flip=%{cur['static_flip_pct']:.2f} | c_over={cur['corner_overshoot_deg']:.2f} deg | "
        f"slow_lock=%{cur['slow_sine_lock_pct']:.1f}",
        flush=True,
    )
    print("-" * 80, flush=True)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "kp_pan": trial.suggest_float("kp_pan", 0.130, 0.240),
            "kp_tilt": trial.suggest_float("kp_tilt", 0.080, 0.200),
            "deadband_pan_deg": trial.suggest_float("deadband_pan_deg", 0.450, 1.000),
            "deadband_tilt_deg": trial.suggest_float("deadband_tilt_deg", 0.450, 1.000),
            "alpha_filter": trial.suggest_float("alpha_filter", 0.700, 0.980),
            "cmd_accel_pan_deg_s2": trial.suggest_float("cmd_accel_pan_deg_s2", 250.0, 700.0),
            "cmd_accel_tilt_deg_s2": trial.suggest_float("cmd_accel_tilt_deg_s2", 140.0, 400.0),
            "in_flight_damping": trial.suggest_float("in_flight_damping", 0.200, 0.900),
        }
        m = evaluate_p_params(params, dob_enabled=dob_enabled)
        cost = compute_cost(m)
        for k, v in m.items():
            if k != "scenarios":
                trial.set_user_attr(k, float(v))
        trial.set_user_attr("scenarios", m["scenarios"])
        return cost

    n_startup = recommended_startup_trials(8, n_trials)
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
    print(f" EN IYI 8 P KONTROLCU PARAMETRESI (DOB {dob_label}):", flush=True)
    for k, v in best.params.items():
        print(f"   - {k:24s}: {v:.4f} (eski: {baseline[k]:.4f})", flush=True)
    print("-" * 80, flush=True)
    print(" KARSILASTIRMA (MEVCUT vs OPTUNA YENI):", flush=True)
    print(f"   - TurretEnv RMS (20 tohum) : {cur['env_rms_px']:.2f} px   ->  {bm['env_rms_px']:.2f} px", flush=True)
    print(f"   - TurretEnv Kilit Orani    : %{cur['env_lock_pct']:.2f}    ->  %{bm['env_lock_pct']:.2f}", flush=True)
    print(f"   - Statik RMS (3 profil)    : {cur['static_rms_deg']:.2f} deg ->  {bm['static_rms_deg']:.2f} deg", flush=True)
    print(f"   - Statik Kilit Orani       : %{cur['static_lock_pct']:.1f}     ->  %{bm['static_lock_pct']:.1f}", flush=True)
    print(f"   - Statik Flip Orani        : %{cur['static_flip_pct']:.2f}    ->  %{bm['static_flip_pct']:.2f}", flush=True)
    print(f"   - Kose Overshoot           : {cur['corner_overshoot_deg']:.2f} deg ->  {bm['corner_overshoot_deg']:.2f} deg", flush=True)
    print(f"   - Basamak Overshoot        : {cur['step_overshoot_deg']:.2f} deg ->  {bm['step_overshoot_deg']:.2f} deg", flush=True)
    print(f"   - Yavas Suzulme RMS        : {cur['slow_sine_rms_deg']:.2f} deg ->  {bm['slow_sine_rms_deg']:.2f} deg", flush=True)
    print(f"   - Yavas Suzulme Kilit      : %{cur['slow_sine_lock_pct']:.1f}     ->  %{bm['slow_sine_lock_pct']:.1f}", flush=True)
    print(f"   - Hareketli RMS (2 profil) : {cur['moving_rms_deg']:.2f} deg ->  {bm['moving_rms_deg']:.2f} deg", flush=True)
    print(f"   - Hareketli Kilit Orani    : %{cur['moving_lock_pct']:.1f}     ->  %{bm['moving_lock_pct']:.1f}", flush=True)
    print(f"   - Hareketli Flip Orani     : %{cur['moving_flip_pct']:.2f}    ->  %{bm['moving_flip_pct']:.2f}", flush=True)
    for sc, vals in bm["scenarios"].items():
        old_v = cur["scenarios"][sc]
        print(
            f"     [{sc:16s}] RMS {old_v['rms_deg']:.2f}->{vals['rms_deg']:.2f} deg | "
            f"Lock %{old_v['lock_pct']:.1f}->%{vals['lock_pct']:.1f} | "
            f"Flip %{old_v['flip_pct']:.2f}->%{vals['flip_pct']:.2f} | "
            f"Over {old_v['overshoot_deg']:.2f}->{vals['overshoot_deg']:.2f} deg",
            flush=True,
        )
    print("=" * 80, flush=True)

    out_path = Path(__file__).resolve().parent / "p_optuna_results.json"
    result_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dob_enabled": dob_enabled,
        "plant": {
            "backlash_deg": CONFIG.actuator.backlash_deg,
            "latency_frames": 3,
            "latency_ms": 96.0,
            "servo_tau_s": CONFIG.mount.servo_tau,
        },
        "n_trials": n_trials,
        "best_trial_number": best.number,
        "baseline_cost": cur_cost,
        "best_cost": float(best.value),
        "baseline_params": baseline,
        "best_params": best.params,
        "metrics_comparison": {
            "baseline": cur,
            "optimized": dict(bm),
        },
    }
    out_path.write_text(json.dumps(result_data, indent=2), encoding="utf-8")
    print(f"[+] Kaydedildi: {out_path}", flush=True)


if __name__ == "__main__":
    main()
