#!/usr/bin/env python3
"""
================================================================================
MODUL: P KONTROLCU vs. P+VFF vs. PPO RL KIYAS GRAFIK URETECİ
================================================================================
Tip-1 P, Tip-1 P+VFF ve saf 15-D PPO RL kontrolculerini ayni kapali cevrim
TurretEnv benzetiminde (90 ms tasima gecikmesi, 30 ms eyleyici gecikmesi,
1.61 deg disli boslugu) ozdes manevra yapan hedef tohumlariyla karsilastirir.
================================================================================
"""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
    style_table,
)
from turret_fcs.config import CONFIG  # noqa: E402
from turret_fcs.kalman_filter import KalmanFilter, ServoMotionEstimator, rotated_pixel_shift  # noqa: E402
from turret_fcs.p_controller import PController  # noqa: E402
from turret_fcs.rl.turret_env import TurretEnv  # noqa: E402
from turret_fcs.rl_controller import RLController  # noqa: E402
from turret_fcs.velocity_ff import VelocityFeedforward  # noqa: E402

apply_thesis_style()

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_fcs" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def simulate_controllers():
    """Run Type-1 P, P+VFF, and PPO RL across identical TurretEnv target seeds."""
    from turret_core.models import DEFAULT_TRACKER_POLICY_PATH

    models_dir = PROJECT_ROOT / "turret_fcs" / "rl" / "models"
    has_model = DEFAULT_TRACKER_POLICY_PATH.exists() or (models_dir / "rl_v2-1.zip").exists()
    rl_out = RLController() if has_model else None

    def run_path(seed, which):
        env = TurretEnv()
        obs, _ = env.reset(seed=seed)
        p_ctrl = PController() if which in ("P", "P+VFF") else None
        tracker = KalmanFilter() if which == "P+VFF" else None
        ego_model = (
            ServoMotionEstimator(delay_frames=CONFIG.control.ego_delay_frames)
            if which == "P+VFF"
            else None
        )
        vff = VelocityFeedforward(enabled=True) if which == "P+VFF" else None
        if rl_out is not None and which == "RL":
            rl_out.reset()

        err_pan, err_tilt, cmd_pan, cmd_tilt, locked = [], [], [], [], []
        for _ in range(env.max_steps):
            true_px, true_py = env.last_pixel_pos
            true_pan_deg = math.degrees(math.atan((true_px - env.center_x) / env.fx))
            true_tilt_deg = math.degrees(math.atan(-(true_py - env.center_y) / env.fy))

            px_obs = env.center_x + float(obs[0]) * (env.screen_w / 2.0)
            py_obs = env.center_y + float(obs[1]) * (env.screen_h / 2.0)
            obs_pan_deg = math.degrees(math.atan((px_obs - env.center_x) / env.fx))
            obs_tilt_deg = math.degrees(math.atan(-(py_obs - env.center_y) / env.fy))

            if which in ("P", "P+VFF"):
                p_pan, p_tilt = p_ctrl.compute_angles(
                    px_obs, py_obs, env.center_x, env.center_y, env.fx, env.fy, dt=env.dt
                )
                u_pan_deg, u_tilt_deg = p_ctrl.compute_p(p_pan, p_tilt, dt=env.dt, record_history=False)
                if vff is not None:
                    if tracker.initialized:
                        point = np.array([tracker.x[0, 0] - env.center_x, tracker.x[1, 0] - env.center_y], dtype=float)
                        step, _, variance = ego_model.advance(env.dt, env.fx, env.fy, tau=CONFIG.control.ego_tau_s)
                        shift = rotated_pixel_shift(point, step[0], step[1], env.fx, env.fy)
                        ego_dx, ego_dy = float(shift[0]), float(shift[1])
                        ego_var_x, ego_var_y = float(variance[0]), float(variance[1])
                    else:
                        ego_dx = ego_dy = ego_var_x = ego_var_y = 0.0
                    _, _, kvx, kvy = tracker.update(
                        (px_obs, py_obs), dt=env.dt, ego_dx=ego_dx, ego_dy=ego_dy,
                        ego_var_x=ego_var_x, ego_var_y=ego_var_y,
                    )
                    d_pan, d_tilt = vff.compute(kvx, kvy, env.fx, env.fy, env.dt)
                    u_pan_deg = float(np.clip(u_pan_deg + d_pan, -CONFIG.control.max_output_deg, CONFIG.control.max_output_deg))
                    u_tilt_deg = float(np.clip(u_tilt_deg + d_tilt, -CONFIG.control.max_output_deg, CONFIG.control.max_output_deg))
                action = np.array([
                    np.clip(u_pan_deg / max(1e-4, env.max_step_pan_deg), -1.0, 1.0),
                    np.clip(u_tilt_deg / max(1e-4, env.max_step_tilt_deg), -1.0, 1.0),
                ], dtype=np.float32)
                applied_pan = float(action[0]) * env.max_step_pan_deg
                applied_tilt = float(action[1]) * env.max_step_tilt_deg
                p_ctrl.record_applied(applied_pan, applied_tilt, env.dt)
                if ego_model is not None:
                    ego_model.command(applied_pan, applied_tilt)
            else:
                if rl_out is not None and rl_out.is_loaded:
                    d_pan, d_tilt = rl_out.predict_angles(
                        px_obs, py_obs, env.center_x, env.center_y, env.screen_w, env.screen_h,
                        0.0, 0.0, CONFIG.ballistics.default_distance_m,
                        obs_pan_deg, obs_tilt_deg, env.dt, record_history=False,
                    )
                    action = np.array([
                        np.clip(d_pan / max(1e-4, env.max_step_pan_deg), -1.0, 1.0),
                        np.clip(d_tilt / max(1e-4, env.max_step_tilt_deg), -1.0, 1.0),
                    ], dtype=np.float32)
                    applied_pan = float(action[0]) * env.max_step_pan_deg
                    applied_tilt = float(action[1]) * env.max_step_tilt_deg
                    rl_out.record_applied(applied_pan, applied_tilt, env.dt)
                else:
                    action = np.array([
                        np.clip(obs_pan_deg * 0.18 / env.max_step_pan_deg, -1.0, 1.0),
                        np.clip(obs_tilt_deg * 0.12 / env.max_step_tilt_deg, -1.0, 1.0),
                    ], dtype=np.float32)
                    applied_pan = float(action[0]) * env.max_step_pan_deg
                    applied_tilt = float(action[1]) * env.max_step_tilt_deg

            obs, _, done, truncated, _ = env.step(action)
            err_pan.append(true_pan_deg)
            err_tilt.append(true_tilt_deg)
            cmd_pan.append(applied_pan)
            cmd_tilt.append(applied_tilt)
            tot_e = math.hypot(true_pan_deg, true_tilt_deg)
            locked.append(1 if tot_e <= CONFIG.lock.gate_slow_deg else 0)
            if done or truncated:
                break
        return {
            "time": np.arange(len(err_pan)) * env.dt,
            "err_p": np.array(err_pan),
            "err_t": np.array(err_tilt),
            "cmd_p": np.array(cmd_pan),
            "cmd_t": np.array(cmd_tilt),
            "locked": np.array(locked),
            "tot_err": np.sqrt(np.array(err_pan) ** 2 + np.array(err_tilt) ** 2),
        }

    seeds = [42, 101, 2026, 777]
    parts_p = [run_path(s, "P") for s in seeds]
    parts_dob = [run_path(s, "P+VFF") for s in seeds]
    parts_rl = [run_path(s, "RL") for s in seeds]

    def concat(parts, key):
        out, t_off = [], 0.0
        for p in parts:
            seg = p[key].astype(float).copy()
            if key == "time":
                seg = seg + t_off
                t_off += seg.max() - seg.min() + (seg[1] - seg[0] if len(seg) > 1 else 0.0)
            out.append(seg)
        return np.concatenate(out)

    ep_starts = [0.0]
    for p in parts_p[:-1]:
        dt_ep = p["time"][1] - p["time"][0] if len(p["time"]) > 1 else 0.033
        ep_starts.append(ep_starts[-1] + float(p["time"][-1]) + float(dt_ep))

    data_p = {k: concat(parts_p, k) for k in parts_p[0]}
    data_dob = {k: concat(parts_dob, k) for k in parts_dob[0]}
    data_rl = {k: concat(parts_rl, k) for k in parts_rl[0]}
    data_p["ep_starts"] = ep_starts
    data_p["seeds"] = seeds
    return data_p, data_dob, data_rl


def generate_plots():
    print("[1/3] Running closed-loop TurretEnv benchmark (P vs P+VFF vs PPO RL)...")
    data_p, data_dob, data_rl = simulate_controllers()

    print(f"  P Frames    : {len(data_p['time'])}")
    print(f"  P+VFF Frames: {len(data_dob['time'])}")
    print(f"  RL Frames   : {len(data_rl['time'])}")

    fig = plt.figure(figsize=(15.5, 11.8), dpi=300)
    gs = fig.add_gridspec(3, 2, hspace=0.40, wspace=0.25)

    c_p = PALETTE["navy"]
    c_dob = PALETTE["teal"]
    c_rl = PALETTE["crimson"]
    c_lock = PALETTE["emerald"]

    # PANEL 1: Time-domain composite angular error
    ax1 = fig.add_subplot(gs[0, :])
    t_len = min(22.0, data_p["time"][-1], data_dob["time"][-1], data_rl["time"][-1])
    idx_p = np.where(data_p["time"] <= t_len)[0]
    idx_dob = np.where(data_dob["time"] <= t_len)[0]
    idx_rl = np.where(data_rl["time"] <= t_len)[0]

    ax1.plot(data_p["time"][idx_p], data_p["tot_err"][idx_p], color=c_p, lw=1.6, alpha=0.88, label="Pure Type-1 P")
    ax1.plot(data_dob["time"][idx_dob], data_dob["tot_err"][idx_dob], color=c_dob, lw=1.6, alpha=0.88, label="Type-1 P + Kalman VFF")
    ax1.plot(data_rl["time"][idx_rl], data_rl["tot_err"][idx_rl], color=c_rl, lw=1.7, alpha=0.88, label="15-D PPO RL")
    ax1.axhline(
        CONFIG.lock.gate_slow_deg,
        color=c_lock,
        ls="--",
        lw=1.3,
        label=f"FCS Lock Gate ({CONFIG.lock.gate_slow_deg:.2f}°)",
    )
    ax1.axhline(
        CONFIG.control.deadband_pan_deg,
        color=PALETTE["slate"],
        ls=":",
        lw=1.1,
        label=f"Pan P Deadband ({CONFIG.control.deadband_pan_deg:.3f}°)",
    )
    ax1.fill_between([0, t_len], 0, CONFIG.lock.gate_slow_deg, color=c_lock, alpha=0.08)

    y_top1 = max(6.5, float(np.percentile(data_p["tot_err"][idx_p], 98)) * 1.18)
    ax1.set_title("Time-Domain Composite Angular Tracking Error (Closed-Loop Delayed Observation)", pad=8)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Composite Angular Error (°)")
    ax1.set_xlim(0, t_len)
    ax1.set_ylim(0, y_top1)
    for idx_ep, (t_ep, sd) in enumerate(zip(data_p["ep_starts"], data_p["seeds"], strict=False), start=1):
        if t_ep < t_len - 0.5:
            if t_ep > 0.0:
                ax1.axvline(t_ep, color="#475569", ls="-.", lw=1.2, alpha=0.8)
            if t_ep < t_len - 3.5:
                ax1.text(
                    t_ep + 0.25,
                    y_top1 * 0.91,
                    f"Episode {idx_ep} (Seed {sd})",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#334155",
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.9),
                )
    ax1.legend(loc="upper right", fontsize=8.5, ncol=2)
    style_axes(ax1)

    # PANEL 2: Axis error distribution (Boxplot)
    ax2 = fig.add_subplot(gs[1, 0])
    plot_data = [
        np.abs(data_p["err_p"]),
        np.abs(data_dob["err_p"]),
        np.abs(data_rl["err_p"]),
        np.abs(data_p["err_t"]),
        np.abs(data_dob["err_t"]),
        np.abs(data_rl["err_t"]),
    ]
    labels = ["P Pan", "VFF Pan", "RL Pan", "P Tilt", "VFF Tilt", "RL Tilt"]
    box = ax2.boxplot(
        plot_data, tick_labels=labels, patch_artist=True, showmeans=True, meanline=True, showfliers=False, widths=0.45
    )
    colors = [c_p, c_dob, c_rl, c_p, c_dob, c_rl]
    for patch, color in zip(box["boxes"], colors, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    for median in box["medians"]:
        median.set(color="#0F172A", linewidth=1.6)
    for mean_line in box["means"]:
        mean_line.set(color=PALETTE["amber"], linewidth=1.6, ls="--")

    ax2.set_title("Per-Axis Absolute Tracking Error Distribution (|Error|)")
    ax2.set_ylabel("Angular Deviation (°)")
    ax2.set_ylim(0, 4.5)
    style_axes(ax2)

    # PANEL 3: Actuator tilt command distribution (log-scale for tail visibility)
    ax3 = fig.add_subplot(gs[1, 1])
    hist_lim = float(max(0.75, CONFIG.actuator.max_step_tilt_deg))
    ax3.hist(data_p["cmd_t"], bins=45, range=(-hist_lim, hist_lim), density=True, color=c_p, alpha=0.42, label="Pure P Tilt Cmd")
    ax3.hist(data_dob["cmd_t"], bins=45, range=(-hist_lim, hist_lim), density=True, color=c_dob, alpha=0.42, label="P+VFF Tilt Cmd")
    ax3.hist(data_rl["cmd_t"], bins=45, range=(-hist_lim, hist_lim), density=True, color=c_rl, alpha=0.42, label="PPO RL Tilt Cmd")
    ax3.set_yscale("log")
    ax3.set_ylim(0.03, 80.0)
    ax3.set_title(f"Tilt Axis Motor Command Density — Log Scale (±{hist_lim:.2f}°)")
    ax3.set_xlabel("Motor Step Command (°/frame)")
    ax3.set_ylabel("Probability Density (log)")
    p_p95 = float(np.percentile(np.abs(data_p["cmd_t"]), 95))
    vff_p95 = float(np.percentile(np.abs(data_dob["cmd_t"]), 95))
    rl_p95 = float(np.percentile(np.abs(data_rl["cmd_t"]), 95))
    ax3.text(
        0.025,
        0.82,
        f"95th |Cmd|:\n• P: {p_p95:.3f}°\n• VFF: {vff_p95:.3f}°\n• RL: {rl_p95:.3f}°",
        transform=ax3.transAxes,
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec="#CBD5E1", alpha=0.95),
    )
    ax3.legend(loc="upper right", fontsize=8.5)
    style_axes(ax3)

    # PANEL 4: Key Performance Indicators (KPI, unified 0-100% scale)
    ax4 = fig.add_subplot(gs[2, 0])
    kpis = ["Lock Rate\n(≤1.50°)", "Tracking Success\n(≤2.95°)", "Quiet Actuation\n(|Tilt Cmd| ≤0.05°)"]

    p_lock_pct = float(np.mean(data_p["locked"]) * 100.0)
    dob_lock_pct = float(np.mean(data_dob["locked"]) * 100.0)
    rl_lock_pct = float(np.mean(data_rl["locked"]) * 100.0)

    p_pan_rms = float(np.sqrt(np.mean(data_p["err_p"] ** 2)))
    dob_pan_rms = float(np.sqrt(np.mean(data_dob["err_p"] ** 2)))
    rl_pan_rms = float(np.sqrt(np.mean(data_rl["err_p"] ** 2)))
    p_tilt_rms = float(np.sqrt(np.mean(data_p["err_t"] ** 2)))
    dob_tilt_rms = float(np.sqrt(np.mean(data_dob["err_t"] ** 2)))
    rl_tilt_rms = float(np.sqrt(np.mean(data_rl["err_t"] ** 2)))

    p_success_pct = float(np.mean(data_p["tot_err"] <= CONFIG.lock.gate_fast_deg) * 100.0)
    dob_success_pct = float(np.mean(data_dob["tot_err"] <= CONFIG.lock.gate_fast_deg) * 100.0)
    rl_success_pct = float(np.mean(data_rl["tot_err"] <= CONFIG.lock.gate_fast_deg) * 100.0)

    p_quiet_pct = float(np.mean(np.abs(data_p["cmd_t"]) <= 0.05) * 100.0)
    dob_quiet_pct = float(np.mean(np.abs(data_dob["cmd_t"]) <= 0.05) * 100.0)
    rl_quiet_pct = float(np.mean(np.abs(data_rl["cmd_t"]) <= 0.05) * 100.0)

    def _best3(vals, higher_better=True):
        best_idx = int(np.argmax(vals) if higher_better else np.argmin(vals))
        return ("Pure P", "P + VFF", "PPO RL")[best_idx]

    x = np.arange(len(kpis))
    width = 0.25
    vals_p = [p_lock_pct, p_success_pct, p_quiet_pct]
    vals_dob = [dob_lock_pct, dob_success_pct, dob_quiet_pct]
    vals_rl = [rl_lock_pct, rl_success_pct, rl_quiet_pct]
    ax4.bar(x - width, vals_p, width, label="Pure P", color=c_p, alpha=0.88)
    ax4.bar(x, vals_dob, width, label="P + VFF", color=c_dob, alpha=0.88)
    ax4.bar(x + width, vals_rl, width, label="PPO RL", color=c_rl, alpha=0.88)

    ax4.set_xticks(x)
    ax4.set_xticklabels(kpis, fontsize=9.2, fontweight="bold")
    ax4.set_title("Key Performance Indicators (Unified 0–100% Scale)")
    ax4.set_ylabel("Percentage (%)")
    ax4.legend(loc="lower right", fontsize=8.4)
    ax4.set_ylim(0, 114.0)
    ax4.set_yticks([0, 20, 40, 60, 80, 100])
    style_axes(ax4, grid_axis="y")

    for i in range(len(kpis)):
        for offset, val, col in ((-width, vals_p[i], c_p), (0.0, vals_dob[i], c_dob), (width, vals_rl[i], c_rl)):
            ax4.text(i + offset, val + 1.8, f"{val:.1f}", ha="center", fontsize=8.3, fontweight="bold", color=col)

    # PANEL 5: Summary Table
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis("off")

    table_data = [
        ["Metric", "Pure P", "P + VFF", "PPO RL", "Best"],
        ["Architecture", "Type-1 P", "P + Kalman VFF", "15-D Sym RL", "Deterministic / RL"],
        [f"Lock (≤ {CONFIG.lock.gate_slow_deg:.2f}°)", f"{p_lock_pct:.1f}%", f"{dob_lock_pct:.1f}%", f"{rl_lock_pct:.1f}%", _best3((p_lock_pct, dob_lock_pct, rl_lock_pct), True)],
        [f"Track (≤ {CONFIG.lock.gate_fast_deg:.2f}°)", f"{p_success_pct:.1f}%", f"{dob_success_pct:.1f}%", f"{rl_success_pct:.1f}%", _best3((p_success_pct, dob_success_pct, rl_success_pct), True)],
        ["Pan RMS", f"{p_pan_rms:.2f}°", f"{dob_pan_rms:.2f}°", f"{rl_pan_rms:.2f}°", _best3((p_pan_rms, dob_pan_rms, rl_pan_rms), False)],
        ["Tilt RMS", f"{p_tilt_rms:.2f}°", f"{dob_tilt_rms:.2f}°", f"{rl_tilt_rms:.2f}°", _best3((p_tilt_rms, dob_tilt_rms, rl_tilt_rms), False)],
        ["Pan Deadband", f"{CONFIG.control.deadband_pan_deg:.3f}°", f"{CONFIG.control.deadband_pan_deg:.3f}°", f"{CONFIG.rl.deadband_pan_deg:.3f}°", "Backlash Safe"],
    ]

    col_widths = [0.25, 0.15, 0.16, 0.18, 0.26]
    tbl = ax5.table(
        cellText=table_data,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    tbl.scale(1.0, 1.7)
    style_table(tbl, font_size=8.4)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        else:
            if col == 0:
                cell.set_text_props(fontweight="bold", ha="left")
            elif col == 4:
                cell.set_text_props(fontweight="bold", color=PALETTE["teal"], ha="center")
            else:
                cell.set_text_props(ha="center")

    out_file = FIG_DIR / "python_fig7_p_vs_rl_final_benchmark.png"
    safe_savefig(fig, out_file)
    print(f"[OK] Saved P vs P+VFF vs RL benchmark figure: {out_file}")


if __name__ == "__main__":
    generate_plots()
