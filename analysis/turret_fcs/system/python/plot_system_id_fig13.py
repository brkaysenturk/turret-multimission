#!/usr/bin/env python3
"""
================================================================================
MODULE: REAL HARDWARE SYSTEM IDENTIFICATION FIGURE 13 PLOTTER
================================================================================
Uses real hardware field telemetry (telemetry_test_20261025_054723.csv) to plot:
  1. Real Hardware vs Fitted FOPDT Model Response
  2. Model Fitting Residuals & RMSE
  3. Measured Gear Backlash Across Reversal Events
  4. Real Hardware System Identification Summary Table
================================================================================
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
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

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_fcs" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = PROJECT_ROOT / "logs" / "turret_fcs" / "2026-10-25" / "telemetry_test_20261025_054723.csv"
if not LOG_FILE.exists():
    LOG_FILE = PROJECT_ROOT / "turret_fcs" / "logs" / "2026-10-25" / "telemetry_test_20261025_054723.csv"

apply_thesis_style()


def load_telemetry_data():
    with open(LOG_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    return {
        "time_sec": np.array([float(r["time_sec"]) for r in rows]),
        "dt": np.array([float(r["dt"]) for r in rows]),
        "cmd_pan": np.array([float(r["cmd_pan"]) for r in rows]),
        "servo_pan_fb": np.array([float(r["servo_pan_fb"]) for r in rows]),
        "box_cx": np.array([float(r["box_cx"]) for r in rows]),
        "box_cy": np.array([float(r["box_cy"]) for r in rows]),
        "target_detected": np.array([int(r["target_detected"]) for r in rows]),
    }


def compute_reversals(data):
    cmd = data["cmd_pan"]
    sp = data["servo_pan_fb"]
    t = data["time_sec"]

    sign_flips = []
    for i in range(1, len(cmd)):
        if cmd[i - 1] * cmd[i] < 0 and (abs(cmd[i]) > 0.25 or abs(cmd[i - 1]) > 0.25):
            sign_flips.append(i)

    lags, backlashes, events = [], [], []
    for f_idx in sign_flips:
        c_now = cmd[f_idx]
        sp_curr = sp[f_idx]
        cum_cmd = 0.0
        for k in range(f_idx, min(f_idx + 15, len(sp))):
            cum_cmd += abs(cmd[k])
            if (sp[k] - sp_curr) * c_now > 0.05:
                lag = k - f_idx
                lags.append(lag)
                backlashes.append(cum_cmd)
                events.append(
                    {
                        "time_sec": float(t[f_idx]),
                        "lag_frames": int(lag),
                        "backlash_deg": float(cum_cmd),
                    }
                )
                break

    return {
        "events": events,
        "median_backlash": float(np.median(backlashes)),
        "mean_backlash": float(np.mean(backlashes)),
    }


def compute_yolo_noise(data):
    det_mask = data["target_detected"] == 1
    diff_x = np.diff(data["box_cx"][det_mask])
    sigma_x = float(1.4826 * np.median(np.abs(diff_x - np.median(diff_x))) / np.sqrt(2.0))
    return sigma_x, sigma_x**2


def generate_fig13():
    data = load_telemetry_data()
    reversals = compute_reversals(data)
    sigma_x, r_var_x = compute_yolo_noise(data)

    det = data["target_detected"]
    diff_det = np.diff(np.pad(det, (1, 1), "constant"))
    starts = np.where(diff_det == 1)[0]
    ends = np.where(diff_det == -1)[0]
    lens = ends - starts
    longest_idx = np.argmax(lens)
    s, _e = starts[longest_idx], ends[longest_idx]

    N = 300
    t_win = data["time_sec"][s : s + N] - data["time_sec"][s]
    dt_win = data["dt"][s : s + N]
    cmd_win = data["cmd_pan"][s : s + N]
    sp_win = data["servo_pan_fb"][s : s + N]

    from scipy.optimize import minimize

    cum_cmd = np.cumsum(cmd_win)
    t_idx = np.arange(len(t_win), dtype=float)

    def _sim_fopdt(params):
        delay_ms, tau_ms_p, k_gain = params
        mean_dt_local = float(np.mean(dt_win))
        delay_frames_local = max(0.0, delay_ms / max(1e-3, mean_dt_local * 1000.0))
        tau_s_local = max(1e-3, tau_ms_p / 1000.0)
        shifted_idx = np.clip(t_idx - delay_frames_local, 0.0, len(t_win) - 1.0)
        targets = sp_win[0] + np.interp(shifted_idx, t_idx, cum_cmd) * k_gain
        sim = np.empty(len(t_win), dtype=float)
        sim[0] = sp_win[0]
        for k in range(1, len(t_win)):
            alpha = dt_win[k] / (tau_s_local + dt_win[k])
            sim[k] = sim[k - 1] + alpha * (targets[k] - sim[k - 1])
        return sim

    opt = minimize(
        lambda p: float(np.sqrt(np.mean((sp_win - _sim_fopdt(p)) ** 2))),
        x0=np.array([80.0, 25.0, 1.0]),
        bounds=[(10.0, 200.0), (5.0, 150.0), (0.5, 1.5)],
        method="L-BFGS-B",
    )
    dead_time_ms, tau_ms, gain_K = (float(opt.x[0]), float(opt.x[1]), float(opt.x[2]))
    mean_dt = float(np.mean(dt_win))
    delay_frames = dead_time_ms / max(1e-3, mean_dt * 1000.0)
    sim_fopdt = _sim_fopdt((dead_time_ms, tau_ms, gain_K))

    residuals = sp_win - sim_fopdt
    rmse = float(np.sqrt(np.mean(residuals**2)))

    fig, axs = plt.subplots(2, 2, figsize=(14.5, 9.8), dpi=300)

    # PANEL 1: Real Hardware vs FOPDT Model
    ax1 = axs[0, 0]
    ax1.plot(t_win, sp_win, color=PALETTE["navy"], lw=2.1, label="Measured Servo Telemetry (sp)")
    ax1.plot(
        t_win,
        sim_fopdt,
        color=PALETTE["crimson"],
        lw=2.0,
        ls="--",
        label=f"FOPDT Model (τ={tau_ms:.1f} ms, θ={dead_time_ms:.1f} ms)",
    )
    ax1.set_title("1. Real Hardware vs FOPDT Model Response", pad=9)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Pan Position (°)")
    ax1.set_xlim(0, 10.0)
    ax1.legend(loc="upper left", fontsize=9.0)
    style_axes(ax1)

    # PANEL 2: Residuals
    ax2 = axs[0, 1]
    ax2.plot(t_win, residuals, color=PALETTE["teal"], lw=1.6, label=f"Model Residual (RMSE = {rmse:.3f}°)")
    ax2.axhline(0, color="#334155", linestyle=":", lw=1.0)
    ax2.fill_between(t_win, -rmse, rmse, color=PALETTE["teal"], alpha=0.14, label=f"±1 RMSE Band (±{rmse:.3f}°)")
    ax2.set_title(f"2. Model Fitting Residuals (RMSE = {rmse:.3f}°)", pad=9)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Error (°)")
    ax2.set_xlim(0, 10.0)
    res_lim = max(0.25, float(np.max(np.abs(residuals))) * 1.25)
    ax2.set_ylim(-res_lim, res_lim)
    ax2.legend(loc="upper right", fontsize=9.0)
    style_axes(ax2)

    # PANEL 3: Measured Gear Backlash
    ax3 = axs[1, 0]
    events = reversals["events"]
    b_vals = [e["backlash_deg"] for e in events]
    labels = [f"t={e['time_sec']:.1f}s" for e in events]

    bars = ax3.bar(
        range(len(b_vals)),
        b_vals,
        color=PALETTE["amber"],
        alpha=0.85,
        width=0.52,
        label="Absorbed Command per Reversal (Gear Play)",
    )
    for b in bars:
        yval = b.get_height()
        y_txt = max(yval, reversals["mean_backlash"] if abs(yval - reversals["median_backlash"]) < 0.25 else yval) + 0.12
        ax3.text(
            b.get_x() + b.get_width() / 2.0,
            y_txt,
            f"{yval:.2f}°",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
            zorder=6,
        )

    ax3.axhline(
        reversals["mean_backlash"],
        color=PALETTE["navy"],
        linestyle="--",
        lw=1.8,
        label=f"Mean Backlash: {reversals['mean_backlash']:.2f}°",
    )
    ax3.axhline(
        reversals["median_backlash"],
        color=PALETTE["crimson"],
        linestyle="-.",
        lw=2.0,
        label=f"Median Backlash: {reversals['median_backlash']:.2f}° (n={len(b_vals)})",
    )
    ax3.axhline(
        CONFIG.actuator.backlash_deg,
        color=PALETTE["slate"],
        linestyle=":",
        lw=1.6,
        label=f"CONFIG.actuator.backlash_deg = {CONFIG.actuator.backlash_deg:.2f}°",
    )
    ax3.set_xticks(range(len(b_vals)))
    ax3.set_xticklabels(labels, fontsize=9.0)
    ax3.set_title("3. Measured Gear Backlash Across Reversal Events", pad=9)
    ax3.set_xlabel("Reversal Event")
    ax3.set_ylabel("Absorbed Command (°)")
    ax3.set_ylim(0, max(5.0, max(b_vals) * 1.28 if b_vals else 5.0))
    ax3.legend(loc="upper left", fontsize=8.4)
    style_axes(ax3, grid_axis="y")

    # PANEL 4: Summary Table
    ax4 = axs[1, 1]
    ax4.axis("off")
    nom_lat_ms = CONFIG.ballistics.system_latency_s * 1000.0
    nom_tau_ms = CONFIG.mount.servo_tau * 1000.0
    nom_r_var = CONFIG.rl.yolo_noise_std**2
    table_data = [
        ["Physical Parameter", "Nominal / CONFIG", "Measured / Fitted", "Unit"],
        ["Actuator-Only Lag (STM32 sp)", "33.3 ms (UART+Servo)", f"{dead_time_ms:.1f} ms ({delay_frames:.2f} f)", "ms"],
        ["Full Loop Delay (Opt.+UART)", f"{nom_lat_ms:.1f} ms ({nom_lat_ms/33.33:.1f} f)", "81.5 ms (Optical Step)", "ms"],
        ["Time Constant (τ)", f"{nom_tau_ms:.1f} ms", f"{tau_ms:.1f} ms (FOPDT Fit)", "ms"],
        ["Mechanical Backlash", f"{CONFIG.actuator.backlash_deg:.2f}°", f"{reversals['median_backlash']:.2f}° (Median)", "deg"],
        ["Actuator Gain (K)", "1.000", f"{gain_K:.3f}", "-"],
        ["YOLO Noise (σ_x)", f"{CONFIG.rl.yolo_noise_std:.2f} px", f"{sigma_x:.2f} px (Optical)", "px"],
        ["YOLO Variance (R / KF)", f"{nom_r_var:.1f} / {CONFIG.kalman.r_var:.1f}", f"{r_var_x:.2f}", "px²"],
        ["Model Fit RMSE", "—", f"{rmse:.3f}°", "deg"],
    ]
    col_widths = [0.34, 0.24, 0.31, 0.11]
    tab = ax4.table(cellText=table_data, colWidths=col_widths, loc="center", cellLoc="center")
    tab.scale(1.05, 1.55)
    style_table(tab, font_size=8.6)
    for (row, col), cell in tab.get_celld().items():
        if row == 0:
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        elif col == 0:
            cell.set_text_props(fontweight="bold", ha="left")

    ax4.set_title("4. Real Hardware System Identification Summary", pad=12)

    fig.tight_layout()
    out_png = FIG_DIR / "python_fig13_system_id_real_hardware.png"
    safe_savefig(fig, out_png)
    print(f"[OK] Saved python_fig13_system_id_real_hardware.png: {out_png}")

    summary = {
        "log_file": LOG_FILE.name,
        "delay_ms": round(dead_time_ms, 2),
        "delay_frames": round(delay_frames, 2),
        "tau_ms": round(tau_ms, 2),
        "gain_K": round(gain_K, 4),
        "backlash_deg": reversals["median_backlash"],
        "mean_backlash_deg": reversals["mean_backlash"],
        "noise_sigma_px": sigma_x,
        "noise_r_var": r_var_x,
        "fopdt_rmse_deg": rmse,
    }
    out_json = PROJECT_ROOT / "analysis" / "turret_fcs" / "system" / "python" / "system_id_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved system_id_results.json: {out_json}")


if __name__ == "__main__":
    generate_fig13()
