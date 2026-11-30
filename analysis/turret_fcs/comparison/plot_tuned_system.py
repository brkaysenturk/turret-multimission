#!/usr/bin/env python3
"""
================================================================================
MODULE: SYSTEM DYNAMICS AND CONTROLLER SIMULATION PLOTTER (PLOT TUNED SYSTEM)
================================================================================
Generates analytical and closed-loop simulation figures directly from the
single-source-of-truth parameters in `turret_fcs.config.CONFIG`:
- Fig 1: 20 deg Step Response and Motor Control Effort (Pan & Tilt)
- Fig 2: Phase Plane Portrait (Asymptotic Convergence & Soft Deadband)
- Fig 3: Open-Loop Frequency Response and Stability Margins (Bode)
- Fig 4: Dynamic Multi-Axis Target Tracking (Pan & Tilt)
- Fig 5: Lissajous Figure-8 Airspace Patrol Coverage (2D & 3D)
- Fig 6: Ballistic Gravity Drop & Aerodynamic Drag Characteristics (RK4)
- Fig 7: Closed-Loop Stationary Target Lock Stability & Noise Rejection
- Fig 8: Maneuvering Target Tracking & CV Kalman Velocity Estimation
================================================================================
"""

import json
import math
import sys
from datetime import datetime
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
)
from turret_fcs.ballistics import compute_drag_constant, compute_rk4_super_elevation  # noqa: E402
from turret_fcs.config import CONFIG  # noqa: E402
from turret_fcs.kalman_filter import KalmanFilter  # noqa: E402
from turret_fcs.p_controller import PController  # noqa: E402

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_fcs" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)

apply_thesis_style()

COLOR_PRIMARY = PALETTE["navy"]
COLOR_REF = PALETTE["charcoal"]
COLOR_ACCENT = PALETTE["crimson"]
COLOR_ACTUATOR = PALETTE["amber"]
COLOR_TILT = PALETTE["purple"]
COLOR_TRACK = PALETTE["teal"]

# =========================================================================
# SSOT PARAMETERS (turret_fcs.config.CONFIG)
# =========================================================================
DT_FRAME = CONFIG.rl.nominal_dt_s
KP_PAN_FRAME = CONFIG.control.kp_pan
KV_PAN_CONTINUOUS = KP_PAN_FRAME / DT_FRAME
KP_TILT_FRAME = CONFIG.control.kp_tilt
KV_TILT_CONTINUOUS = KP_TILT_FRAME / DT_FRAME
MAX_OUTPUT_FRAME = CONFIG.control.max_output_deg
MAX_SLEW_VELOCITY = MAX_OUTPUT_FRAME / DT_FRAME
MAX_STEP_TILT_FRAME = CONFIG.actuator.max_step_tilt_deg
MAX_SLEW_TILT = MAX_STEP_TILT_FRAME / DT_FRAME
DEADBAND_PAN = CONFIG.control.deadband_pan_deg
DEADBAND_TILT = CONFIG.control.deadband_tilt_deg
TAPER_PAN = CONFIG.rl.taper_pan_deg
TAPER_TILT = CONFIG.rl.taper_tilt_deg
BACKLASH_DEG = CONFIG.actuator.backlash_deg
FX_OPTICS = CONFIG.optics.compute_fx()

TAU_SERVO = CONFIG.mount.servo_tau
LATENCY_SYSTEM = CONFIG.ballistics.system_latency_s
V0_PROJECTILE = CONFIG.ballistics.projectile_speed_mps
GRAVITY = CONFIG.ballistics.gravity_accel
DRAG_K = compute_drag_constant()

print("[*] Turret FCS Mathematical Model Parameters:")
print(f"    - Kp Pan (per frame): {KP_PAN_FRAME:.4f} deg/frame (Kv = {KV_PAN_CONTINUOUS:.2f} 1/s)")
print(f"    - Kp Tilt           : {KP_TILT_FRAME:.4f} deg/frame (Kv = {KV_TILT_CONTINUOUS:.2f} 1/s)")
print(f"    - Pan Slew Limit    : {MAX_OUTPUT_FRAME:.2f} deg/frame ({MAX_SLEW_VELOCITY:.1f} deg/s)")
print(f"    - Tilt Slew Limit   : {MAX_STEP_TILT_FRAME:.2f} deg/frame ({MAX_SLEW_TILT:.1f} deg/s)")
print(f"    - Soft Deadband Pan : {DEADBAND_PAN:.3f} deg | Tilt: {DEADBAND_TILT:.3f} deg | Backlash: {BACKLASH_DEG:.2f} deg")
print(f"    - Muzzle Velocity   : {V0_PROJECTILE:.1f} m/s | Drag k: {DRAG_K:.5f} 1/m")
print(f"    - Latency           : {LATENCY_SYSTEM * 1000:.0f} ms | Servo Lag: {TAU_SERVO * 1000:.0f} ms")


def _apply_centered_backlash(cmd_deg: float, prev_out_deg: float, bl: float = BACKLASH_DEG) -> float:
    if bl <= 0.0:
        return float(cmd_deg)
    half_bl = 0.5 * bl
    delta = cmd_deg - prev_out_deg
    if delta > half_bl:
        return cmd_deg - half_bl
    if delta < -half_bl:
        return cmd_deg + half_bl
    return prev_out_deg


# =========================================================================
# ANALYTICAL FREQUENCY RESPONSE (ZOH Half-Frame Lag + Delay + Servo Lag)
# =========================================================================
w_bode = np.logspace(-1, 2.5, 40_000)
s_bode = 1j * w_bode
_delay_factor = np.exp(-s_bode * LATENCY_SYSTEM) * np.exp(-s_bode * (0.5 * DT_FRAME)) / (1.0 + TAU_SERVO * s_bode)

L_bode = (KV_PAN_CONTINUOUS / s_bode) * _delay_factor
mag_db = 20.0 * np.log10(np.abs(L_bode))
phase_deg = np.degrees(np.unwrap(np.angle(L_bode)))

idx_gc = np.argmin(np.abs(mag_db))
w_gc = w_bode[idx_gc]
phase_at_gc = phase_deg[idx_gc]
pm_val = 180.0 + phase_at_gc

idx_pc = np.argmin(np.abs(phase_deg - (-180.0)))
w_pc = w_bode[idx_pc]
gm_val = -mag_db[idx_pc]

L_bode_tilt = (KV_TILT_CONTINUOUS / s_bode) * _delay_factor
mag_db_tilt = 20.0 * np.log10(np.abs(L_bode_tilt))
phase_deg_tilt = np.degrees(np.unwrap(np.angle(L_bode_tilt)))

idx_gc_tilt = np.argmin(np.abs(mag_db_tilt))
w_gc_tilt = w_bode[idx_gc_tilt]
phase_at_gc_tilt = phase_deg_tilt[idx_gc_tilt]
pm_val_tilt = 180.0 + phase_at_gc_tilt

idx_pc_tilt = np.argmin(np.abs(phase_deg_tilt - (-180.0)))
w_pc_tilt = w_bode[idx_pc_tilt]
gm_val_tilt = -mag_db_tilt[idx_pc_tilt]


# =========================================================================
# FIGURE 1: STEP RESPONSE AND MOTOR CONTROL EFFORT (PController + BACKLASH)
# =========================================================================
print("\n[*] Figure 1: Step Response and Motor Control Effort (Pan & Tilt)...")

dt_sim = 0.001
t_sim = np.arange(0, 2.5, dt_sim)
N_sim = len(t_sim)
step_deg = 20.0
delay_steps = int(LATENCY_SYSTEM / dt_sim)
frame_steps = max(1, int(round(DT_FRAME / dt_sim)))


def sim_step_response(axis="pan"):
    ctrl = PController()
    y_vec = np.zeros(N_sim)
    v_vec = np.zeros(N_sim)
    u_cmd_vec = np.zeros(N_sim)
    cmd_motor = 0.0
    lag_motor = 0.0
    curr_step = 0.0
    is_pan = axis == "pan"
    max_s_f = MAX_OUTPUT_FRAME if is_pan else MAX_STEP_TILT_FRAME

    for k in range(1, N_sim):
        if k % frame_steps == 0:
            idx_m = max(0, k - delay_steps)
            e = step_deg - y_vec[idx_m]
            up, ut = ctrl.compute_p(e if is_pan else 0.0, 0.0 if is_pan else e, dt=DT_FRAME)
            curr_step = np.clip(up if is_pan else ut, -max_s_f, max_s_f)
            cmd_motor += curr_step

        u_target = curr_step / DT_FRAME
        u_cmd_vec[k] = u_target
        lag_prev = lag_motor
        lag_motor += (1.0 - math.exp(-dt_sim / max(1e-4, TAU_SERVO))) * (cmd_motor - lag_motor)
        v_vec[k] = (lag_motor - lag_prev) / dt_sim
        y_vec[k] = _apply_centered_backlash(lag_motor, y_vec[k - 1], BACKLASH_DEG)

    return y_vec, u_cmd_vec


y_pan, u_pan = sim_step_response(axis="pan")
y_tilt, u_tilt = sim_step_response(axis="tilt")

lock_gate_deg = float(CONFIG.lock.gate_slow_deg)
lock_idx_pan = np.where(np.abs(y_pan - step_deg) <= lock_gate_deg)[0]
t_lock_pan = float(t_sim[lock_idx_pan[0]]) if len(lock_idx_pan) > 0 else float(t_sim[-1])

settle_band_pan = DEADBAND_PAN + 0.02 * step_deg  # 2% settling band above soft deadband equilibrium
settled_idx = np.where(np.abs(y_pan - step_deg) <= settle_band_pan)[0]
if len(settled_idx) > 0:
    idx_settle_pan = int(settled_idx[0])
else:
    idx_settle_pan = int(np.argmin(np.abs(y_pan - step_deg)))
t_settle_pan = float(t_sim[idx_settle_pan])
y_settle_pan = float(y_pan[idx_settle_pan])

overshoot_pan = max(0.0, (np.max(y_pan) - step_deg) / step_deg * 100.0)
ss_error_pan = float(step_deg - y_pan[-1])
ss_error_tilt = float(step_deg - y_tilt[-1])

settle_band_tilt = DEADBAND_TILT + 0.02 * step_deg
settled_tilt_idx = np.where(np.abs(y_tilt - step_deg) <= settle_band_tilt)[0]
t_settle_tilt = float(t_sim[settled_tilt_idx[0]]) if len(settled_tilt_idx) > 0 else float(t_sim[-1])

fig1, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(10.0, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.8, 1.2]}
)

ax1.plot(t_sim, np.full_like(t_sim, step_deg), "--", color=COLOR_REF, linewidth=1.5, label="Target Reference (20.0°)")
ax1.plot(t_sim, y_pan, color=COLOR_PRIMARY, linewidth=2.4, label=f"Pan Axis [Kp={KP_PAN_FRAME:.4f}, Slew={MAX_SLEW_VELOCITY:.1f}°/s]")
ax1.plot(t_sim, y_tilt, color=COLOR_TILT, linewidth=2.0, label=f"Tilt Axis [Kp={KP_TILT_FRAME:.4f}, Slew={MAX_SLEW_TILT:.1f}°/s]")
ax1.fill_between(
    t_sim,
    step_deg - DEADBAND_PAN,
    step_deg + DEADBAND_PAN,
    color="#D1FAE5",
    alpha=0.65,
    label=f"Pan Soft Deadband (±{DEADBAND_PAN:.3f}°)",
)
ax1.axhline(step_deg - DEADBAND_PAN, color=COLOR_TRACK, linestyle=":", linewidth=1.2)
ax1.axhline(step_deg + DEADBAND_PAN, color=COLOR_TRACK, linestyle=":", linewidth=1.2)
ax1.plot(t_settle_pan, y_settle_pan, "o", color=COLOR_PRIMARY, markersize=6.5, zorder=6)

annot_text = (
    f"Pan Lock Gate (±{lock_gate_deg:.2f}°): t = {t_lock_pan:.2f} s\n"
    f"Pan 2% Settling (w.r.t. DB): t = {t_settle_pan:.2f} s\n"
    f"Pan Overshoot: {overshoot_pan:.1f}% (PM = {pm_val:.1f}°)\n"
    f"Pan Slew Saturation: {MAX_SLEW_VELOCITY:.1f}°/s\n"
    f"Steady-State Error: {ss_error_pan:+.2f}° (Inside Deadband)\n"
    f"Deadband Command: 0.0°/s (Zero Chattering)"
)
ax1.annotate(
    annot_text,
    xy=(t_settle_pan, y_settle_pan),
    xytext=(0.95, 7.6),
    arrowprops=dict(arrowstyle="->", color=COLOR_PRIMARY, lw=1.4, shrinkA=2, shrinkB=4),
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor=COLOR_PRIMARY, alpha=0.96, lw=1.0),
    fontsize=8.8,
)

ax1.set_ylabel("Turret Angle (°)")
ax1.set_title("Closed-Loop Response to a 20° Step Error (Pan and Tilt Axes)", pad=10)
ax1.legend(loc="lower right", fontsize=8.8)
ax1.set_ylim(-1, 23)
style_axes(ax1)

ax2.plot(t_sim, u_pan, color=COLOR_ACTUATOR, linewidth=2.0, label=f"Pan Velocity Command (Sat: {MAX_SLEW_VELOCITY:.1f}°/s)")
ax2.plot(t_sim, u_tilt, color=COLOR_TILT, linestyle="--", linewidth=1.8, label=f"Tilt Velocity Command (Sat: {MAX_SLEW_TILT:.1f}°/s)")
ax2.axhline(MAX_SLEW_VELOCITY, color=COLOR_ACCENT, linestyle="--", linewidth=1.3, label=f"Pan Slew Limit (+{MAX_SLEW_VELOCITY:.1f}°/s)")
ax2.axhline(MAX_SLEW_TILT, color=COLOR_TILT, linestyle=":", linewidth=1.3, label=f"Tilt Slew Limit (+{MAX_SLEW_TILT:.1f}°/s)")
ax2.axhline(0, color="#334155", linestyle="-", linewidth=0.8, alpha=0.5)

ax2.annotate(
    "Deadband command = 0.0°/s\n(Zero Power / Vibration-Free Hold)",
    xy=(1.8, 0),
    xytext=(1.32, 24),
    arrowprops=dict(arrowstyle="->", color=COLOR_ACTUATOR, lw=1.3, shrinkA=2, shrinkB=4),
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFBEB", edgecolor=COLOR_ACTUATOR, alpha=0.96, lw=1.0),
    fontsize=8.8,
)

ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Angular Velocity (°/s)")
ax2.set_title("Motor Control Effort and Velocity Saturation", fontsize=10.8)
ax2.legend(loc="upper right", fontsize=8.5)
ax2.set_ylim(-8, 52)
style_axes(ax2)

fig1.tight_layout()
safe_savefig(fig1, FIG_DIR / "python_fig1_tuned_step_and_control_effort.png")


# =========================================================================
# FIGURE 2: PHASE PLANE PORTRAIT
# =========================================================================
print("[*] Figure 2: Phase Plane Portrait (Asymptotic Convergence)...")

fig2, ax_phase = plt.subplots(figsize=(8.6, 6.0))
initial_errors = [5.0, 10.0, 15.0, 20.0, -5.0, -10.0, -15.0, -20.0]

for idx_init, e_init in enumerate(initial_errors):
    e_vec = [e_init]
    de_vec = [0.0]
    e_curr = e_init
    de_curr = 0.0

    for _ in range(int(2.2 / dt_sim)):
        abs_ec = abs(e_curr)
        if abs_ec <= DEADBAND_PAN:
            cmd_p = 0.0
        else:
            eff = np.sign(e_curr) * (abs_ec - DEADBAND_PAN)
            cmd_p = np.clip(KP_PAN_FRAME * eff, -MAX_OUTPUT_FRAME, MAX_OUTPUT_FRAME)

        u = cmd_p / DT_FRAME
        dde = (1.0 / TAU_SERVO) * (-u - de_curr)
        de_curr += dde * dt_sim
        e_curr += de_curr * dt_sim
        e_vec.append(e_curr)
        de_vec.append(de_curr)

    lbl = "State Trajectories (e, de/dt)" if idx_init == 0 else None
    ax_phase.plot(e_vec, de_vec, color=COLOR_PRIMARY, linewidth=1.6, alpha=0.88, label=lbl)
    ax_phase.plot(e_init, 0.0, "o", color=COLOR_ACCENT, markersize=4.5)

ax_phase.axvspan(
    -DEADBAND_PAN, DEADBAND_PAN, color="#D1FAE5", alpha=0.65, label=f"Soft Deadband Zone (±{DEADBAND_PAN:.3f}°)"
)
ax_phase.axvline(0, color="#334155", linestyle="-", linewidth=0.8, alpha=0.55)
ax_phase.axhline(0, color="#334155", linestyle="-", linewidth=0.8, alpha=0.55)
ax_phase.axhline(
    MAX_SLEW_VELOCITY,
    color=COLOR_ACCENT,
    linestyle="--",
    linewidth=1.3,
    label=f"Velocity Saturation (±{MAX_SLEW_VELOCITY:.1f}°/s, asymptotic)",
)
ax_phase.axhline(-MAX_SLEW_VELOCITY, color=COLOR_ACCENT, linestyle="--", linewidth=1.3)

ax_phase.plot(0, 0, "k*", markersize=13, label="Equilibrium Origin (0, 0)")
ax_phase.set_xlabel("Angular Tracking Error e(t) (°)")
ax_phase.set_ylabel("Error Rate de/dt (°/s)")
ax_phase.set_title("Phase Plane Portrait (Asymptotic Convergence and Soft Deadband Damping)", pad=10)
ax_phase.legend(loc="upper right", fontsize=8.8)
ax_phase.set_xlim(-24, 24)
ax_phase.set_ylim(-55, 55)
ax_phase.text(
    0.015,
    0.03,
    "Trajectories start from rest (e0, 0); de/dt rises rapidly via servo acceleration.\n"
    f"Command saturation |cmd| = {MAX_OUTPUT_FRAME:.2f}°/frame -> {MAX_SLEW_VELOCITY:.1f}°/s (asymptotic).",
    transform=ax_phase.transAxes,
    fontsize=8.0,
    color=PALETTE["slate"],
)
style_axes(ax_phase)

fig2.tight_layout()
safe_savefig(fig2, FIG_DIR / "python_fig2_tuned_phase_plane_portrait.png")


# =========================================================================
# FIGURE 3: OPEN-LOOP FREQUENCY RESPONSE (BODE STABILITY ANALYSIS)
# =========================================================================
print("[*] Figure 3: Open-Loop Frequency Response and Stability Margins (Bode)...")

fig3, (ax_bode_m, ax_bode_p) = plt.subplots(2, 1, figsize=(9.8, 7.4), sharex=True)

ax_bode_m.semilogx(w_bode, mag_db, color=COLOR_PRIMARY, linewidth=2.2, label=f"Pan |L(jω)| (Kp={KP_PAN_FRAME:.4f}, GM={gm_val:.1f} dB)")
ax_bode_m.semilogx(w_bode, mag_db_tilt, color=COLOR_TILT, linestyle="-.", linewidth=2.0, label=f"Tilt |L(jω)| (Kp={KP_TILT_FRAME:.4f}, GM={gm_val_tilt:.1f} dB)")
ax_bode_m.axhline(0, color="#334155", linestyle="-", linewidth=0.9, alpha=0.6)
ax_bode_m.axvline(w_gc, color=COLOR_TRACK, linestyle="--", linewidth=1.4, label=f"Pan ω_gc = {w_gc:.2f} rad/s | Tilt ω_gc = {w_gc_tilt:.2f} rad/s")
ax_bode_m.plot(w_gc, 0.0, "o", color=COLOR_TRACK, markersize=6)
ax_bode_m.plot(w_gc_tilt, 0.0, "s", color=COLOR_TILT, markersize=5.5)

ax_bode_m.axvline(w_pc, color=COLOR_ACCENT, linestyle=":", linewidth=1.5, label=f"Phase Crossover ω_pc = {w_pc:.2f} rad/s")
ax_bode_m.plot(w_pc, -gm_val, "o", color=COLOR_ACCENT, markersize=6)
ax_bode_m.plot(w_pc_tilt, -gm_val_tilt, "s", color=COLOR_TILT, markersize=5.5)

ax_bode_m.annotate(
    f"Pan GM: {gm_val:.1f} dB | Tilt GM: {gm_val_tilt:.1f} dB\n(ω_pc = {w_pc:.2f} rad/s)",
    xy=(w_pc, -gm_val),
    xytext=(w_pc * 0.14, -gm_val - 17),
    arrowprops=dict(arrowstyle="->", color=COLOR_ACCENT, lw=1.3, shrinkA=2, shrinkB=4),
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor=COLOR_ACCENT, lw=1.0),
    fontsize=8.6,
)

ax_bode_m.set_ylabel("Magnitude (dB)")
ax_bode_m.set_title("Open-Loop Frequency Response (Bode Stability Analysis | Pan & Tilt + ZOH)", pad=10)
ax_bode_m.legend(loc="upper right", fontsize=8.4)
ax_bode_m.set_ylim(-45, 35)
style_axes(ax_bode_m)
ax_bode_m.grid(True, which="both", color="#D8DEE9", linestyle="--", linewidth=0.6, alpha=0.75)

ax_bode_p.semilogx(w_bode, phase_deg, color=COLOR_PRIMARY, linewidth=2.1, label=f"Pan Phase (PM = {pm_val:.1f}°)")
ax_bode_p.semilogx(w_bode, phase_deg_tilt, color=COLOR_TILT, linestyle=":", linewidth=2.0, label=f"Tilt Phase (PM = {pm_val_tilt:.1f}°, shared phase)")
ax_bode_p.axhline(-180, color=COLOR_ACCENT, linestyle="--", linewidth=1.3, label="Critical Stability Limit (-180°)")
ax_bode_p.axvline(w_gc, color=COLOR_TRACK, linestyle="--", linewidth=1.4)
ax_bode_p.axvline(w_gc_tilt, color=COLOR_TILT, linestyle=":", linewidth=1.3)
ax_bode_p.plot(w_gc, phase_at_gc, "o", color=COLOR_TRACK, markersize=6)
ax_bode_p.plot(w_gc_tilt, phase_at_gc_tilt, "s", color=COLOR_TILT, markersize=5.5)

ax_bode_p.annotate(
    f"Pan PM: {pm_val:.1f}° (ω_gc = {w_gc:.2f} rad/s)\nTilt PM: {pm_val_tilt:.1f}° (ω_gc = {w_gc_tilt:.2f} rad/s)",
    xy=(w_gc, phase_at_gc),
    xytext=(w_gc * 0.08, phase_at_gc + 32),
    arrowprops=dict(arrowstyle="->", color=COLOR_TRACK, lw=1.3, shrinkA=2, shrinkB=4),
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0FDFA", edgecolor=COLOR_TRACK, lw=1.0),
    fontsize=8.6,
)

ax_bode_p.text(
    0.025,
    0.29,
    f"Analytical Delay Model (Pan Kv = {KV_PAN_CONTINUOUS:.2f} 1/s, Tilt Kv = {KV_TILT_CONTINUOUS:.2f} 1/s)\n"
    f"• Transport Delay: {LATENCY_SYSTEM*1000:.0f} ms + ZOH (16.7 ms) | Servo Lag: {TAU_SERVO*1000:.0f} ms\n"
    f"• Pan: PM = {pm_val:.1f}°, GM = {gm_val:.1f} dB | Tilt: PM = {pm_val_tilt:.1f}°, GM = {gm_val_tilt:.1f} dB",
    transform=ax_bode_p.transAxes,
    fontsize=8.4,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFBEB", edgecolor=COLOR_ACTUATOR, alpha=0.96, lw=1.0),
)

ax_bode_p.set_xlabel("Frequency ω (rad/s)")
ax_bode_p.set_ylabel("Phase (°)")
ax_bode_p.legend(loc="lower left", fontsize=8.8)
ax_bode_p.set_ylim(-260, -30)
style_axes(ax_bode_p)
ax_bode_p.grid(True, which="both", color="#D8DEE9", linestyle="--", linewidth=0.6, alpha=0.75)

fig3.tight_layout()
plt.close(fig3)  # Redundant with MATLAB matlab_fig2_stability_bode_nyquist.png & matlab_fig4


# =========================================================================
# FIGURE 4: DYNAMIC TARGET TRACKING (MULTI-AXIS PAN & TILT RESPONSE)
# =========================================================================
print("[*] Figure 4: Dynamic Target Tracking (Multi-Axis P Controller)...")

t_dyn = np.arange(0, 6.0, dt_sim)
N_dyn = len(t_dyn)

target_pan_dyn = 12.0 * np.sin(2.0 * np.pi * 0.25 * t_dyn)
target_tilt_dyn = 5.0 * np.sin(2.0 * np.pi * 0.35 * t_dyn)


def sim_p_multiaxis_tracking():
    ctrl = PController()
    pos_p = np.zeros(N_dyn)
    pos_t = np.zeros(N_dyn)
    cmd_p = lag_p = 0.0
    cmd_t = lag_t = 0.0

    for k in range(1, N_dyn):
        if k % frame_steps == 0:
            idx_m = max(0, k - delay_steps)
            e_p = target_pan_dyn[idx_m] - pos_p[idx_m]
            e_t = target_tilt_dyn[idx_m] - pos_t[idx_m]
            dp, dt_c = ctrl.compute_p(e_p, e_t, dt=DT_FRAME)
            cmd_p += np.clip(dp, -MAX_OUTPUT_FRAME, MAX_OUTPUT_FRAME)
            cmd_t += np.clip(dt_c, -MAX_STEP_TILT_FRAME, MAX_STEP_TILT_FRAME)

        a_zoh = 1.0 - math.exp(-dt_sim / max(1e-4, TAU_SERVO))
        lag_p += a_zoh * (cmd_p - lag_p)
        lag_t += a_zoh * (cmd_t - lag_t)
        pos_p[k] = _apply_centered_backlash(lag_p, pos_p[k - 1], BACKLASH_DEG)
        pos_t[k] = _apply_centered_backlash(lag_t, pos_t[k - 1], BACKLASH_DEG)

    err_p = target_pan_dyn - pos_p
    err_t = target_tilt_dyn - pos_t
    return pos_p, pos_t, err_p, err_t


pos_p_dyn, pos_t_dyn, err_p_dyn, err_t_dyn = sim_p_multiaxis_tracking()

rms_p = np.sqrt(np.mean(err_p_dyn[int(1.0 / dt_sim):] ** 2))
rms_t = np.sqrt(np.mean(err_t_dyn[int(1.0 / dt_sim):] ** 2))

fig4, (ax_d1, ax_d2) = plt.subplots(
    2, 1, figsize=(10.0, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.3]}
)

ax_d1.plot(t_dyn, target_pan_dyn, "--", color=COLOR_PRIMARY, linewidth=1.6, alpha=0.8, label="Pan Target Trajectory (±12.0°, 0.25 Hz)")
ax_d1.plot(t_dyn, pos_p_dyn, color=COLOR_PRIMARY, linewidth=2.2, label="Pan Turret Angle")
ax_d1.plot(t_dyn, target_tilt_dyn, "--", color=COLOR_TILT, linewidth=1.6, alpha=0.8, label="Tilt Target Trajectory (±5.0°, 0.35 Hz)")
ax_d1.plot(t_dyn, pos_t_dyn, color=COLOR_TILT, linewidth=2.0, label="Tilt Turret Angle")
ax_d1.set_ylabel("Angle (°)")
ax_d1.set_title("Dynamic Target Tracking: Multi-Axis P Controller Response", pad=10)
ax_d1.legend(loc="upper center", ncol=2, fontsize=8.4)
ax_d1.set_ylim(-15.5, 20.5)
style_axes(ax_d1)

ax_d2.plot(t_dyn, err_p_dyn, color=COLOR_PRIMARY, linewidth=1.9, label=f"Pan Tracking Error e_pan(t) [RMS = {rms_p:.2f}°]")
ax_d2.plot(t_dyn, err_t_dyn, color=COLOR_TILT, linewidth=1.9, label=f"Tilt Tracking Error e_tilt(t) [RMS = {rms_t:.2f}°]")
ax_d2.fill_between(
    t_dyn,
    -DEADBAND_TILT,
    DEADBAND_TILT,
    color="#D1FAE5",
    alpha=0.55,
    label=f"Motor Deadband (±{DEADBAND_PAN:.3f}° Pan / ±{DEADBAND_TILT:.3f}° Tilt)",
)
ax_d2.axhline(DEADBAND_PAN, color=COLOR_TRACK, linestyle=":", linewidth=1.2, label=f"Pan Soft Deadband (±{DEADBAND_PAN:.3f}°)")
ax_d2.axhline(-DEADBAND_PAN, color=COLOR_TRACK, linestyle=":", linewidth=1.2)
ax_d2.axhline(0, color="#334155", linestyle="-", linewidth=0.8, alpha=0.5)

ax_d2.set_xlabel("Time (s)")
ax_d2.set_ylabel("Tracking Error (°)")
ax_d2.set_title("Axis Angular Tracking Errors and Deadband Envelope", fontsize=10.8)
ax_d2.legend(loc="upper right", fontsize=8.8)
_err_peak = float(max(np.max(np.abs(err_p_dyn)), np.max(np.abs(err_t_dyn))))
ax_d2.set_ylim(-1.25 * _err_peak, 1.25 * _err_peak)
ax_d2.text(
    0.015,
    0.03,
    f"Peak |error| = {_err_peak:.2f}° (auto-scaled to data)",
    transform=ax_d2.transAxes,
    fontsize=8.0,
    color=PALETTE["slate"],
)
style_axes(ax_d2)

fig4.tight_layout()
plt.close(fig4)  # Redundant with MATLAB matlab_fig6_simulink_mil_stateflow.png & python_fig10


# =========================================================================
# FIGURE 5: LISSAJOUS FIGURE-8 AIRSPACE PATROL COVERAGE MODEL
# =========================================================================
print("[*] Figure 5: Lissajous Figure-8 Airspace Patrol Model...")

T_pat = float(CONFIG.patrol.scan_period_sec)
t_pat = np.linspace(0, T_pat, 1000)
A_pan = float(CONFIG.patrol.scan_pan_amp)
A_tilt = float(CONFIG.patrol.scan_tilt_amp)
f_scan = 1.0 / T_pat

pan_pat = A_pan * np.sin(2.0 * np.pi * f_scan * t_pat)
tilt_pat = A_tilt * np.sin(4.0 * np.pi * f_scan * t_pat)

fig5 = plt.figure(figsize=(11.2, 5.5))

ax_pat1 = fig5.add_subplot(1, 2, 1)
ax_pat1.plot(pan_pat, tilt_pat, color=COLOR_PRIMARY, linewidth=2.2, label=f"Figure-8 Scan Path (T = {T_pat:.1f} s)")
ax_pat1.plot(pan_pat[0], tilt_pat[0], "o", color=COLOR_TRACK, markersize=8, label="Start / Center (0°, 0°)")
ax_pat1.plot(0, 0, "k+", markersize=13, mew=2.0, label="Boresight Center (90°, 90°)")
ax_pat1.axvspan(-A_pan, A_pan, color="#EFF6FF", alpha=0.5)
ax_pat1.axhspan(-A_tilt, A_tilt, color="#FFFBEB", alpha=0.45)
ax_pat1.set_xlabel("Pan Turret Angle (°)")
ax_pat1.set_ylabel("Tilt Turret Angle (°)")
ax_pat1.set_title("2D Search Envelope and Gimbal Path\n(1:2 Lissajous Figure-8 Trajectory)", pad=10)
ax_pat1.legend(loc="lower right", fontsize=8.4)
ax_pat1.set_xlim(-55, 55)
ax_pat1.set_ylim(-22, 22)
style_axes(ax_pat1)

ax_pat2 = fig5.add_subplot(1, 2, 2, projection="3d")
D_scan = 2.0
X_cone = D_scan * np.sin(np.radians(pan_pat))
Y_cone = D_scan * np.cos(np.radians(pan_pat)) * np.cos(np.radians(tilt_pat))
Z_cone = D_scan * np.sin(np.radians(tilt_pat))

ax_pat2.plot(X_cone, Y_cone, Z_cone, color=COLOR_TRACK, linewidth=2.2, label="Parametric Figure-8 (2 m)")
ax_pat2.scatter([0], [0], [0], color="k", s=55, label="Turret Origin")
ax_pat2.set_xlabel("X (m)", fontsize=9.5, labelpad=5)
ax_pat2.set_ylabel("Y (m)", fontsize=9.5, labelpad=8)
ax_pat2.set_zlabel("Z (m)", fontsize=9.5, labelpad=5)
ax_pat2.locator_params(axis="y", nbins=4)
ax_pat2.set_title(f"3D Parametric Search Trajectory\n({2*A_pan:.0f}° Pan × {2*A_tilt:.0f}° Tilt Coverage)", pad=10)
ax_pat2.view_init(elev=24, azim=42)
ax_pat2.legend(loc="upper left", fontsize=8.4)

fig5.tight_layout(pad=2.0)
safe_savefig(fig5, FIG_DIR / "python_fig3_tuned_lissajous_coverage.png")


# =========================================================================
# FIGURE 6: BALLISTIC CHARACTERISTICS (RK4 QUADRATIC DRAG vs VACUUM)
# =========================================================================
print("[*] Figure 6: Ballistic Gravity Drop Compensation (RK4 Drag, v0 = 10.0 m/s)...")

d_rng = np.linspace(0.5, 5.0, 120)
rk4_pairs = [compute_rk4_super_elevation(float(d), v0=V0_PROJECTILE, g=GRAVITY, k=DRAG_K) for d in d_rng]
theta_rk4 = np.array([p[0] for p in rk4_pairs])
t_rk4_ms = np.array([p[1] * 1000.0 for p in rk4_pairs])
theta_vac = np.degrees(0.5 * np.arcsin(np.clip((GRAVITY * d_rng) / (V0_PROJECTILE ** 2), 0.0, 0.999)))

theta_2m, t_2m_s = compute_rk4_super_elevation(2.0, v0=V0_PROJECTILE, g=GRAVITY, k=DRAG_K)
theta_5m, t_5m_s = compute_rk4_super_elevation(5.0, v0=V0_PROJECTILE, g=GRAVITY, k=DRAG_K)
t_2m_ms = t_2m_s * 1000.0
t_5m_ms = t_5m_s * 1000.0

fig6, ax_b1 = plt.subplots(figsize=(9.2, 5.3))
ax_b2 = ax_b1.twinx()

l1 = ax_b1.plot(d_rng, theta_rk4, color=COLOR_ACTUATOR, linewidth=2.3, label=f"RK4 Superelevation (k={DRAG_K:.4f} 1/m)")
l1v = ax_b1.plot(d_rng, theta_vac, ":", color=COLOR_ACTUATOR, alpha=0.75, linewidth=1.8, label="Vacuum Parabolic Reference (k=0)")
l2 = ax_b2.plot(d_rng, t_rk4_ms, "--", color=COLOR_PRIMARY, linewidth=2.0, label="RK4 Flight Time t_flight (ms)")

ax_b1.plot(2.0, theta_2m, "o", color=COLOR_ACCENT, markersize=6)
ax_b1.plot(5.0, theta_5m, "o", color=COLOR_ACCENT, markersize=6)

ax_b1.annotate(
    f"2.0 m (RK4): θ = {theta_2m:.2f}°\nt_flight = {t_2m_ms:.1f} ms",
    xy=(2.0, theta_2m),
    xytext=(0.85, 8.8),
    arrowprops=dict(arrowstyle="->", color=COLOR_ACTUATOR, lw=1.3, shrinkA=2, shrinkB=4),
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFBEB", edgecolor=COLOR_ACTUATOR, lw=1.0),
    fontsize=9.0,
)

ax_b1.annotate(
    f"5.0 m (RK4): θ = {theta_5m:.2f}°\nt_flight = {t_5m_ms:.1f} ms",
    xy=(5.0, theta_5m),
    xytext=(3.15, 14.3),
    arrowprops=dict(arrowstyle="->", color=COLOR_ACTUATOR, lw=1.3, shrinkA=2, shrinkB=4),
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFBEB", edgecolor=COLOR_ACTUATOR, lw=1.0),
    fontsize=9.0,
)

ax_b1.set_xlabel("Target Range (m)")
ax_b1.set_ylabel("Superelevation Angle (°)", color=COLOR_ACTUATOR)
ax_b2.set_ylabel("Time of Flight (ms)", color=COLOR_PRIMARY)
lines_b = l1 + l1v + l2
labels_b = [ln.get_label() for ln in lines_b]
ax_b1.legend(lines_b, labels_b, loc="upper left", fontsize=8.8)
ax_b1.set_title("Ballistic Gravity Drop and Aerodynamic Drag Compensation (RK4, v₀ = 10.0 m/s)", pad=10)
ax_b1.set_ylim(0, max(19.0, float(np.max(theta_rk4)) * 1.15))
ax_b2.set_ylim(0, max(780.0, float(np.max(t_rk4_ms)) * 1.36))
style_axes(ax_b1)
ax_b2.spines["top"].set_visible(False)
ax_b2.spines["right"].set_visible(True)
ax_b2.spines["right"].set_color(COLOR_PRIMARY)
ax_b2.grid(False)

fig6.tight_layout()
safe_savefig(fig6, FIG_DIR / "python_fig4_tuned_ballistic_characteristics.png")


# =========================================================================
# FIGURE 7: CLOSED-LOOP STATIONARY TARGET LOCK STABILITY & NOISE REJECTION
# =========================================================================
print("[*] Figure 7: Stationary Target Lock Stability and Noise Rejection Simulation...")

np.random.seed(101)
t_still = np.arange(0, 25.0, DT_FRAME)
N_still = len(t_still)

target_pan_const = 0.0
target_tilt_const = 0.0

pan_err_sim = np.zeros(N_still)
tilt_err_sim = np.zeros(N_still)
cmd_pan_sim = np.zeros(N_still)
is_locked_sim = np.zeros(N_still)

still_ctrl = PController()
cur_pan = 2.8
cur_tilt = 1.9
cmd_pan_acc = lag_pan_acc = cur_pan
cmd_tilt_acc = lag_tilt_acc = cur_tilt
alpha_zoh_frame = 1.0 - math.exp(-DT_FRAME / max(1e-4, TAU_SERVO))
lock_counter = 0

for i in range(N_still):
    meas_pan_err = (target_pan_const - cur_pan) + np.random.normal(0, 0.12)
    meas_tilt_err = (target_tilt_const - cur_tilt) + np.random.normal(0, 0.10)

    cmd_p, cmd_t = still_ctrl.compute_p(meas_pan_err, meas_tilt_err, dt=DT_FRAME)
    cmd_pan_acc += cmd_p
    cmd_tilt_acc += cmd_t
    lag_pan_acc += alpha_zoh_frame * (cmd_pan_acc - lag_pan_acc)
    lag_tilt_acc += alpha_zoh_frame * (cmd_tilt_acc - lag_tilt_acc)
    cur_pan = _apply_centered_backlash(lag_pan_acc, cur_pan, BACKLASH_DEG)
    cur_tilt = _apply_centered_backlash(lag_tilt_acc, cur_tilt, BACKLASH_DEG)

    if np.hypot(meas_pan_err, meas_tilt_err) <= CONFIG.lock.gate_slow_deg:
        lock_counter += 1
    else:
        lock_counter = max(0, lock_counter - 2)

    is_locked = 1 if lock_counter >= 5 else 0

    pan_err_sim[i] = meas_pan_err
    tilt_err_sim[i] = meas_tilt_err
    cmd_pan_sim[i] = cmd_p
    is_locked_sim[i] = is_locked

fig7, (ax_s1, ax_s2) = plt.subplots(
    2, 1, figsize=(10.0, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.6, 1.2]}
)

ax_s1.plot(t_still, pan_err_sim, color=COLOR_PRIMARY, linewidth=1.7, label="Pan Angular Tracking Error (°)")
ax_s1.plot(t_still, tilt_err_sim, color=COLOR_TILT, linewidth=1.7, label="Tilt Angular Tracking Error (°)")
ax_s1.fill_between(
    t_still,
    -CONFIG.lock.gate_slow_deg,
    CONFIG.lock.gate_slow_deg,
    color="#D1FAE5",
    alpha=0.55,
    label=f"Lock Gate (±{CONFIG.lock.gate_slow_deg:.2f}°)",
)
ax_s1.axhline(DEADBAND_PAN, color=COLOR_TRACK, linestyle=":", linewidth=1.2, label=f"Pan Soft Deadband (±{DEADBAND_PAN:.3f}°)")
ax_s1.axhline(-DEADBAND_PAN, color=COLOR_TRACK, linestyle=":", linewidth=1.2)
ax_s1.set_ylabel("Angular Error (°)")
ax_s1.set_title("Closed-Loop Stationary Target Lock Stability and Noise Rejection", pad=10)
ax_s1.legend(loc="upper right", fontsize=8.8)
ax_s1.set_ylim(-3.5, 3.5)
style_axes(ax_s1)

ax_s2.plot(t_still, cmd_pan_sim, color=COLOR_ACTUATOR, linewidth=1.6, label="Pan Motor Command (°/frame)")
ax_s2.fill_between(t_still, 0, is_locked_sim * 1.0, color="#10B981", alpha=0.30, label="TARGET LOCKED")
ax_s2.set_xlabel("Elapsed Time (s)")
ax_s2.set_ylabel("Command / Lock")
ax_s2.set_title("Control Effort and Lock Hysteresis (Zero Chattering Inside Deadband)", fontsize=10.8)
ax_s2.legend(loc="upper right", fontsize=8.8)
ax_s2.set_ylim(-1.5, 1.8)
style_axes(ax_s2)

fig7.tight_layout()
safe_savefig(fig7, FIG_DIR / "python_fig5_sim_still_lock.png")


# =========================================================================
# FIGURE 8: MANEUVERING TARGET TRACKING & KALMAN VELOCITY ESTIMATION
# =========================================================================
print("[*] Figure 8: Maneuvering Target Tracking and Kalman Estimation Simulation...")

np.random.seed(202)
t_dyn_sim = np.arange(0, 30.0, DT_FRAME)
N_dyn = len(t_dyn_sim)

true_vx = 320.0 * np.sin(2.0 * np.pi * 0.12 * t_dyn_sim) + 80.0 * np.sin(2.0 * np.pi * 0.35 * t_dyn_sim)
kalman_vx = np.zeros(N_dyn)
pan_err_dyn = np.zeros(N_dyn)
is_locked_dyn = np.zeros(N_dyn)

_kf = KalmanFilter(dt=DT_FRAME)
_dyn_ctrl = PController()
cur_target_x = 0.0
cur_turret_pan_deg = 0.0
cmd_dyn_acc = lag_dyn_acc = 0.0
cur_turret_pan_px = 0.0
ego_step_px = 0.0
lock_cnt_dyn = 0
alpha_zoh_dyn = 1.0 - math.exp(-DT_FRAME / max(1e-4, TAU_SERVO))
cx_opt = float(CONFIG.optics.default_width) / 2.0

for i in range(N_dyn):
    dt = DT_FRAME
    cur_target_x += true_vx[i] * dt
    prev_turret_px = cur_turret_pan_px
    rel_px = cur_target_x - cur_turret_pan_px
    meas_px_screen = cx_opt + rel_px + np.random.normal(0, 6.0)

    err_deg = math.degrees(math.atan2(meas_px_screen - cx_opt, FX_OPTICS))
    cmd_p, _ = _dyn_ctrl.compute_p(err_deg, 0.0, dt=dt)

    _kf_px, _kf_py, kf_vx, _kf_vy = _kf.update((meas_px_screen, 360.0), dt=dt, ego_dx=-ego_step_px)
    kalman_vx[i] = kf_vx

    cmd_dyn_acc += np.clip(cmd_p, -MAX_OUTPUT_FRAME, MAX_OUTPUT_FRAME)
    lag_dyn_acc += alpha_zoh_dyn * (cmd_dyn_acc - lag_dyn_acc)
    cur_turret_pan_deg = _apply_centered_backlash(lag_dyn_acc, cur_turret_pan_deg, BACKLASH_DEG)
    cur_turret_pan_px = math.tan(math.radians(cur_turret_pan_deg)) * FX_OPTICS
    ego_step_px = cur_turret_pan_px - prev_turret_px
    pan_err_dyn[i] = math.degrees(math.atan2(cur_target_x - cur_turret_pan_px, FX_OPTICS))

    if abs(pan_err_dyn[i]) <= CONFIG.lock.gate_slow_deg:
        lock_cnt_dyn += 1
    else:
        lock_cnt_dyn = max(0, lock_cnt_dyn - 1)

    is_locked_dyn[i] = 1 if lock_cnt_dyn >= 4 else 0

fig8, (ax_m1, ax_m2) = plt.subplots(
    2, 1, figsize=(10.0, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.4]}
)

ax_m1.plot(t_dyn_sim, true_vx, color=COLOR_REF, linewidth=1.5, linestyle="--", label="True Target Velocity (Image Plane, px/s)")
ax_m1.plot(t_dyn_sim, kalman_vx, color=COLOR_ACCENT, linewidth=2.0, label="CV Kalman Estimated Velocity (vx)")
ax_m1.axhline(0, color="#64748B", linestyle=":", linewidth=0.8)
ax_m1.set_ylabel("Target Velocity (px/s)")
ax_m1.set_title("Maneuvering Target Tracking and CV Kalman Velocity Estimation", pad=10)
ax_m1.legend(loc="upper right", fontsize=8.8)
ax_m1.set_ylim(-480, 480)
style_axes(ax_m1)

ax_m2.plot(t_dyn_sim, pan_err_dyn, color=COLOR_PRIMARY, linewidth=1.8, label="Pan Angular Tracking Error (°)")
ax_m2.fill_between(
    t_dyn_sim,
    -CONFIG.lock.gate_slow_deg,
    CONFIG.lock.gate_slow_deg,
    color="#D1FAE5",
    alpha=0.55,
    label=f"Lock Gate (±{CONFIG.lock.gate_slow_deg:.2f}°)",
)
ax_m2.fill_between(t_dyn_sim, 0, is_locked_dyn * 2.0, color="#10B981", alpha=0.25, label="Continuous Lock Intervals")
ax_m2.axhline(0, color="#64748B", linestyle=":", linewidth=0.8)
ax_m2.set_xlabel("Time (s)")
ax_m2.set_ylabel("Pan Error (°)")
ax_m2.set_title("Tracking Accuracy and Lock Stability Under Dynamic Maneuvers", fontsize=10.8)
ax_m2.legend(loc="upper right", fontsize=8.8)
_peak8 = float(np.max(np.abs(pan_err_dyn)))
ax_m2.set_ylim(-1.15 * _peak8, 1.15 * _peak8)
ax_m2.text(
    0.015,
    0.03,
    f"Peak |pan error| = {_peak8:.1f}° (auto-scaled); RMS = {np.sqrt(np.mean(pan_err_dyn ** 2)):.1f}°",
    transform=ax_m2.transAxes,
    fontsize=8.0,
    color=PALETTE["slate"],
)
style_axes(ax_m2)

fig8.tight_layout()
plt.close(fig8)  # Redundant with MATLAB matlab_fig6_simulink_mil_stateflow.png & python_fig10


# =========================================================================
# METRICS.JSON EXPORT
# =========================================================================
metrics_dict = {
    "system": "Turret FCS",
    "timestamp": datetime.now().strftime("%Y-%m-%d"),
    "control": {
        "kp_pan_frame": KP_PAN_FRAME,
        "kp_tilt_frame": CONFIG.control.kp_tilt,
        "kv_pan_continuous_1_s": KV_PAN_CONTINUOUS,
        "kv_tilt_continuous_1_s": CONFIG.control.kp_tilt / DT_FRAME,
        "deadband_pan_deg": DEADBAND_PAN,
        "deadband_tilt_deg": DEADBAND_TILT,
        "taper_pan_deg": TAPER_PAN,
        "taper_tilt_deg": TAPER_TILT,
        "max_output_frame_deg": MAX_OUTPUT_FRAME,
        "max_slew_velocity_deg_s": MAX_SLEW_VELOCITY,
        "max_step_tilt_deg": MAX_STEP_TILT_FRAME,
        "max_slew_velocity_tilt_deg_s": MAX_SLEW_TILT,
        "crossover_freq_w_gc_rad_s": round(float(w_gc), 2),
        "phase_margin_pm_deg": round(float(pm_val), 1),
        "phase_crossover_w_pc_rad_s": round(float(w_pc), 2),
        "gain_margin_gm_db": round(float(gm_val), 1),
        "tilt_crossover_freq_w_gc_rad_s": round(float(w_gc_tilt), 2),
        "tilt_phase_margin_pm_deg": round(float(pm_val_tilt), 1),
        "tilt_phase_crossover_w_pc_rad_s": round(float(w_pc_tilt), 2),
        "tilt_gain_margin_gm_db": round(float(gm_val_tilt), 1),
        "bode_theoretical_exact_model": {
            "model_description": (
                f"Analytical L(s): exact pure delay ({LATENCY_SYSTEM*1000:.1f} ms) + "
                f"ZOH half-frame ({0.5*DT_FRAME*1000:.1f} ms) + 1st-order servo lag (tau = {TAU_SERVO*1000:.1f} ms)"
            ),
            "crossover_freq_w_gc_rad_s": round(float(w_gc), 2),
            "phase_margin_pm_deg": round(float(pm_val), 1),
            "phase_crossover_w_pc_rad_s": round(float(w_pc), 2),
            "gain_margin_gm_db": round(float(gm_val), 1),
            "tilt_crossover_freq_w_gc_rad_s": round(float(w_gc_tilt), 2),
            "tilt_phase_margin_pm_deg": round(float(pm_val_tilt), 1),
            "tilt_gain_margin_gm_db": round(float(gm_val_tilt), 1),
        },
        "lock_entry_time_20deg_s": round(float(t_lock_pan), 2),
        "settling_time_20deg_s": round(float(t_settle_pan), 2),
        "overshoot_pct": round(float(overshoot_pan), 1),
    },
    "ballistics": {
        "projectile_speed_v0_mps": V0_PROJECTILE,
        "gravity_mps2": GRAVITY,
        "drag_constant_k": round(float(DRAG_K), 6),
        "superelevation_2m_deg": round(float(theta_2m), 3),
        "flight_time_2m_ms": round(float(t_2m_ms), 2),
        "superelevation_5m_deg": round(float(theta_5m), 3),
        "flight_time_5m_ms": round(float(t_5m_ms), 2),
    },
    "hardware_dynamics": {
        "servo_tau_s": TAU_SERVO,
        "system_latency_s": LATENCY_SYSTEM,
        "sampling_fps": 30.0,
        "sampling_dt_s": round(float(DT_FRAME), 5),
    },
    "settling": {
        "pan_lock_entry_s_20deg": round(float(t_lock_pan), 2),
        "pan_settle_s_20deg": round(float(t_settle_pan), 2),
        "tilt_settle_s_20deg": round(float(t_settle_tilt), 2),
        "pan_overshoot_pct_20deg": round(float(overshoot_pan), 1),
        "pan_ss_error_deg": round(float(ss_error_pan), 2),
        "tilt_ss_error_deg": round(float(ss_error_tilt), 2),
    },
}

metrics_path = FIG_DIR / "metrics.json"
with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics_dict, f, indent=2, ensure_ascii=False)

print(f"\n[+] Numerical metrics exported: {metrics_path}")
for p in sorted(FIG_DIR.glob("python_fig*.png")):
    print(f"    -> {p.name}")
