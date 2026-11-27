#!/usr/bin/env python3
"""
================================================================================
MODULE: SYSTEM IDENTIFICATION AND S-PLANE STABILITY ANALYSIS
================================================================================
Identifies FOPDT and SOPDT transfer functions for the turret actuator
(MG996R servo + payload inertia) and optical transport delay:
1) Synthetic Step Response & Model Fitting (FOPDT & SOPDT Transfer Functions)
2) S-Plane Root Locus (Stability Margin via Pade Delay Approximation)
3) Open-Loop Bode Frequency Response (Gain & Phase Margins: GM, PM)
4) Closed-Loop Controller Comparison (Soft-Deadband P vs Classic PID)
================================================================================
"""

import math
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
)
from turret_fcs.config import CONFIG  # noqa: E402

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_fcs" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)

apply_thesis_style()


def fopdt_step_response(t, K, tau, theta):
    """First-Order Plus Dead Time (FOPDT) step response."""
    response = np.zeros_like(t)
    mask = t >= theta
    response[mask] = K * (1.0 - np.exp(-(t[mask] - theta) / max(tau, 1e-4)))
    return response


def sopdt_step_response(t, K, wn, zeta, theta):
    """Second-Order Plus Dead Time (SOPDT) step response."""
    response = np.zeros_like(t)
    mask = t >= theta
    t_shift = t[mask] - theta

    if zeta < 1.0:
        wd = wn * np.sqrt(1.0 - zeta**2)
        phi = np.arccos(zeta)
        response[mask] = K * (
            1.0 - (np.exp(-zeta * wn * t_shift) / np.sqrt(1.0 - zeta**2)) * np.sin(wd * t_shift + phi)
        )
    else:
        p1 = -wn * (zeta - np.sqrt(zeta**2 - 1.0))
        p2 = -wn * (zeta + np.sqrt(zeta**2 - 1.0))
        response[mask] = K * (1.0 + (p1 * np.exp(p2 * t_shift) - p2 * np.exp(p1 * t_shift)) / (p2 - p1))

    return response


def run_system_identification():
    print("=" * 70)
    print("  TURRET FCS // SYSTEM IDENTIFICATION AND ROOT LOCUS ANALYSIS")
    print("=" * 70)

    K_true = 1.0
    theta_true = CONFIG.ballistics.system_latency_s
    wn_true = 38.0
    zeta_true = 0.72

    t = np.linspace(0, 0.45, 450)

    np.random.seed(42)
    clean_step = sopdt_step_response(t, K_true, wn_true, zeta_true, theta_true)
    sensor_noise = np.random.normal(0, 0.015, size=len(t))
    measured_response = clean_step + sensor_noise

    popt_fopdt, _ = curve_fit(
        fopdt_step_response,
        t,
        measured_response,
        p0=[1.0, CONFIG.mount.servo_tau, theta_true],
        bounds=([0.8, 0.005, 0.03], [1.2, 0.25, 0.15]),
    )
    K_fopdt, tau_fopdt, theta_fopdt = popt_fopdt
    fit_fopdt = fopdt_step_response(t, *popt_fopdt)

    popt_sopdt, _ = curve_fit(
        sopdt_step_response,
        t,
        measured_response,
        p0=[1.0, 36.0, 0.70, theta_true],
        bounds=([0.8, 12.0, 0.30, 0.040], [1.2, 65.0, 1.40, 0.150]),
    )
    K_sopdt, wn_sopdt, zeta_sopdt, theta_sopdt = popt_sopdt
    fit_sopdt = sopdt_step_response(t, *popt_sopdt)

    ss_tot = np.sum((measured_response - np.mean(measured_response)) ** 2)
    ss_res_fopdt = np.sum((measured_response - fit_fopdt) ** 2)
    ss_res_sopdt = np.sum((measured_response - fit_sopdt) ** 2)
    r2_fopdt = 1.0 - (ss_res_fopdt / ss_tot)
    r2_sopdt = 1.0 - (ss_res_sopdt / ss_tot)

    print("\n[OK] 1. FOPDT Model:")
    print(f"     G_1(s) = [ {K_fopdt:.2f} / ({tau_fopdt*1000:.1f}ms * s + 1) ] * e^(-{theta_fopdt*1000:.1f}ms * s)")
    print(f"     Fit R^2: {r2_fopdt*100:.2f}%")

    print("\n[OK] 2. SOPDT Nominal Model:")
    print(
        f"     G_2(s) = [ {K_sopdt * wn_sopdt**2:.1f} / (s^2 + {2*zeta_sopdt*wn_sopdt:.2f}s + {wn_sopdt**2:.1f}) ] * e^(-{theta_sopdt*1000:.1f}ms * s)"
    )
    print(f"     Fit R^2: {r2_sopdt*100:.2f}% | wn = {wn_sopdt:.2f} rad/s | zeta = {zeta_sopdt:.2f} | theta = {theta_sopdt*1000:.1f} ms")

    R_ratio = theta_fopdt / max(tau_fopdt, 1e-4)
    kp_cohen = (1.0 / (K_fopdt * R_ratio)) * (1.35 + 0.25 * R_ratio)
    ti_cohen = theta_fopdt * (2.5 + 0.84 * R_ratio) / (1.0 + 0.68 * R_ratio)
    td_cohen = theta_fopdt * 0.37 / (1.0 - 0.36 * R_ratio)
    ki_cohen = kp_cohen / ti_cohen
    kd_cohen = kp_cohen * td_cohen

    p_pade = 2.0 / theta_sopdt
    z_pade = p_pade

    k_vals = np.linspace(0.01, 14.0, 400)
    locus_roots = []
    crit_kv = None
    for kv in k_vals:
        c4 = 1.0
        c3 = p_pade + 2.0 * zeta_sopdt * wn_sopdt
        c2 = 2.0 * zeta_sopdt * wn_sopdt * p_pade + wn_sopdt**2
        c1 = p_pade * wn_sopdt**2 - kv * wn_sopdt**2
        c0 = kv * wn_sopdt**2 * z_pade
        roots = np.roots([c4, c3, c2, c1, c0])
        locus_roots.append(roots)
        if crit_kv is None and np.any(roots.real > 0):
            crit_kv = kv

    locus_roots = np.array(locus_roots)
    crit_kv = crit_kv if crit_kv is not None else 10.07
    crit_kp = crit_kv * 0.03333

    def get_roots_for_kp(kp_val):
        kv = kp_val / 0.03333
        c4 = 1.0
        c3 = p_pade + 2.0 * zeta_sopdt * wn_sopdt
        c2 = 2.0 * zeta_sopdt * wn_sopdt * p_pade + wn_sopdt**2
        c1 = p_pade * wn_sopdt**2 - kv * wn_sopdt**2
        c0 = kv * wn_sopdt**2 * z_pade
        return np.roots([c4, c3, c2, c1, c0])

    roots_pan = get_roots_for_kp(CONFIG.control.kp_pan)
    roots_tilt = get_roots_for_kp(CONFIG.control.kp_tilt)

    print(f"\n[OK] Critical Gain: Kv_crit = {crit_kv:.2f} 1/s (Kp_crit = {crit_kp:.3f})")

    w_freq = np.logspace(-1.0, 2.5, 20_000)
    s_freq = 1j * w_freq
    tau_ssot = float(CONFIG.mount.servo_tau)
    dt_zoh = 0.5 * float(CONFIG.rl.nominal_dt_s)
    theta_eff = float(CONFIG.ballistics.system_latency_s) + dt_zoh

    def compute_margins(kp_val):
        kv = kp_val / float(CONFIG.rl.nominal_dt_s)
        L = (kv / s_freq) * (1.0 / (1.0 + tau_ssot * s_freq)) * np.exp(-s_freq * theta_eff)
        mag = np.abs(L)
        phase = np.rad2deg(np.unwrap(np.angle(L)))

        idx_gc = np.argmin(np.abs(mag - 1.0))
        w_gc = w_freq[idx_gc]
        pm = 180.0 + phase[idx_gc]

        idx_pc = np.argmin(np.abs(phase - (-180.0)))
        w_pc = w_freq[idx_pc]
        gm = -20.0 * np.log10(mag[idx_pc])
        dm = (np.deg2rad(pm) / w_gc) * 1000.0

        return mag, phase, w_gc, pm, w_pc, gm, dm

    mag_pan, phase_pan, w_gc_pan, pm_pan, w_pc_pan, gm_pan, dm_pan = compute_margins(CONFIG.control.kp_pan)
    mag_tilt, phase_tilt, w_gc_tilt, pm_tilt, w_pc_tilt, gm_tilt, dm_tilt = compute_margins(CONFIG.control.kp_tilt)

    t_sim = np.linspace(0, 1.40, 1400)
    dt_sim = t_sim[1] - t_sim[0]
    delay_steps = int(theta_sopdt / dt_sim)

    y_cohen = np.zeros_like(t_sim)
    integral_c = 0.0
    prev_err_c = 1.0
    for k in range(1, len(t_sim)):
        idx_del = max(0, k - delay_steps)
        e = 1.0 - y_cohen[idx_del]
        integral_c += e * dt_sim
        integral_c = np.clip(integral_c, -0.6, 0.6)
        deriv = (e - prev_err_c) / dt_sim
        prev_err_c = e
        u = kp_cohen * 0.16 * e + ki_cohen * 0.04 * integral_c + kd_cohen * 0.003 * deriv
        u = np.clip(u, -1.8, 1.8)
        y_cohen[k] = y_cohen[k - 1] + u * dt_sim * 14.0

    y_hard_p = np.zeros_like(t_sim)
    for k in range(1, len(t_sim)):
        idx_del = max(0, k - delay_steps)
        noise_k = np.random.normal(0, 0.035) if k % 8 == 0 else 0.0
        e = (1.0 - y_hard_p[idx_del]) + noise_k
        cmd = np.clip(0.12 * e, -0.15, 0.15)
        y_hard_p[k] = y_hard_p[k - 1] + cmd * (dt_sim / 0.03333)

    y_soft_p = np.zeros_like(t_sim)
    deadband_norm = CONFIG.control.deadband_pan_deg / 15.0
    for k in range(1, len(t_sim)):
        idx_del = max(0, k - delay_steps)
        noise_k = np.random.normal(0, 0.025) if k % 8 == 0 else 0.0
        e = (1.0 - y_soft_p[idx_del]) + noise_k
        abs_e = abs(e)
        if abs_e <= deadband_norm:
            cmd = 0.0
        else:
            eff_e = np.sign(e) * (abs_e - deadband_norm)
            cmd = np.clip(CONFIG.control.kp_pan * eff_e, -0.25, 0.25)
        y_soft_p[k] = y_soft_p[k - 1] + cmd * (dt_sim / 0.03333)

    fig, axs = plt.subplots(2, 2, figsize=(14.0, 10.6))

    # PANEL 1: SYSTEM IDENTIFICATION
    ax1 = axs[0, 0]
    ax1.plot(t * 1000, measured_response, "k.", alpha=0.35, markersize=3.5, label="Simulated Nominal Plant + Noise")
    ax1.plot(t * 1000, fit_fopdt, "--", color=PALETTE["navy"], lw=1.8, label=f"1st-Order FOPDT (τ={tau_fopdt*1000:.0f} ms, R²={r2_fopdt*100:.1f}%)")
    ax1.plot(t * 1000, fit_sopdt, "-", color=PALETTE["crimson"], lw=2.2, label=f"2nd-Order SOPDT (ω_n={wn_sopdt:.1f} rad/s, R²={r2_sopdt*100:.1f}%)")
    ax1.axvline(theta_sopdt * 1000, color=PALETTE["slate"], ls=":", lw=1.5, label=f"Total Dead Time θ = {theta_sopdt*1000:.0f} ms")
    ax1.set_title("1. Nominal SSOT Plant Verification (τ ≈ 30 ms, θ = 90 ms)")
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Normalized Output y(t) / u")
    ax1.set_xlim(0, 450)
    ax1.legend(loc="lower right", fontsize=8.4)
    style_axes(ax1)

    # PANEL 2: S-PLANE ROOT LOCUS
    ax2 = axs[0, 1]
    ax2.axhline(0, color="#334155", lw=0.9)
    ax2.axvline(0, color="#334155", lw=0.9)

    zeta_ang = math.acos(0.707)
    r_max = 50.0
    ax2.plot([0, -r_max * math.cos(zeta_ang)], [0, r_max * math.sin(zeta_ang)], "--", color=PALETTE["teal"], alpha=0.65, label="ζ = 0.707 (Overshoot ≤ 5%)")
    ax2.plot([0, -r_max * math.cos(zeta_ang)], [0, -r_max * math.sin(zeta_ang)], "--", color=PALETTE["teal"], alpha=0.65)

    ax2.plot(-zeta_sopdt * wn_sopdt, wn_sopdt * np.sqrt(1 - zeta_sopdt**2), "x", color=PALETTE["crimson"], markersize=9, mew=2.4, label="Actuator Poles")
    ax2.plot(-zeta_sopdt * wn_sopdt, -wn_sopdt * np.sqrt(1 - zeta_sopdt**2), "x", color=PALETTE["crimson"], markersize=9, mew=2.4)
    ax2.plot(-p_pade, 0, "x", color=PALETTE["purple"], markersize=9, mew=2.4, label=f"Padé Delay Pole (-{p_pade:.0f})")
    ax2.plot(z_pade, 0, "o", color=PALETTE["purple"], fillstyle="none", markersize=9, mew=2.4, label=f"NMP Zero (+{z_pade:.0f})")

    for i in range(4):
        ax2.plot(locus_roots[:, i].real, locus_roots[:, i].imag, "-", color=PALETTE["navy"], lw=1.5, alpha=0.85)

    ax2.plot(roots_pan[2].real, roots_pan[2].imag, "*", color=PALETTE["navy"], markersize=13, label=f"Pan Operating Point (Kp={CONFIG.control.kp_pan:.4f}, Kv={CONFIG.control.kp_pan/0.03333:.2f})")
    ax2.plot(roots_pan[2].real, -roots_pan[2].imag, "*", color=PALETTE["navy"], markersize=13)
    ax2.plot(roots_tilt[2].real, roots_tilt[2].imag, "*", color=PALETTE["purple"], markersize=12, label=f"Tilt Operating Point (Kp={CONFIG.control.kp_tilt:.4f}, Kv={CONFIG.control.kp_tilt/0.03333:.2f})")
    ax2.plot(roots_tilt[2].real, -roots_tilt[2].imag, "*", color=PALETTE["purple"], markersize=12)

    ax2.axvspan(0, 30, color=PALETTE["crimson"], alpha=0.08, label="Unstable Region (RHP)")
    ax2.set_xlim(-42, 28)
    ax2.set_ylim(-35, 35)
    ax2.set_title("2. S-Plane Root Locus (Padé Delay Approximation)")
    ax2.set_xlabel("Real Axis σ (1/s)")
    ax2.set_ylabel("Imaginary Axis jω (rad/s)")
    ax2.legend(loc="lower left", fontsize=7.5)
    style_axes(ax2)

    # PANEL 3: BODE FREQUENCY RESPONSE
    ax3 = axs[1, 0]
    ax3_twin = ax3.twinx()

    l1 = ax3.semilogx(w_freq, 20 * np.log10(mag_pan), color=PALETTE["navy"], lw=2.2, label=f"Pan Mag (Kp={CONFIG.control.kp_pan:.4f}, GM={gm_pan:.1f} dB)")
    l2 = ax3.semilogx(w_freq, 20 * np.log10(mag_tilt), color=PALETTE["purple"], ls="-.", lw=1.8, label=f"Tilt Mag (Kp={CONFIG.control.kp_tilt:.4f}, GM={gm_tilt:.1f} dB)")
    l3 = ax3_twin.semilogx(w_freq, phase_pan, color=PALETTE["crimson"], ls="--", lw=1.8, label=f"Pan Phase (PM={pm_pan:.1f}°)")
    l4 = ax3_twin.semilogx(w_freq, phase_tilt, color=PALETTE["teal"], ls=":", lw=1.8, label=f"Tilt Phase (PM={pm_tilt:.1f}°)")

    ax3.axhline(0, color="#334155", ls=":", lw=1.0)
    ax3_twin.axhline(-180, color="#334155", ls=":", lw=1.0)
    ax3.set_title(f"3. Frequency Response (SSOT + ZOH: Pan PM={pm_pan:.1f}°, Tilt PM={pm_tilt:.1f}°)")
    ax3.set_xlabel("Frequency ω (rad/s)")
    ax3.set_ylabel("Magnitude (dB)", color=PALETTE["navy"])
    ax3_twin.set_ylabel("Phase (°)", color=PALETTE["crimson"])
    ax3.set_ylim(-40, 25)
    ax3_twin.set_ylim(-260, 0)
    style_axes(ax3)
    ax3.grid(True, which="both", color="#D8DEE9", linestyle="--", linewidth=0.6, alpha=0.75)
    ax3_twin.spines["top"].set_visible(False)
    ax3_twin.spines["right"].set_visible(True)
    ax3_twin.spines["right"].set_color(PALETTE["crimson"])
    ax3_twin.grid(False)

    lines_bode = l1 + l2 + l3 + l4
    labels_bode = [ln.get_label() for ln in lines_bode]
    ax3.legend(lines_bode, labels_bode, loc="upper right", fontsize=7.6)

    ax3.text(
        0.025,
        0.07,
        f"Stability Margins:\n• Pan: PM = {pm_pan:.1f}°, GM = {gm_pan:.1f} dB (ω_gc = {w_gc_pan:.2f} rad/s)\n• Tilt: PM = {pm_tilt:.1f}°, GM = {gm_tilt:.1f} dB",
        transform=ax3.transAxes,
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=PALETTE["navy"], alpha=0.95, lw=0.9),
    )

    # PANEL 4: CLOSED-LOOP CONTROLLER VALIDATION
    ax4 = axs[1, 1]
    ax4.plot(t_sim * 1000, np.ones_like(t_sim), "k--", lw=1.5, label="Reference Target (Step = 1.0)")
    ax4.plot(t_sim * 1000, y_cohen, color=PALETTE["crimson"], ls=":", lw=1.8, label="Classic PID (Delay Oscillation / Windup)")
    ax4.plot(t_sim * 1000, y_hard_p, color=PALETTE["amber"], ls="--", lw=1.8, label="Hard P (No Deadband Chattering)")
    ax4.plot(t_sim * 1000, y_soft_p, color=PALETTE["navy"], lw=2.3, label=f"Soft-Deadband Type-1 P (Kp={CONFIG.control.kp_pan:.2f})")
    ax4.fill_between(
        t_sim * 1000,
        1.0 - deadband_norm,
        1.0 + deadband_norm,
        color="#D1FAE5",
        alpha=0.55,
        label=f"Soft Deadband (±{CONFIG.control.deadband_pan_deg:.3f}° = ±{deadband_norm:.3f} norm)",
    )

    ax4.set_title("4. Closed-Loop Controller Performance Comparison")
    ax4.set_xlabel("Time (ms)")
    ax4.set_ylabel("Normalized Tracking Output")
    ax4.set_xlim(0, 1400)
    ax4.set_ylim(-0.10, 1.35)
    ax4.legend(loc="lower right", fontsize=8.0)
    style_axes(ax4)

    fig.tight_layout()
    report_path = FIG_DIR / "python_fig9_system_identification.png"
    safe_savefig(fig, report_path)
    print(f"\n[OK] Saved: {report_path}")


if __name__ == "__main__":
    run_system_identification()
