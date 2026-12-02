#!/usr/bin/env python3
"""
Turret FCS — Coklu Katman Sim-to-Real Capraz Ortusturme (Offline):
  1) SSOT 1. derece ZOH analitik adim yaniti
  2) Python dogrusal olmayan bitki (90 ms gecikme + 1.61 deg backlash + 0.10 deg kuantizasyon)
  3) Gercek saha telemetrisi (2026-11-02 CSV) hata ve zamanlama dagilimi karsilastirmasi
"""
import csv
import json
import math
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.thesis_style import PALETTE, apply_thesis_style, safe_savefig, style_axes  # noqa: E402
from turret_fcs.config import CONFIG  # noqa: E402
from turret_fcs.p_controller import PController  # noqa: E402


def _centered_backlash(cmd: float, prev_out: float, bl: float) -> float:
    half = 0.5 * bl
    if cmd - prev_out > half:
        return cmd - half
    if prev_out - cmd > half:
        return cmd + half
    return prev_out


def main() -> None:
    apply_thesis_style()
    ssot_path = PROJECT_ROOT / "analysis" / "turret_fcs" / "system" / "matlab" / "ssot_params.json"
    ssot = json.loads(ssot_path.read_text(encoding="utf-8"))

    # 1. Analytical ZOH vs Nonlinear Python Plant (10 deg step)
    dt_f = float(ssot["plant"]["ts_s"])
    tau_s = float(CONFIG.mount.servo_tau)
    delay_f = max(1, int(round(float(ssot["plant"]["theta_s"]) / dt_f)))
    bl_deg = float(CONFIG.actuator.backlash_deg)
    q_deg = float(CONFIG.actuator.servo_deadband_deg)
    alpha_zoh = 1.0 - math.exp(-dt_f / max(1e-4, tau_s))

    t_vec = np.arange(0.0, 2.5, dt_f)
    n_steps = len(t_vec)

    # Layer A: Linear ZOH plant (no backlash/quantization)
    y_lin = np.zeros(n_steps)
    cmd_l = lag_l = 0.0
    kp_pan = float(CONFIG.control.kp_pan)
    for k in range(1, n_steps):
        idx_d = max(0, k - delay_f)
        e = 10.0 - y_lin[idx_d]
        step = np.clip(kp_pan * e, -CONFIG.actuator.max_step_pan_deg, CONFIG.actuator.max_step_pan_deg)
        cmd_l += step
        lag_l += alpha_zoh * (cmd_l - lag_l)
        y_lin[k] = lag_l

    # Layer B: Nonlinear Python plant (backlash + quant + soft deadband)
    ctrl = PController()
    y_nl = np.zeros(n_steps)
    cmd_n = lag_n = 0.0
    for k in range(1, n_steps):
        idx_d = max(0, k - delay_f)
        e = 10.0 - y_nl[idx_d]
        dp, _ = ctrl.compute_p(e, 0.0, dt=dt_f)
        cmd_n += float(dp)
        q_cmd = round(cmd_n / q_deg) * q_deg
        lag_n += alpha_zoh * (q_cmd - lag_n)
        y_nl[k] = _centered_backlash(lag_n, y_nl[k - 1], bl_deg)

    # Layer C: Field Telemetry (2026-11-02)
    csv_candidates = sorted(
        p for p in (PROJECT_ROOT / "logs" / "turret_fcs").rglob("telemetry_test_20261102_*.csv")
        if "_events" not in p.name
    )
    csv_path = csv_candidates[-1]
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        rows = list(csv.DictReader(f))
    det = [r for r in rows if int(float(r.get("target_detected", 0) or 0)) == 1]
    f_err_p = np.array([abs(float(r["angular_err_pan"])) for r in det])
    f_err_t = np.array([abs(float(r["angular_err_tilt"])) for r in det])
    f_rad = np.hypot(f_err_p, f_err_t)
    f_dt_ms = np.array([float(r["dt"]) * 1000.0 for r in det])

    fig, axs = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Panel A: Step overlay (Linear ZOH vs Nonlinear Python Plant)
    axs[0].plot(t_vec, np.full_like(t_vec, 10.0), "k--", lw=1.2, label="10.0° Step Reference")
    axs[0].plot(t_vec, y_lin, color=PALETTE["navy"], lw=2.0, label="Layer 1: SSOT Linear ZOH (30 ms tau, 90 ms delay)")
    axs[0].plot(t_vec, y_nl, color=PALETTE["teal"], lw=2.2, ls="-.", label=f"Layer 2: Python Nonlinear (+{bl_deg:.2f}° backlash, {q_deg:.1f}° quant)")
    axs[0].set_title("(a) Model Layer Comparison: Linear ZOH vs Nonlinear Plant")
    axs[0].set_xlabel("Time (s)")
    axs[0].set_ylabel("Pan Angle (deg)")
    axs[0].legend(loc="lower right", fontsize=8.0)
    style_axes(axs[0])

    # Panel B: Field Error Percentile vs Nonlinear Lock Gate & Jitter Summary
    pcts = np.linspace(5, 95, 19)
    p_vals = np.percentile(f_rad, pcts)
    axs[1].plot(pcts, p_vals, "o-", color=PALETTE["crimson"], lw=2.0, markersize=4.5, label=f"Field Radial Error ({csv_path.name})")
    axs[1].axhline(CONFIG.lock.gate_slow_deg, color=PALETTE["teal"], ls="--", lw=1.5, label=f"SSOT Lock Gate ({CONFIG.lock.gate_slow_deg:.2f}°)")
    axs[1].axhline(bl_deg * 0.5, color=PALETTE["amber"], ls=":", lw=1.5, label=f"Half-Backlash Floor ({bl_deg*0.5:.2f}°)")
    axs[1].text(
        0.04, 0.56,
        f"Field Med Err = {np.median(f_rad):.2f}° | Mean = {np.mean(f_rad):.2f}°\n"
        f"Field dt: med={np.median(f_dt_ms):.1f} ms, p95={np.percentile(f_dt_ms, 95):.1f} ms (vs {dt_f*1000:.1f} ms)",
        transform=axs[1].transAxes,
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFBEB", ec=PALETTE["amber"]),
    )
    axs[1].set_title("(b) Sim-to-Real Gap: Field Error Percentiles vs Hardware Limits")
    axs[1].set_xlabel("Percentile (%)")
    axs[1].set_ylabel("Radial Tracking Error (deg)")
    axs[1].legend(loc="upper left", fontsize=8.0)
    style_axes(axs[1])

    fig.suptitle("Turret FCS — Cross-Layer Sim-to-Real Verification Overlay (Offline)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = PROJECT_ROOT / "analysis" / "turret_fcs" / "figures" / "python" / "python_fig12_sim_to_real_overlay.png"
    saved = safe_savefig(fig, out_png)
    print(f"[OK] Saved sim-to-real overlay: {saved}")


if __name__ == "__main__":
    main()
