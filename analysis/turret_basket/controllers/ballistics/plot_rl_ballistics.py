#!/usr/bin/env python3
"""
================================================================================
MODULE: TURRET BASKET STAGE-2 RL BALLISTICS POLICY DECISION ENGINE ANALYSIS
================================================================================
Evaluates `cup_ballistic_policy.npz` across ToF LiDAR ranges (0.8-3.2 m) and
vertical elevation offsets (delta_z) to plot:
  - Superelevation Launch Angle vs Range
  - Flywheel Launch Speed (m/s) vs Range
  - STM32 TB6612FNG PWM Duty Map (80-255) vs Range
  - Trajectory Apex Height (cm) via RK4 Quadratic Drag
================================================================================
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_basket.basket_manager import BasketManager  # noqa: E402
from turret_basket.config import CONFIG  # noqa: E402
from turret_basket.rl_ballistics import RLBallistics  # noqa: E402
from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
)

apply_thesis_style()

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_basket" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _rk4_apex_cm(v0: float, theta_deg: float, k_drag: float, gravity: float) -> float:
    """Compute apex height (cm) under quadratic air drag via RK4."""
    th_rad = np.radians(theta_deg)
    vx = float(v0 * np.cos(th_rad))
    vy = float(v0 * np.sin(th_rad))
    y = 0.0
    max_y = 0.0
    dt = 0.0005
    t = 0.0

    def _deriv(svx, svy):
        spd = float(np.hypot(svx, svy))
        return -k_drag * spd * svx, -gravity - k_drag * spd * svy

    while vy > 0.0 and t < 1.5:
        ax1, ay1 = _deriv(vx, vy)
        ax2, ay2 = _deriv(vx + 0.5 * dt * ax1, vy + 0.5 * dt * ay1)
        ax3, ay3 = _deriv(vx + 0.5 * dt * ax2, vy + 0.5 * dt * ay2)
        ax4, ay4 = _deriv(vx + dt * ax3, vy + dt * ay3)
        vy_mid = vy + (dt / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4)
        y += 0.5 * (vy + vy_mid) * dt
        vx += (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vy = vy_mid
        t += dt
        if y > max_y:
            max_y = y
    return max_y * 100.0


def plot_fig2_ballistics_policy():
    """Figure 2: Stage-2 Ballistics Policy Decision Engine Analysis."""
    ballistics_ai = RLBallistics()
    mgr = BasketManager(comm=None)
    webots_ai = RLBallistics(model_name="webots_ballistic_policy.npz")

    distances = np.linspace(0.8, 3.2, 80)
    delta_z_nominal = -0.2222

    scenarios = [
        {"ai": ballistics_ai, "dz": delta_z_nominal + 0.10, "label": "High Cup (Δz = -0.12 m)", "col": PALETTE["navy"], "ls": "--"},
        {"ai": ballistics_ai, "dz": delta_z_nominal, "label": "Hardware Quadratic RK4 + Residual PPO (Δz = -0.22 m)", "col": PALETTE["teal"], "ls": "-"},
        {"ai": webots_ai, "dz": delta_z_nominal, "label": "Webots 3D Muzzle-Tip Model (Δz = -0.22 m)", "col": PALETTE["purple"], "ls": ":"},
        {"ai": ballistics_ai, "dz": delta_z_nominal - 0.10, "label": "Low Cup (Δz = -0.32 m)", "col": PALETTE["amber"], "ls": "-."},
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.0), dpi=300)
    fig.suptitle(
        "Turret Basket: Stage-2 Quadratic RK4 + Residual PPO Ballistic Decision Engine\n"
        "Superelevation Angle & Flywheel Speed Optimization Across ToF LiDAR Range and Height Offset",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # 1. Superelevation angle
    ax1 = axes[0, 0]
    ax1.axvspan(0.8, 1.0, color="#E2E8F0", alpha=0.65, label="Out-of-Envelope (<1.0 m, v_min=3.0 m/s)")
    ax1.axvline(1.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2)
    for sc in scenarios:
        angles = [sc["ai"].compute_launch_parameters(d, sc["dz"]).tilt_offset_deg for d in distances]
        ax1.plot(distances, angles, color=sc["col"], linestyle=sc["ls"], linewidth=2.1, label=sc["label"])

    ax1.set_title("Superelevation Launch Tilt Angle vs Range (Valid ≥ 1.0 m)")
    ax1.set_xlabel("LiDAR Target Range (m)")
    ax1.set_ylabel("Launch Angle Offset (°)")
    ax1.set_ylim(8.0, 31.0)
    ax1.legend(loc="lower right", fontsize=7.6)
    style_axes(ax1)

    # 2. Flywheel exit velocity
    ax2 = axes[0, 1]
    ax2.axvspan(0.8, 1.0, color="#E2E8F0", alpha=0.65)
    ax2.axvline(1.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2)
    for sc in scenarios:
        speeds = [sc["ai"].compute_launch_parameters(d, sc["dz"]).speed_mps for d in distances]
        ax2.plot(distances, speeds, color=sc["col"], linestyle=sc["ls"], linewidth=2.1, label=sc["label"])

    ax2.set_title("Flywheel Muzzle Velocity vs Range")
    ax2.set_xlabel("LiDAR Target Range (m)")
    ax2.set_ylabel("Dart Launch Speed (m/s)")
    ax2.set_ylim(2.5, 9.5)
    ax2.legend(loc="upper left", fontsize=8.0)
    style_axes(ax2)

    # 3. STM32 TB6612FNG PWM Map
    ax3 = axes[1, 0]
    ax3.axvspan(0.8, 1.0, color="#E2E8F0", alpha=0.65)
    ax3.axvline(1.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2)
    nominal_speeds = [ballistics_ai.compute_launch_parameters(d, delta_z_nominal).speed_mps for d in distances]
    pwms = [mgr.compute_flywheel_pwm(s) for s in nominal_speeds]
    pwm_180 = mgr.compute_flywheel_pwm(ballistics_ai.compute_launch_parameters(1.8, delta_z_nominal).speed_mps)

    ax3.plot(distances, pwms, color=PALETTE["purple"], linewidth=2.2, label="STM32 Motor PWM Command (80–255 Duty)")
    ax3.axhline(pwm_180, color=PALETTE["slate"], linestyle=":", lw=1.6, label=f"1.8 m Nominal PWM ({pwm_180:.0f} Duty)")
    ax3.set_title("Actuator Driver: TB6612FNG Flywheel PWM vs Range")
    ax3.set_xlabel("LiDAR Target Range (m)")
    ax3.set_ylabel("PWM Duty Value (8-bit: 80–255)")
    ax3.set_ylim(min(75.0, min(pwms) - 10.0), max(210.0, max(pwms) + 20.0))
    ax3.legend(loc="upper left", fontsize=8.5)
    style_axes(ax3)

    # 4. Apex height under RK4 drag
    ax4 = axes[1, 1]
    ax4.axvspan(0.8, 1.0, color="#E2E8F0", alpha=0.65)
    ax4.axvline(1.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2)
    k_drag = float(CONFIG.ballistics.drag_k)
    g_val = float(CONFIG.ballistics.gravity)
    apexes = [
        _rk4_apex_cm(s, ballistics_ai.compute_launch_parameters(d, delta_z_nominal).tilt_offset_deg, k_drag, g_val)
        for d, s in zip(distances, nominal_speeds, strict=False)
    ]

    ax4.plot(distances, apexes, color=PALETTE["sky"], linewidth=2.2, label=f"RK4 Trajectory Apex (k={k_drag:.4f} 1/m)")
    ax4.fill_between(distances, 0, apexes, color=PALETTE["sky"], alpha=0.16)
    ax4.set_title("Dart Apex Height vs Range (RK4 Quadratic Drag)")
    ax4.set_xlabel("LiDAR Target Range (m)")
    ax4.set_ylabel("Max Height Above Muzzle (cm)")
    ax4.set_ylim(0, max(35.0, max(apexes) * 1.18))
    ax4.legend(loc="upper left", fontsize=8.5)
    style_axes(ax4)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "python_fig2_rl_ballistics_policy_decision.png"
    safe_savefig(fig, out_path)
    print(f"[FIG 2 OK] Saved: {out_path}")


if __name__ == "__main__":
    plot_fig2_ballistics_policy()
