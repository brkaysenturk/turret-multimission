#!/usr/bin/env python3
"""
================================================================================
MODULE: TURRET BASKET 4-STAGE ENGAGEMENT FSM TIMELINE ANALYSIS
================================================================================
Models the time-domain actuator profile (Tilt servo, TB6612FNG dual FF-180
flywheels, 12 V solenoid pulse) across the BasketEngagement state machine:
  - Phase 1: SPINUP_ELEVATE (spinup_time_s)
  - Phase 2: SETTLE (settle_time_s)
  - Phase 3: FIRING (firing_pulse_s = 80 ms)
  - Phase 4: RECOVER (recovery_time_s)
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
from turret_basket.engagement import BasketEngagement  # noqa: E402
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


def plot_fig4_engagement_profile():
    """Figure 4: 4-Stage Launch FSM Timeline and Actuator Profile."""
    eng = BasketEngagement()
    mgr = BasketManager(comm=None)

    dt = 0.01
    times = np.arange(0.0, 1.55, dt)

    tilt_at_lock = 0.0
    lp_nom = RLBallistics().compute_launch_parameters(1.8, -0.2222)
    fire_speed = float(lp_nom.speed_mps)
    fire_tilt = float(lp_nom.tilt_offset_deg)
    super_elevation = float(lp_nom.tilt_offset_deg)
    target_pwm = mgr.compute_flywheel_pwm(fire_speed)

    t_trigger = 0.05
    triggered = False

    time_hist, tilt_hist, flywheel_pwm_hist, solenoid_hist, state_hist = [], [], [], [], []
    curr_tilt = tilt_at_lock
    curr_pwm = 0.0
    solenoid_val = 0.0

    for t in times:
        if not triggered and t >= t_trigger:
            eng.trigger(
                now=t,
                tilt_at_lock=tilt_at_lock,
                fire_speed=fire_speed,
                fire_tilt=fire_tilt,
                super_elevation=super_elevation,
            )
            triggered = True

        step = eng.update(now=t, current_tilt=curr_tilt)

        if step.is_active:
            if step.phase == "SPINUP_ELEVATE":
                elapsed_phase = t - t_trigger
                prog = min(1.0, elapsed_phase / eng.spinup_time_s)
                smooth_p = prog * prog * (3.0 - 2.0 * prog)
                curr_tilt = tilt_at_lock + smooth_p * super_elevation
                curr_pwm = min(target_pwm, smooth_p * target_pwm)
                solenoid_val = 0.0
            elif step.phase == "SETTLE":
                curr_tilt = tilt_at_lock + super_elevation
                curr_pwm = target_pwm
                solenoid_val = 0.0
            elif step.phase == "FIRING":
                curr_tilt = tilt_at_lock + super_elevation
                curr_pwm = target_pwm
                solenoid_val = 1.0
            elif step.phase == "RECOVER":
                solenoid_val = 0.0
                elapsed_rec = t - (t_trigger + eng.spinup_time_s + eng.settle_time_s + eng.firing_pulse_s)
                prog_rec = min(1.0, max(0.0, elapsed_rec / eng.recovery_time_s))
                smooth_rec = prog_rec * prog_rec * (3.0 - 2.0 * prog_rec)
                curr_tilt = (tilt_at_lock + super_elevation) - smooth_rec * super_elevation
                curr_pwm = max(0.0, target_pwm * (1.0 - smooth_rec * 1.5))
        else:
            curr_tilt = tilt_at_lock
            curr_pwm = 0.0
            solenoid_val = 0.0

        time_hist.append(t)
        tilt_hist.append(curr_tilt)
        flywheel_pwm_hist.append(curr_pwm)
        solenoid_hist.append(solenoid_val)
        state_hist.append(step.cmd_state)

    fig, axes = plt.subplots(4, 1, figsize=(13.6, 10.8), sharex=True, dpi=300)
    fig.suptitle(
        f"Turret Basket: 4-Stage Launch State Machine Timeline and Actuator Profile ({eng.total_seq_time_s:.2f} s)\n"
        f"SPINUP_ELEVATE ({eng.spinup_time_s:.2f} s) → SETTLE ({eng.settle_time_s:.2f} s) → FIRING ({eng.firing_pulse_s*1000:.0f} ms) → RECOVER ({eng.recovery_time_s:.2f} s)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )

    t_start = t_trigger
    t_spinup_end = t_start + eng.spinup_time_s
    t_settle_end = t_spinup_end + eng.settle_time_s
    t_fire_end = t_settle_end + eng.firing_pulse_s
    t_total_end = t_start + eng.total_seq_time_s

    for ax in axes:
        style_axes(ax)
        ax.axvspan(t_start, t_spinup_end, color="#FEF08A", alpha=0.35, label=f"SPINUP_ELEVATE ({eng.spinup_time_s:.2f} s)" if ax == axes[0] else "")
        ax.axvspan(t_spinup_end, t_settle_end, color="#BAE6FD", alpha=0.40, label=f"SETTLE ({eng.settle_time_s:.2f} s)" if ax == axes[0] else "")
        ax.axvspan(t_settle_end, t_fire_end, color="#FCA5A5", alpha=0.52, label=f"FIRING ({eng.firing_pulse_s:.2f} s Solenoid)" if ax == axes[0] else "")
        ax.axvspan(t_fire_end, t_total_end, color="#BBF7D0", alpha=0.38, label=f"RECOVER ({eng.recovery_time_s:.2f} s)" if ax == axes[0] else "")

    ax1 = axes[0]
    ax1.plot(time_hist, tilt_hist, color=PALETTE["navy"], linewidth=2.3, label="Tilt Servo Position")
    ax1.axhline(super_elevation, color=PALETTE["crimson"], linestyle=":", linewidth=1.4, label=f"Superelevation Peak (+{super_elevation:.1f}°)")
    ax1.axhline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=1.0, label="Optical Lock Baseline (0.0°)")
    ax1.set_ylabel("Tilt Angle (°)")
    ax1.set_ylim(-2.0, 30.0)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.8)
    ax1.set_title("1. Tilt Servo Kinematic Superelevation Curve", fontsize=10.6, pad=6)

    ax2 = axes[1]
    ax2.plot(time_hist, flywheel_pwm_hist, color=PALETTE["amber"], linewidth=2.3, label="TB6612FNG PWM Duty (0–255)")
    ax2.set_ylabel("Flywheel PWM (Duty)")
    ax2.set_ylim(-10, 220)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.set_title(f"2. Dual Brushed Flywheel (FF-180 + TB6612FNG) Speed Ramp ({fire_speed:.2f} m/s Launch)", fontsize=10.6, pad=6)

    ax3 = axes[2]
    ax3.step(time_hist, solenoid_hist, where="post", color=PALETTE["crimson"], linewidth=2.3, label="STM32 Solenoid Trigger GPIO (12 V Pulse)")
    ax3.set_ylabel("Solenoid (Logic)")
    ax3.set_ylim(-0.2, 1.3)
    ax3.set_yticks([0, 1])
    ax3.set_yticklabels(["OFF (0 V)", "FIRE (12 V)"])
    ax3.legend(loc="upper right", fontsize=8.5)
    ax3.set_title("3. 80 ms Edge-Triggered Dart Pusher Solenoid Pulse", fontsize=10.6, pad=6)

    ax4 = axes[3]
    ax4.step(time_hist, state_hist, where="post", color=PALETTE["purple"], linewidth=2.3, label="Binary Protocol State Code")
    ax4.set_ylabel("FCS Protocol State")
    ax4.set_ylim(-0.4, 2.5)
    ax4.set_yticks([0, 1, 2])
    ax4.set_yticklabels(["TRACKING", "LOCKED", "FIRING"])
    ax4.set_xlabel("Time (s)")
    ax4.legend(loc="upper right", fontsize=8.5)
    ax4.set_title("4. Embedded FCS Protocol State Transitions", fontsize=10.6, pad=6)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "python_fig4_engagement_timing_profile.png"
    safe_savefig(fig, out_path)
    print(f"[FIG 4 OK] Saved: {out_path}")


if __name__ == "__main__":
    plot_fig4_engagement_profile()
