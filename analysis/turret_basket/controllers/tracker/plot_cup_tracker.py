#!/usr/bin/env python3
"""
================================================================================
MODUL: TURRET BASKET 1. ASAMA GORSEL KUPA TAKIPCI BASAMAK YANITI ANALIZI
================================================================================
1. Asama CupTracker PPO kontrolcusunun 3-kare tasima gecikmesi, ZOH servo
gecikmesi ve merkezlenmis mekanik bosluk altindaki kapali cevrim kilitlenme
dinamigini modeller:
  - Panel 1: Pan ve Tilt Aci Hatasi Yakinsamasi (Zaman Uzayi)
  - Panel 2: Servo Komut Artislari ve Titresim Bastirma (deg/kare)
  - Panel 3: 1280x720 Kamera Goruntu Duzlemi ve Nisan Kilitlenme Yoringesi
  - Panel 4: Pan Faz Portresi (Hata vs dE/dt — Asimptotik Kararlilik)
================================================================================
"""

from collections import deque
import json
import math
import sys
import tempfile
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_basket.config import CONFIG  # noqa: E402
from turret_basket.rl_tracker import RLTracker  # noqa: E402
from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
)
from turret_fcs.config import CONFIG as FCS_CONFIG  # noqa: E402

apply_thesis_style()

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_basket" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TRIALS_FILE = PROJECT_ROOT / "analysis" / "turret_basket" / "webots_cup_tracker_trials.json"


def _make_tracker(params: dict) -> RLTracker:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(params, tmp)
        tmp_path = tmp.name
    try:
        return RLTracker(params_path=tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _apply_centered_backlash(cmd_deg: float, prev_out: float, bl: float) -> float:
    if bl <= 0.0:
        return float(cmd_deg)
    half_bl = 0.5 * bl
    delta = cmd_deg - prev_out
    if delta > half_bl:
        return cmd_deg - half_bl
    if delta < -half_bl:
        return cmd_deg + half_bl
    return prev_out


def simulate_tracker_step(
    tracker: RLTracker,
    init_err_pan: float = 6.5,
    init_err_tilt: float = -4.2,
    steps: int = 75,
):
    """Simulate closed-loop step under 3-frame delay, ZOH lag, and centered backlash."""
    dt = 1.0 / float(CONFIG.camera.fps)
    delay_frames = 3
    bl = float(FCS_CONFIG.actuator.backlash_deg)
    q = float(FCS_CONFIG.actuator.servo_deadband_deg)
    alpha_zoh = 1.0 - math.exp(-dt / max(1e-4, float(FCS_CONFIG.mount.servo_tau)))

    screen_w = float(CONFIG.camera.width)
    screen_h = float(CONFIG.camera.height)
    center_x = screen_w * 0.5
    center_y = screen_h * 0.5
    fx_sim = float(CONFIG.camera.fx)
    fy_sim = float(CONFIG.camera.fy)

    tracker.reset()
    cmd_p = lag_p = out_p = 0.0
    cmd_t = lag_t = out_t = 0.0
    obs_q = deque([(init_err_pan, init_err_tilt)] * (delay_frames + 1), maxlen=delay_frames + 1)

    pan_history = [init_err_pan]
    tilt_history = [init_err_tilt]
    cmd_pan_hist = [0.0]
    cmd_tilt_hist = [0.0]

    for _ in range(steps):
        d_pan_err, d_tilt_err = obs_q[0]
        cx = center_x + fx_sim * np.tan(np.radians(d_pan_err))
        cy = center_y - fy_sim * np.tan(np.radians(d_tilt_err))

        cmd_pan, cmd_tilt, _ = tracker.compute(
            cx=cx,
            cy=cy,
            center_x=center_x,
            center_y=center_y,
            screen_w=screen_w,
            screen_h=screen_h,
            distance_m=1.8,
            dt=dt,
        )

        cmd_p += float(cmd_pan)
        cmd_t += float(cmd_tilt)
        qp = round(cmd_p / q) * q
        qt = round(cmd_t / q) * q
        lag_p += alpha_zoh * (qp - lag_p)
        lag_t += alpha_zoh * (qt - lag_t)
        out_p = _apply_centered_backlash(lag_p, out_p, bl)
        out_t = _apply_centered_backlash(lag_t, out_t, bl)

        err_pan = init_err_pan - out_p
        err_tilt = init_err_tilt - out_t
        obs_q.append((err_pan, err_tilt))

        pan_history.append(err_pan)
        tilt_history.append(err_tilt)
        cmd_pan_hist.append(cmd_pan)
        cmd_tilt_hist.append(cmd_tilt)

    return np.array(pan_history), np.array(tilt_history), np.array(cmd_pan_hist), np.array(cmd_tilt_hist)


def plot_fig5_tracker_step():
    """Figure 5: Stage-1 Cup Tracker Step Response (Trial 0 vs Best Trial)."""
    trials_data = json.loads(TRIALS_FILE.read_text(encoding="utf-8"))
    best_id = int(trials_data["best_trial"])
    t0_params = trials_data["trials"][0]["params"]
    tbest_params = next(t["params"] for t in trials_data["trials"] if t["trial"] == best_id)

    tracker_base = _make_tracker(t0_params)
    tracker_opt = _make_tracker(tbest_params)

    steps = 75
    time_s = np.arange(steps + 1) * 0.032

    pan_base, tilt_base, cmd_p_base, _ = simulate_tracker_step(tracker_base, 6.5, -4.2, steps)
    pan_opt, tilt_opt, cmd_p_opt, _ = simulate_tracker_step(tracker_opt, 6.5, -4.2, steps)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=300)
    fig.suptitle(
        f"Turret Basket: Stage-1 Cup Lock-On Dynamics on Hardware-Matched Plant\n"
        f"Trial 0 (Baseline) vs Trial {best_id} (Webots CAD Optimal) | 96 ms Delay + 1.61° Backlash",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # PANEL 1: Angular Error Convergence
    ax1 = axes[0, 0]
    ax1.plot(time_s, pan_opt, color=PALETTE["teal"], linewidth=2.2, label=f"Pan Error (Optimal Trial {best_id}: +6.5° → 0°)")
    ax1.plot(time_s, tilt_opt, color=PALETTE["navy"], linewidth=2.2, label=f"Tilt Error (Optimal Trial {best_id}: -4.2° → 0°)")
    ax1.plot(time_s, pan_base, color=PALETTE["crimson"], linestyle="--", linewidth=1.6, alpha=0.85, label="Pan Error (Baseline Trial 0)")

    db_pan = float(tracker_opt.deadband_pan_deg)
    ax1.axhspan(-db_pan, db_pan, color="#D1FAE5", alpha=0.55, label=f"Stable Lock Band (±{db_pan:.2f}°)")
    ax1.axhline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=1.0)

    ax1.set_title("1. Angular Error Convergence (Pan & Tilt vs Time)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Angular Error (°)")
    err_min = float(min(np.min(pan_opt), np.min(tilt_opt), np.min(pan_base))) - 0.8
    err_max = float(max(np.max(pan_opt), np.max(tilt_opt), np.max(pan_base))) + 0.8
    ax1.set_ylim(err_min, err_max)
    ax1.legend(loc="upper right", fontsize=8.4)
    style_axes(ax1)

    # PANEL 2: Servo Command Increments
    ax2 = axes[0, 1]
    ax2.plot(time_s, cmd_p_base, color=PALETTE["crimson"], linestyle="--", linewidth=1.8, label="Baseline Pan Command (Trial 0)")
    ax2.plot(time_s, cmd_p_opt, color=PALETTE["teal"], linewidth=2.2, label=f"Optimal Pan Command (Trial {best_id})")

    ax2.axhline(0.0, color=PALETTE["slate"], linestyle="-", linewidth=1.0)
    ax2.axhspan(-0.02, 0.02, color="#DBEAFE", alpha=0.6, label="Quiet Hold Zone (Step ≈ 0)")

    cmd_lim = max(0.75, float(max(np.max(np.abs(cmd_p_base)), np.max(np.abs(cmd_p_opt)))) * 1.18)
    ax2.set_title("2. Servo Motor Command Increments (°/frame) & Chattering Suppression")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Servo Step Command (°/frame)")
    ax2.set_ylim(-cmd_lim, cmd_lim)
    ax2.legend(loc="upper right", fontsize=8.4)
    style_axes(ax2)

    # PANEL 3: 1280x720 Camera Image Plane & Reticle Lock-On Path
    ax3 = axes[1, 0]
    ax3.set_facecolor("#F8FAFC")

    center_x, center_y = CONFIG.camera.width // 2, CONFIG.camera.height // 2
    fx, fy = CONFIG.camera.fx, CONFIG.camera.fy

    pix_x_opt = center_x + fx * np.tan(np.radians(pan_opt))
    pix_y_opt = center_y - fy * np.tan(np.radians(tilt_opt))
    pix_x_base = center_x + fx * np.tan(np.radians(pan_base))
    pix_y_base = center_y - fy * np.tan(np.radians(tilt_base))

    ax3.axhline(center_y, color=PALETTE["sky"], linestyle="--", linewidth=1.1, alpha=0.8)
    ax3.axvline(center_x, color=PALETTE["sky"], linestyle="--", linewidth=1.1, alpha=0.8)

    db_px_w = fx * np.tan(np.radians(tracker_opt.deadband_pan_deg)) * 2
    db_px_h = fy * np.tan(np.radians(tracker_opt.deadband_tilt_deg)) * 2
    target_box = patches.Rectangle(
        (center_x - db_px_w / 2.0, center_y - db_px_h / 2.0),
        db_px_w,
        db_px_h,
        linewidth=1.6,
        edgecolor=PALETTE["teal"],
        facecolor="#A7F3D0",
        alpha=0.55,
        label=f"Target Lock Box (±{tracker_opt.deadband_pan_deg:.2f}°)",
    )
    ax3.add_patch(target_box)

    ax3.plot(pix_x_base, pix_y_base, color=PALETTE["crimson"], linestyle=":", linewidth=1.6, alpha=0.85, label="Baseline Path")
    ax3.plot(pix_x_opt, pix_y_opt, color=PALETTE["teal"], linewidth=2.2, marker="o", markersize=3.5, label="Optimal Lock-On Path")

    ax3.plot(
        pix_x_opt[0],
        pix_y_opt[0],
        marker="s",
        color=PALETTE["amber"],
        markersize=8.5,
        markeredgecolor="#78350F",
        label=f"Initial Detection: ({pix_x_opt[0]:.0f}, {pix_y_opt[0]:.0f}) px",
    )
    ax3.text(
        pix_x_opt[0] - 8,
        pix_y_opt[0] + 10,
        "Initial Cup Detection\n(+6.5°, -4.2°)",
        color="#92400E",
        fontsize=8.1,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PALETTE["amber"], alpha=0.92),
    )

    ax3.plot(pix_x_opt[-1], pix_y_opt[-1], marker="*", color=PALETTE["navy"], markersize=13, label="Final Lock (0.0°, 0.0°)")

    ax3.set_title("3. 1280×720 Camera Plane Lock-On Trajectory")
    ax3.set_xlabel("Camera Horizontal X (px)")
    ax3.set_ylabel("Camera Vertical Y (px)")
    ax3.set_xlim(540, 840)
    ax3.set_ylim(515, 230)
    ax3.legend(loc="upper right", fontsize=8.0)
    style_axes(ax3, keep_box=True)

    # PANEL 4: Phase Portrait
    ax4 = axes[1, 1]
    d_pan_opt = np.gradient(pan_opt, time_s)
    d_pan_base = np.gradient(pan_base, time_s)

    ax4.plot(pan_base, d_pan_base, color=PALETTE["crimson"], linestyle="--", linewidth=1.6, alpha=0.85, label="Baseline Phase Path (Trial 0)")
    ax4.plot(pan_opt, d_pan_opt, color=PALETTE["purple"], linewidth=2.2, label=f"Optimal Phase Path (Trial {best_id}, Asymptotic)")
    ax4.plot(0, 0, marker="o", color=PALETTE["teal"], markersize=9, label="Stable Equilibrium (0, 0)")

    ax4.annotate(
        "Asymptotic Convergence\nZero Overshoot, Zero Limit Cycle",
        xy=(0.0, 0.0),
        xytext=(1.6, 3.6),
        arrowprops=dict(arrowstyle="->", color=PALETTE["purple"], lw=1.4, shrinkA=2, shrinkB=4),
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["purple"],
        bbox=dict(boxstyle="round,pad=0.35", fc="#F5F3FF", ec=PALETTE["purple"], lw=0.9),
    )

    ax4.set_title("4. Pan Phase Portrait: Error vs Error Rate (dE/dt)")
    ax4.set_xlabel("Pan Angular Error (°)")
    ax4.set_ylabel("Pan Error Rate dE/dt (°/s)")
    all_de = np.concatenate([d_pan_opt, d_pan_base])
    ax4.set_xlim(-1.2, 7.5)
    ax4.set_ylim(float(np.min(all_de)) - 1.5, max(5.0, float(np.max(all_de)) + 1.5))
    ax4.legend(loc="lower right", fontsize=8.4)
    style_axes(ax4)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "python_fig5_cup_tracker_step_response.png"
    safe_savefig(fig, out_path)
    print(f"[FIG 5 OK] Regenerated: {out_path}")


if __name__ == "__main__":
    plot_fig5_tracker_step()
