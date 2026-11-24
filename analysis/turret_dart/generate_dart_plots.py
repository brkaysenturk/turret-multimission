"""
================================================================================
TURRET DART: THESIS ANALYSIS AND PLOT GENERATOR (3 FIGURES)
================================================================================
Generates 300 DPI thesis-grade figures for Mission 3 (Turret Dart):
- Fig 1: 20-Sector Dartboard 2D Windage Compensation (ILC) Convergence
- Fig 2: Direct Quadratic RK4 Ballistic Surface & Physical Basis for ~10 m/s Speed
- Fig 3: Sub-Pixel FFT-Aligned post_frame Impact Detection Under MG996R Backlash
================================================================================
"""

import math
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from turret_dart.dartboard_targets import (  # noqa: E402
    DARTBOARD_NUMBERS,
    R_BOARD_M,
    R_DOUBLE_IN_M,
    R_DOUBLE_OUT_M,
    R_INNER_BULL_M,
    R_OUTER_BULL_M,
    R_TRIPLE_IN_M,
    R_TRIPLE_OUT_M,
    parse_target_spec,
)
from turret_dart.rl.dart_env import solve_rk4_dart_trajectory  # noqa: E402
from turret_dart.rl_ballistics import RLBallistics  # noqa: E402
from turret_dart.yolo.dart_detector import DartDetector  # noqa: E402
from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
)

apply_thesis_style()

OUT_DIR = Path(__file__).resolve().parent / "figures" / "python"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _draw_dartboard_bg(ax):
    """Draw a scaled 38 cm dartboard (in cm) as background."""
    ax.add_patch(Circle((0, 0), R_BOARD_M * 100, facecolor="#18181B", edgecolor="#3F3F46", lw=1.2, zorder=0))
    for i, num in enumerate(DARTBOARD_NUMBERS):
        ang_c = 90.0 - i * 18.0
        a1, a2 = ang_c - 9.0, ang_c + 9.0
        even = i % 2 == 0
        c_single = "#1F1F23" if even else "#F5EEDC"
        c_ring = "#C82333" if even else "#198754"
        ax.add_patch(Wedge((0, 0), R_DOUBLE_OUT_M * 100, a1, a2, facecolor=c_ring, edgecolor="#71717A", lw=0.4, zorder=1))
        ax.add_patch(Wedge((0, 0), R_DOUBLE_IN_M * 100, a1, a2, facecolor=c_single, edgecolor="#71717A", lw=0.4, zorder=2))
        ax.add_patch(Wedge((0, 0), R_TRIPLE_OUT_M * 100, a1, a2, facecolor=c_ring, edgecolor="#71717A", lw=0.4, zorder=3))
        ax.add_patch(Wedge((0, 0), R_TRIPLE_IN_M * 100, a1, a2, facecolor=c_single, edgecolor="#71717A", lw=0.4, zorder=4))
        rad = math.radians(ang_c)
        tx, ty = 16.5 * math.cos(rad), 16.5 * math.sin(rad)
        ax.text(tx, ty, str(num), color="#F4F4F5", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=6)
    ax.add_patch(Circle((0, 0), R_OUTER_BULL_M * 100, facecolor="#198754", edgecolor="#E4E4E7", lw=0.6, zorder=5))
    ax.add_patch(Circle((0, 0), R_INNER_BULL_M * 100, facecolor="#C82333", edgecolor="#E4E4E7", lw=0.6, zorder=6))
    ax.set_xlim(-20.5, 20.5)
    ax.set_ylim(-20.5, 20.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Horizontal Position X (cm)")
    ax.set_ylabel("Vertical Position Z (cm)")
    style_axes(ax, keep_box=True, grid=False)


def _simulate_wind_shot_2d(dist_m: float, v0: float, wind_mps: float, pan_trim_deg: float, tilt_err_m: float = 0.0):
    """Compute 2D dartboard-plane impact drift under lateral aerodynamic drag (k_side = 0.53)."""
    k_side = 0.53
    t_f = dist_m / max(1.0, v0 * 0.96)
    vx = v0 * math.sin(math.radians(pan_trim_deg))
    x = 0.0
    dt = 0.002
    steps = max(1, int(round(t_f / dt)))
    for _ in range(steps):
        v_rel = wind_mps - vx
        ax = k_side * abs(v_rel) * v_rel
        vx += ax * dt
        x += vx * dt
    return x, tilt_err_m


def generate_fig1_windage_ilc():
    """Fig 1: 20-Sector Targeting and 2D Windage Compensation (ILC) Convergence."""
    scenarios = [
        ("BULL", +2.5, 2.00, "#38BDF8", "BULL (+2.5 m/s Crosswind, 2.00 m)"),
        ("T20", -2.5, 1.85, "#FACC15", "T20 (-2.5 m/s Crosswind, 1.85 m)"),
        ("D16", +2.0, 1.75, "#FB7185", "D16 (+2.0 m/s Crosswind, 1.75 m)"),
    ]

    fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(13.4, 5.9), gridspec_kw={"width_ratios": [1.15, 1.0]}, dpi=300)
    _draw_dartboard_bg(ax_b)
    ax_b.set_title("20-Sector Targeting & 2D Windage ILC Shot Progression")

    shots = np.arange(1, 6)
    for tgt_name, wind_mps, dist_m, color, label in scenarios:
        tgt = parse_target_spec(tgt_name)
        b = RLBallistics()
        init_z_bias = 0.022
        xs_cm, zs_cm, errs_cm = [], [], []
        for _ in shots:
            lp = b.compute_launch_parameters(dist_m=dist_m, delta_z_m=0.0)
            y_end, _, _, _, _, _ = solve_rk4_dart_trajectory(
                dist_m=dist_m,
                v0=lp.speed_mps,
                theta_launch_rad=math.radians(lp.tilt_offset_deg),
                target_rel_y=0.0,
            )
            pan_trim = b.compute_pan_trim_deg(dist_m, speed_mps=lp.speed_mps)
            dx_drift, dz_drift = _simulate_wind_shot_2d(
                dist_m=dist_m,
                v0=lp.speed_mps,
                wind_mps=wind_mps,
                pan_trim_deg=pan_trim,
                tilt_err_m=init_z_bias + y_end,
            )
            imp_x = tgt.dx_m + dx_drift
            imp_z = tgt.dz_m + dz_drift
            xs_cm.append(imp_x * 100.0)
            zs_cm.append(imp_z * 100.0)
            errs_cm.append(math.hypot(dx_drift, dz_drift) * 100.0)
            b.record_shot_feedback(dz_drift, dist_m, horizontal_err_m=dx_drift, speed_mps=lp.speed_mps)

        ax_b.plot(xs_cm, zs_cm, "-o", color=color, lw=2.0, ms=6.2, label=label, zorder=10)
        ax_b.scatter([tgt.dx_m * 100.0], [tgt.dz_m * 100.0], marker="*", s=160, color="white", edgecolor="black", zorder=12)
        for idx, (px, pz) in enumerate(zip(xs_cm[:3], zs_cm[:3], strict=False), start=1):
            ax_b.annotate(f"#{idx}", (px, pz), textcoords="offset points", xytext=(5, 4), color=color, fontsize=8, fontweight="bold", zorder=13)

        ax_c.plot(shots, errs_cm, "-o", color=color, lw=2.2, ms=6.8, label=label)

    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.4)
    ax_c.axhline(R_INNER_BULL_M * 100.0, color=PALETTE["teal"], ls="--", lw=1.6, label="Bullseye Radius (1.5 cm)")
    ax_c.set_title("Shot-to-Shot Closed-Loop Error Convergence (2D ILC)")
    ax_c.set_xlabel("Shot Number")
    ax_c.set_ylabel("Radial Miss Distance from Target (cm)")
    ax_c.set_xticks(shots)
    ax_c.set_ylim(0, max(9.5, ax_c.get_ylim()[1]))
    ax_c.legend(loc="upper right", fontsize=8.5)
    style_axes(ax_c)

    fig.suptitle("Turret Dart — 20-Sector Geometric Aiming & Sensorless 2D Windage Learning", fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.12, 1, 0.94])
    out = OUT_DIR / "python_fig1_dart_windage_ilc_convergence.png"
    safe_savefig(fig, out)
    print(f"[FIG 1 OK] {out}")


def generate_fig2_ballistics_and_speed():
    """Fig 2: Direct Quadratic RK4 Ballistic Surface & Physical Advantage of ~10 m/s Speed."""
    b_hw = RLBallistics()
    dists = np.linspace(1.0, 3.0, 41)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), dpi=300)
    colors = {-0.25: PALETTE["navy"], 0.0: PALETTE["teal"], 0.25: PALETTE["crimson"]}
    for dz, col in colors.items():
        tilts = [b_hw.compute_launch_parameters(float(d), dz).tilt_offset_deg for d in dists]
        ax1.plot(dists, tilts, color=col, lw=2.1, label=f"Elevation Angle (Δz = {dz:+.2f} m)")
    ax1_r = ax1.twinx()
    spds_nom = [b_hw.compute_launch_parameters(float(d), 0.0).speed_mps for d in dists]
    ax1_r.plot(dists, spds_nom, color=PALETTE["amber"], ls="--", lw=2.1, label="RK4 Launch Speed (m/s)")
    ax1_r.set_ylim(4.0, 12.5)
    ax1_r.set_ylabel("Flywheel Launch Speed (m/s)", color=PALETTE["amber"])
    ax1.set_title("Stage 2 (Direct Quadratic RK4 Solver): Range-Elevation Policy")
    ax1.set_xlabel("Horizontal Range (m)")
    ax1.set_ylabel("Launch Elevation Angle (°)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.4)
    style_axes(ax1)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_visible(True)
    ax1_r.spines["right"].set_color(PALETTE["amber"])
    ax1_r.grid(False)

    speeds = np.linspace(5.0, 12.0, 29)
    drops_cm, wind_drifts_cm = [], []
    for v0 in speeds:
        y_end, _, _, _, _, _ = solve_rk4_dart_trajectory(dist_m=2.0, v0=float(v0), theta_launch_rad=0.0, target_rel_y=0.0)
        drops_cm.append(abs(y_end) * 100.0)
        dx_w, _ = _simulate_wind_shot_2d(dist_m=2.0, v0=float(v0), wind_mps=2.0, pan_trim_deg=0.0)
        wind_drifts_cm.append(abs(dx_w) * 100.0)

    ax2.plot(speeds, drops_cm, "-o", color=PALETTE["navy"], lw=2.1, ms=4.5, label="Gravity Drop (2.0 m range)")
    ax2.plot(speeds, wind_drifts_cm, "-s", color=PALETTE["crimson"], lw=2.1, ms=4.5, label="Crosswind Drift (+2.0 m/s)")
    ax2.axvspan(9.5, 10.5, color=PALETTE["teal"], alpha=0.16, label="RK4 Nominal Speed Band (~10 m/s)")
    ax2.set_title("Physical Advantage of Fixed ~10 m/s Launch Speed (d = 2.0 m)")
    ax2.set_xlabel("Launch Speed v₀ (m/s)")
    ax2.set_ylabel("Drift / Drop Magnitude (cm)")
    ax2.legend(loc="upper right", fontsize=8.5)
    style_axes(ax2)

    fig.suptitle("Turret Dart — Direct Quadratic RK4 Ballistic Solver & High-Speed Stability Analysis", fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "python_fig2_dart_ballistics_policy_and_speed.png"
    safe_savefig(fig, out)
    print(f"[FIG 2 OK] {out}")


def _make_board_img(w=640, h=480, cx=320, cy=240, r=150):
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    cv2.circle(img, (cx, cy), r, (22, 22, 24), -1)
    cv2.circle(img, (cx, cy), int(r * 0.74), (35, 35, 210), -1)
    cv2.circle(img, (cx, cy), int(r * 0.67), (215, 232, 242), -1)
    cv2.circle(img, (cx, cy), int(r * 0.47), (35, 145, 25), -1)
    cv2.circle(img, (cx, cy), int(r * 0.41), (30, 30, 34), -1)
    cv2.circle(img, (cx, cy), int(r * 0.17), (35, 165, 25), -1)
    cv2.circle(img, (cx, cy), int(r * 0.08), (25, 25, 235), -1)
    return img


def generate_fig3_post_frame_alignment():
    """Fig 3: Unaligned vs FFT-Aligned post_frame Impact Detection Under Servo Backlash."""
    rng = np.random.default_rng(42)
    det = DartDetector(model_path=None)
    pre = _make_board_img()
    res = det.detect(pre)
    bx, by = 320, 240
    true_dart = (bx + 42, by - 18)

    post_base = pre.copy()
    cv2.circle(post_base, true_dart, 7, (245, 130, 15), -1)

    M = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -9.0]], dtype=np.float32)
    post_shifted = cv2.warpAffine(post_base, M, (640, 480), borderMode=cv2.BORDER_REPLICATE)
    noise_main = rng.normal(0.0, 3.0, size=post_shifted.shape)
    post_shifted = np.clip(post_shifted.astype(np.float32) + 10.0 + noise_main, 0, 255).astype(np.uint8)

    x1, y1, x2, y2 = res.bbox
    raw_diff = np.max(cv2.absdiff(pre[y1:y2, x1:x2], post_shifted[y1:y2, x1:x2]), axis=2)

    sx, sy = det._estimate_post_frame_shift(pre, post_shifted, res.bbox, (bx, by))
    M_inv = np.array([[1.0, 0.0, -sx], [0.0, 1.0, -sy]], dtype=np.float32)
    post_aligned = cv2.warpAffine(post_shifted, M_inv, (640, 480), borderMode=cv2.BORDER_REPLICATE)
    aligned_diff = np.max(cv2.absdiff(pre[y1:y2, x1:x2], post_aligned[y1:y2, x1:x2]), axis=2)
    impact = det.detect_impact(pre, post_shifted, res.bbox, bullseye_px=(bx, by))

    shifts = [0, 3, 6, 9, 12, 16, 20, 24]
    err_unaligned, err_aligned = [], []
    for sh in shifts:
        Ms = np.array([[1.0, 0.0, float(sh)], [0.0, 1.0, -0.75 * float(sh)]], dtype=np.float32)
        ps = cv2.warpAffine(post_base, Ms, (640, 480), borderMode=cv2.BORDER_REPLICATE)
        ps = np.clip(ps.astype(np.float32) + rng.normal(0.0, 3.0, size=ps.shape), 0, 255).astype(np.uint8)
        d_raw = np.max(cv2.absdiff(pre[y1:y2, x1:x2], ps[y1:y2, x1:x2]), axis=2)
        _, th_r = cv2.threshold(d_raw, 38, 255, cv2.THRESH_BINARY)
        cnts_r, _ = cv2.findContours(th_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts_r:
            c_big = max(cnts_r, key=cv2.contourArea)
            mr = cv2.moments(c_big)
            ux = x1 + (mr["m10"] / max(1e-5, mr["m00"]))
            uy = y1 + (mr["m01"] / max(1e-5, mr["m00"]))
            err_unaligned.append(math.hypot(ux - true_dart[0], uy - true_dart[1]))
        else:
            err_unaligned.append(120.0)

        imp_s = det.detect_impact(pre, ps, res.bbox, bullseye_px=(bx, by))
        if imp_s.hit_detected and imp_s.impact_px is not None:
            err_aligned.append(math.hypot(imp_s.impact_px[0] - true_dart[0], imp_s.impact_px[1] - true_dart[1]))
        else:
            err_aligned.append(120.0)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.7), dpi=300)
    ax1.imshow(raw_diff, cmap="inferno", vmin=0, vmax=180)
    ax1.set_title("Unaligned Diff (+12, -9 px Shift)\nBoard Rings Induce Spurious Noise")
    ax1.axis("off")

    ax2.imshow(aligned_diff, cmap="inferno", vmin=0, vmax=180)
    if impact.impact_px is not None:
        ax2.scatter([impact.impact_px[0] - x1], [impact.impact_px[1] - y1], s=140, facecolors="none", edgecolors="#00FF88", lw=2.2)
    ax2.set_title(f"FFT-Aligned Diff (Est: {sx:+.1f}, {sy:+.1f} px)\nOnly Newly Embedded Dart Remains")
    ax2.axis("off")

    ax3.plot(shifts, err_unaligned, "-s", color=PALETTE["crimson"], lw=2.1, ms=6, label="Unaligned Frame Diff")
    ax3.plot(shifts, err_aligned, "-o", color=PALETTE["teal"], lw=2.2, ms=6, label="FFT-Aligned post_frame")
    ax3.set_title("Impact Localization Error vs Servo Backlash Shift")
    ax3.set_xlabel("Servo Return-to-Center Shift (px)")
    ax3.set_ylabel("Impact Localization Error (px)")
    ax3.legend(loc="upper left", fontsize=8.5)
    style_axes(ax3)

    fig.suptitle("Turret Dart — Sub-Pixel post_frame Alignment Validation on Synthetic Test Image", fontsize=12.5, fontweight="bold", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = OUT_DIR / "python_fig3_post_frame_alignment_backlash.png"
    safe_savefig(fig, out)
    print(f"[FIG 3 OK] {out}")


if __name__ == "__main__":
    generate_fig1_windage_ilc()
    generate_fig2_ballistics_and_speed()
    generate_fig3_post_frame_alignment()
    print("All Turret Dart figures regenerated successfully.")
