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
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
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
    rng_mc = np.random.default_rng(123)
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

        # 20-seed Monte Carlo envelope (gust +/-0.25 m/s + servo/launch jitter +/-0.20 deg)
        mc_errs = []
        for _ in range(20):
            b_mc = RLBallistics()
            run_e = []
            for _ in shots:
                lp = b_mc.compute_launch_parameters(dist_m=dist_m, delta_z_m=0.0)
                w_j = wind_mps + float(rng_mc.normal(0.0, 0.25))
                pan_j = float(rng_mc.normal(0.0, 0.20))
                z_j = float(rng_mc.normal(0.0, 0.004))
                y_end, _, _, _, _, _ = solve_rk4_dart_trajectory(
                    dist_m=dist_m,
                    v0=lp.speed_mps,
                    theta_launch_rad=math.radians(lp.tilt_offset_deg),
                    target_rel_y=0.0,
                )
                pan_trim = b_mc.compute_pan_trim_deg(dist_m, speed_mps=lp.speed_mps) + pan_j
                dx_d, dz_d = _simulate_wind_shot_2d(
                    dist_m=dist_m,
                    v0=lp.speed_mps,
                    wind_mps=w_j,
                    pan_trim_deg=pan_trim,
                    tilt_err_m=init_z_bias + y_end + z_j,
                )
                run_e.append(math.hypot(dx_d, dz_d) * 100.0)
                b_mc.record_shot_feedback(dz_d, dist_m, horizontal_err_m=dx_d, speed_mps=lp.speed_mps)
            mc_errs.append(run_e)
        mc_arr = np.asarray(mc_errs, dtype=float)
        mc_mean = np.mean(mc_arr, axis=0)
        mc_std = np.std(mc_arr, axis=0)

        ax_b.plot(xs_cm, zs_cm, "-o", color=color, lw=2.0, ms=6.2, label=label, zorder=10)
        ax_b.scatter([tgt.dx_m * 100.0], [tgt.dz_m * 100.0], marker="*", s=160, color="white", edgecolor="black", zorder=12)
        for idx in (0, 4):
            txt = ax_b.annotate(
                f"#{idx + 1}",
                (xs_cm[idx], zs_cm[idx]),
                textcoords="offset points",
                xytext=(6, 5 if idx == 0 else -11),
                color=color,
                fontsize=8.2,
                fontweight="bold",
                zorder=13,
            )
            txt.set_path_effects([pe.withStroke(linewidth=2.5, foreground="#111827")])

        ax_c.plot(shots, errs_cm, "-o", color=color, lw=2.2, ms=6.8, label=label)
        ax_c.fill_between(shots, np.maximum(0.0, mc_mean - mc_std), mc_mean + mc_std, color=color, alpha=0.16)

    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.4)
    ax_c.axhline(R_INNER_BULL_M * 100.0, color=PALETTE["teal"], ls="--", lw=1.6, label="Bullseye Radius (1.5 cm)")
    ax_c.set_title("Shot-to-Shot Closed-Loop Convergence (Nominal + ±1σ Gust Band)")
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
        Ms = np.array([[1.0, 0.0, float(sh) + 0.3], [0.0, 1.0, -0.75 * float(sh) - 0.2]], dtype=np.float32)
        ps = cv2.warpAffine(post_base, Ms, (640, 480), borderMode=cv2.BORDER_REPLICATE)
        ps = np.clip(ps.astype(np.float32) * 1.02 + rng.normal(0.0, 4.0, size=ps.shape), 0, 255).astype(np.uint8)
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
    ax3.plot(shifts, err_aligned, "-o", color=PALETTE["teal"], lw=2.2, ms=6, label=f"FFT-Aligned post_frame (Mean {np.mean(err_aligned):.2f} px)")
    ax3.set_title("Impact Localization Error vs Servo Backlash Shift")
    ax3.set_xlabel("Servo Return-to-Center Shift (px)")
    ax3.set_ylabel("Impact Localization Error (px)")
    ax3.set_ylim(-3.0, max(50.0, max(err_unaligned) * 1.15))
    ax3.legend(loc="center right", fontsize=8.2)
    style_axes(ax3)

    fig.suptitle("Turret Dart — Sub-Pixel post_frame Alignment (Synthetic Dartboard + Sensor Noise)", fontsize=12.4, fontweight="bold", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = OUT_DIR / "python_fig3_post_frame_alignment_backlash.png"
    safe_savefig(fig, out)
    print(f"[FIG 3 OK] {out}")


def generate_fig4_dart_tracker_optuna():
    """Fig 4: Webots 120-Trial Dart Tracker Optuna Optimization & Per-Range Performance."""
    from analysis.thesis_style import style_table

    trials_path = Path(__file__).resolve().parent / "webots_dart_tracker_trials.json"
    data = json.loads(trials_path.read_text(encoding="utf-8"))
    trials = sorted(data["trials"], key=lambda t: t["trial"])
    best_id = int(data["best_trial"])
    n_startup = int(data.get("n_startup_trials", 36))
    t0 = trials[0]
    tb = next(t for t in trials if t["trial"] == best_id)

    t_nums = [int(t["trial"]) for t in trials]
    costs = [float(t["cost"]) for t in trials]
    bsf, cur = [], float("inf")
    for c in costs:
        cur = min(cur, c)
        bsf.append(cur)

    ranges = sorted(t0["metrics"].keys(), key=lambda k: int(k.replace("cm", "")))
    range_labels = [f"{int(r.replace('cm', '')) / 100.0:.1f} m" for r in ranges]
    x = np.arange(len(ranges))
    w = 0.36

    lock0 = [float(t0["metrics"][r]["tail_lock_pct"]) for r in ranges]
    lockb = [float(tb["metrics"][r]["tail_lock_pct"]) for r in ranges]
    rms0 = [float(t0["metrics"][r]["tail_rms"]) for r in ranges]
    rmsb = [float(tb["metrics"][r]["tail_rms"]) for r in ranges]

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.8), dpi=300)
    fig.suptitle(
        f"Turret Dart — Stage-1 Bullseye Tracker: {len(trials)}-Trial Webots Optuna Optimization (Trial 0 vs Trial #{best_id})\n"
        f"Overall Lock Rate: {t0['avg_lock']:.1f}% → {tb['avg_lock']:.1f}% (+{tb['avg_lock'] - t0['avg_lock']:.1f} pp) | Mean RMS: {tb['avg_rms']:.3f}°",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Convergence
    ax1 = axes[0, 0]
    ax1.scatter(t_nums, costs, s=22, alpha=0.58, color=PALETTE["sky"], label="Optuna Trials")
    ax1.step(t_nums, bsf, where="post", color=PALETTE["navy"], lw=2.1, label="Best-So-Far Envelope")
    ax1.axvline(n_startup, color=PALETTE["amber"], ls="--", lw=1.3, label=f"Startup End ({n_startup})")
    ax1.scatter([0], [costs[0]], color=PALETTE["crimson"], s=95, zorder=5, label=f"Baseline T#0 ({costs[0]:.2f})")
    ax1.scatter([best_id], [tb["cost"]], marker="*", color=PALETTE["teal"], s=160, zorder=6, label=f"Best T#{best_id} ({tb['cost']:.2f})")
    ax1.set_title("1. Optuna TPE Cost Convergence (6-D Search Space)")
    ax1.set_xlabel("Trial Index")
    ax1.set_ylabel("Robust Objective Cost (Lower is Better)")
    ax1.legend(loc="upper right", fontsize=8.0)
    style_axes(ax1)

    # Panel 2: Per-Range Lock Retention
    ax2 = axes[0, 1]
    b1 = ax2.bar(x - w / 2, lock0, w, label="Baseline (Trial 0)", color=PALETTE["light_gray"], edgecolor="#334155")
    b2 = ax2.bar(x + w / 2, lockb, w, label=f"Optuna Best (Trial #{best_id})", color=PALETTE["teal"], edgecolor="#0F5132")
    for r in b1:
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=7.6, color="#334155")
    for r in b2:
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["teal"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(range_labels, fontweight="bold")
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Lock Retention Rate (%)")
    ax2.set_title("2. Per-Range Bullseye Lock Retention (1.0 m – 3.0 m)")
    ax2.legend(loc="upper left", fontsize=8.4)
    style_axes(ax2, grid_axis="y")

    # Panel 3: Per-Range Tail RMS
    ax3 = axes[1, 0]
    b1 = ax3.bar(x - w / 2, rms0, w, label="Baseline (Trial 0)", color=PALETTE["light_gray"], edgecolor="#334155")
    b2 = ax3.bar(x + w / 2, rmsb, w, label=f"Optuna Best (Trial #{best_id})", color=PALETTE["navy"], edgecolor="#1E293B")
    for r in b1:
        ax3.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.04, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=7.6, color="#334155")
    for r in b2:
        ax3.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.04, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["navy"])
    ax3.set_xticks(x)
    ax3.set_xticklabels(range_labels, fontweight="bold")
    ax3.set_ylim(0, max(max(rms0), max(rmsb)) * 1.24)
    ax3.set_ylabel("Tail RMS Error (°)")
    ax3.set_title("3. Per-Range Steady-State RMS Error (°)")
    ax3.legend(loc="upper right", fontsize=8.4)
    style_axes(ax3, grid_axis="y")

    # Panel 4: Summary Table
    ax4 = axes[1, 1]
    ax4.axis("off")
    ax4.set_title("4. Dart Tracker Optuna Summary", pad=10)
    rows_meta = [
        ("Robust Cost", f"{t0['cost']:.3f}", f"{tb['cost']:.3f}", f"{((tb['cost']-t0['cost'])/t0['cost'])*100:+.1f}%", True),
        ("Mean Lock Rate", f"{t0['avg_lock']:.1f}%", f"{tb['avg_lock']:.1f}%", f"{tb['avg_lock']-t0['avg_lock']:+.1f} pp", True),
        ("2.2 m Lock Rate", f"{t0['metrics']['220cm']['tail_lock_pct']:.1f}%", f"{tb['metrics']['220cm']['tail_lock_pct']:.1f}%", f"{tb['metrics']['220cm']['tail_lock_pct']-t0['metrics']['220cm']['tail_lock_pct']:+.1f} pp", True),
        ("Mean Tail RMS", f"{t0['avg_rms']:.3f}°", f"{tb['avg_rms']:.3f}°", f"{((tb['avg_rms']-t0['avg_rms'])/t0['avg_rms'])*100:+.1f}%", True),
        ("Mean Settling Time", f"{t0['avg_settling']:.3f} s", f"{tb['avg_settling']:.3f} s", f"{((tb['avg_settling']-t0['avg_settling'])/t0['avg_settling'])*100:+.1f}%", True),
        ("Actuator Flip Rate", f"{t0['avg_flip']:.2f}%", f"{tb['avg_flip']:.2f}%", "Low (<0.5%)", True),
    ]
    tbl_rows = [["Metric", "Trial 0 (Base)", f"Trial #{best_id} (Opt)", "Delta"]] + [r[:4] for r in rows_meta]
    tbl = ax4.table(cellText=tbl_rows, colWidths=[0.30, 0.22, 0.22, 0.26], loc="center", cellLoc="center")
    tbl.scale(1.0, 1.85)
    style_table(tbl, font_size=8.6)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        elif c == 0:
            cell.set_text_props(fontweight="bold", ha="left")
        elif c == 3:
            cell.set_text_props(fontweight="bold", color=PALETTE["teal"])

    fig.tight_layout(rect=[0, 0.01, 1, 0.93])
    out = OUT_DIR / "python_fig4_dart_tracker_optuna.png"
    safe_savefig(fig, out)
    print(f"[FIG 4 OK] {out}")


if __name__ == "__main__":
    generate_fig1_windage_ilc()
    generate_fig2_ballistics_and_speed()
    generate_fig3_post_frame_alignment()
    generate_fig4_dart_tracker_optuna()
    print("All Turret Dart figures regenerated successfully.")
