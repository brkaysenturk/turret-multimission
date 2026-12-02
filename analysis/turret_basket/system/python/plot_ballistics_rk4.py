#!/usr/bin/env python3
"""
================================================================================
MODUL: TURRET BASKET AERODINAMIK RK4 BALISTIK YORINGE VE TOLERANS ANALIZI
================================================================================
2. Asama Basket Balistigi icin 300 DPI tez figurleri uretir:
  1. python_fig1_ballistic_trajectories_rk4.png:
     - Karesel hava direncli 4. derece Runge-Kutta (RK4) yoringeleri
     - 1.2m, 1.8m, 2.4m, 3.0m mesafelerde kupa kesit geometrisi ve agiz girisi
     - Kupa mesafesine gore giris acisi ve ucus suresi egrileri
  2. python_fig3_basket_tolerance_heatmap.png:
     - 2.0 m nominal mesafede dusus sapma kontur haritasi ve tolerans zarfi
================================================================================
"""

import math
import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

TABLE_REL_Y = -0.3287
RIM_REL_Y = -0.2222
BOTTOM_REL_Y = -0.3137
CUP_OUTER_R = float(CONFIG.cup.mouth_diameter_m) / 2.0
CUP_INNER_R = float(CONFIG.cup.inner_mouth_diameter_m) / 2.0
K_DRAG = CONFIG.ballistics.drag_k
GRAVITY = CONFIG.ballistics.gravity


def simulate_full_trajectory(
    dist_m: float,
    v0: float,
    theta_launch_deg: float,
    dt: float = 0.0005,
    rim_y: float = RIM_REL_Y,
):
    """Simulate full RK4 trajectory of 1.2 g foam dart under quadratic air drag."""
    theta_rad = math.radians(theta_launch_deg)
    vx = v0 * math.cos(theta_rad)
    vy = v0 * math.sin(theta_rad)
    x, y, t = 0.0, 0.0, 0.0

    xs, ys, times = [0.0], [0.0], [0.0]
    hit_event = "FLIGHT"

    while t < 2.0:
        step_dt = dt

        def deriv(s_vx, s_vy):
            spd = math.hypot(s_vx, s_vy)
            ax = -K_DRAG * spd * s_vx
            ay = -GRAVITY - K_DRAG * spd * s_vy
            return s_vx, s_vy, ax, ay

        vx1, vy1, ax1, ay1 = deriv(vx, vy)
        vx2, vy2, ax2, ay2 = deriv(vx + 0.5 * step_dt * ax1, vy + 0.5 * step_dt * ay1)
        vx3, vy3, ax3, ay3 = deriv(vx + 0.5 * step_dt * ax2, vy + 0.5 * step_dt * ay2)
        vx4, vy4, ax4, ay4 = deriv(vx + step_dt * ax3, vy + step_dt * ay3)

        x += (step_dt / 6.0) * (vx1 + 2.0 * vx2 + 2.0 * vx3 + vx4)
        y += (step_dt / 6.0) * (vy1 + 2.0 * vy2 + 2.0 * vy3 + vy4)
        vx += (step_dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vy += (step_dt / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4)
        t += step_dt

        xs.append(x)
        ys.append(y)
        times.append(t)

        if vy < 0.0 and y <= (rim_y - 0.005):
            if (dist_m - CUP_INNER_R) <= x <= (dist_m + CUP_INNER_R):
                hit_event = "BASKET"
                break
            elif (dist_m - CUP_OUTER_R) <= x < (dist_m - CUP_INNER_R):
                hit_event = "FRONT_WALL"
                break

        if (dist_m - CUP_OUTER_R) <= x < (dist_m - CUP_INNER_R):
            if y < rim_y:
                hit_event = "FRONT_WALL"
                break

        if vy < 0.0 and y <= (rim_y - 0.005):
            if x < (dist_m - CUP_OUTER_R):
                hit_event = "TABLE_SHORT"
            else:
                hit_event = "OVERSHOOT"
            break

    entry_angle_deg = math.degrees(math.atan2(vy, vx))
    speed_end = math.hypot(vx, vy)
    return np.array(xs), np.array(ys), np.array(times), hit_event, entry_angle_deg, speed_end


def solve_table_cup_3d(ai: RLBallistics, cup_x_m: float, rim_y_world: float = RIM_REL_Y):
    """Solve 3D CAD muzzle-tip launch parameters for a cup sitting on the horizontal table."""
    th_deg = 23.5
    for _ in range(3):
        th_rad = math.radians(th_deg)
        r_muz = 0.075 * math.cos(th_rad) - 0.0256 * math.sin(th_rad)
        z_muz = 0.075 * math.sin(th_rad) + 0.0256 * math.cos(th_rad)
        d_fl = max(0.50, cup_x_m - r_muz)
        dz_3d = rim_y_world - z_muz
        lp = ai.compute_launch_parameters(d_fl, dz_3d)
        th_deg = lp.tilt_offset_deg
    th_rad = math.radians(lp.tilt_offset_deg)
    r_muz = 0.075 * math.cos(th_rad) - 0.0256 * math.sin(th_rad)
    z_muz = 0.075 * math.sin(th_rad) + 0.0256 * math.cos(th_rad)
    d_fl = max(0.50, cup_x_m - r_muz)
    dz_3d = rim_y_world - z_muz
    return lp, d_fl, dz_3d, r_muz, z_muz


def draw_cup(ax, cup_x: float, scale_note: bool = False):
    """Draw cup cross-section with handle on the table surface."""
    cup_h = RIM_REL_Y - TABLE_REL_Y
    body = patches.Rectangle(
        (cup_x - CUP_OUTER_R, TABLE_REL_Y),
        CUP_OUTER_R * 2,
        cup_h,
        facecolor="#CBD5E1",
        edgecolor="#334155",
        linewidth=1.3,
        zorder=3,
    )
    ax.add_patch(body)

    cavity = patches.Rectangle(
        (cup_x - CUP_INNER_R, BOTTOM_REL_Y),
        CUP_INNER_R * 2,
        (RIM_REL_Y - BOTTOM_REL_Y),
        facecolor="#DBEAFE",
        edgecolor=PALETTE["navy"],
        linewidth=1.1,
        zorder=4,
    )
    ax.add_patch(cavity)

    handle_x = cup_x + CUP_OUTER_R
    handle_y = TABLE_REL_Y + cup_h * 0.25
    handle_h = cup_h * 0.50
    handle = patches.Arc(
        (handle_x, handle_y + handle_h / 2.0),
        0.035,
        handle_h,
        angle=0,
        theta1=-90,
        theta2=90,
        color="#475569",
        linewidth=2.0,
        zorder=2,
    )
    ax.add_patch(handle)

    ax.plot([cup_x - CUP_OUTER_R, cup_x + CUP_OUTER_R], [RIM_REL_Y, RIM_REL_Y], color=PALETTE["navy"], linewidth=1.8, zorder=5)

    if scale_note:
        ax.text(
            cup_x,
            TABLE_REL_Y - 0.016,
            f"Cup {cup_x:.1f} m",
            ha="center",
            va="top",
            fontsize=8.4,
            fontweight="bold",
            color="#0F172A",
            zorder=6,
        )


def plot_fig1_trajectories():
    """Figure 1: RK4 Ballistic Trajectories and Cup-Rim Entry Dynamics."""
    fig = plt.figure(figsize=(15.0, 10.8), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.4, 1.0], hspace=0.32, wspace=0.22)

    ai = RLBallistics()

    raw_cases = [
        {"dist": 1.2, "col": PALETTE["navy"]},
        {"dist": 1.8, "col": PALETTE["teal"]},
        {"dist": 2.4, "col": PALETTE["amber"]},
        {"dist": 3.0, "col": PALETTE["crimson"]},
    ]
    test_cases = []
    for rc in raw_cases:
        d_val = rc["dist"]
        lp_val, d_fl, dz_3d, r_muz, z_muz = solve_table_cup_3d(ai, d_val, RIM_REL_Y)
        _, _, ts_val, ev_val, _, _ = simulate_full_trajectory(d_fl, lp_val.speed_mps, lp_val.tilt_offset_deg, rim_y=dz_3d)
        tof_ms = int(round(ts_val[-1] * 1000.0))
        test_cases.append(
            {
                "dist": d_fl,
                "raw_dist": d_val,
                "dz_3d": dz_3d,
                "r_muz": r_muz,
                "z_muz": z_muz,
                "event": ev_val,
                "v0": lp_val.speed_mps,
                "theta": lp_val.tilt_offset_deg,
                "col": rc["col"],
                "label": f"Target {d_val:.1f} m (3D d_fl={d_fl:.2f} m, v0={lp_val.speed_mps:.2f} m/s, pitch={lp_val.tilt_offset_deg:.1f}°, ToF={tof_ms} ms)",
            }
        )

    # Panel 1 (Top wide): Trajectories
    ax_main = fig.add_subplot(gs[0, :])
    ax_main.axhline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2, label="Turret Pivot Reference Elevation (y = 0.0 m)")
    ax_main.axhline(TABLE_REL_Y, color="#78350F", linestyle="-", linewidth=2.8, alpha=0.85, label="Table Surface (y = -0.329 m)")

    turret_box = patches.Rectangle(
        (-0.13, TABLE_REL_Y), 0.13, abs(TABLE_REL_Y), facecolor="#475569", edgecolor="#1E293B", linewidth=1.4, zorder=3
    )
    ax_main.add_patch(turret_box)
    ax_main.plot([0, 0.08], [0, 0.032], color="#0F172A", linewidth=3.8, zorder=4)
    ax_main.text(-0.065, TABLE_REL_Y + 0.05, "Pan-Tilt\nTurret", ha="center", fontsize=7.8, fontweight="bold", color="white")

    for tc in test_cases:
        d, d_raw, dz_3d, r_muz, z_muz = tc["dist"], tc["raw_dist"], tc["dz_3d"], tc["r_muz"], tc["z_muz"]
        v0, theta, col, lbl = tc["v0"], tc["theta"], tc["col"], tc["label"]
        xs, ys, ts, _, _, _ = simulate_full_trajectory(d, v0, theta, rim_y=dz_3d)
        xs_w = xs + r_muz
        ys_w = ys + z_muz

        ax_main.plot(xs_w, ys_w, color=col, linewidth=2.2, label=lbl, zorder=5)
        apex_idx = int(np.argmax(ys_w))
        ax_main.plot(xs_w[apex_idx], ys_w[apex_idx], marker="^", color=col, markersize=7.5, zorder=6)
        ax_main.text(
            xs_w[apex_idx] - (0.04 if d_raw <= 1.3 else 0.0),
            ys_w[apex_idx] + 0.022,
            f"+{ys_w[apex_idx]:.2f} m",
            ha="center",
            fontsize=8.2,
            color=col,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
            zorder=7,
        )

        draw_cup(ax_main, d_raw, scale_note=True)
        ax_main.plot(xs_w[-1], ys_w[-1], marker="*", color="#FACC15", markersize=13, markeredgecolor="#854D0E", markeredgewidth=1.1, zorder=8)

    ax_main.set_title(
        f"Turret Basket: Aerodynamic RK4 Ballistic Trajectories and Cup-Rim Entry Dynamics\n"
        f"4th-Order Runge-Kutta with Quadratic Drag (k_drag={K_DRAG:.4f} 1/m) and Stage-2 Residual PPO Policy",
        pad=10,
    )
    ax_main.set_xlabel("Horizontal Distance x (m)")
    ax_main.set_ylabel("Vertical Height y (m)")
    ax_main.set_xlim(-0.20, 3.25)
    ax_main.set_ylim(-0.41, 0.35)
    ax_main.legend(loc="upper right", fontsize=8.6)
    style_axes(ax_main)

    # Panel 2 (Bottom left): Entry Steepness Angle
    ax_sub1 = fig.add_subplot(gs[1, 0])
    fine_dists = np.linspace(1.0, 3.1, 30)
    fine_angles, fine_times, fine_speeds = [], [], []
    for fd in fine_dists:
        lp_f, d_fl, dz_3d, _, _ = solve_table_cup_3d(ai, float(fd), RIM_REL_Y)
        _, _, ts_c, _, ang_c, v_c = simulate_full_trajectory(d_fl, lp_f.speed_mps, lp_f.tilt_offset_deg, rim_y=dz_3d)
        fine_angles.append(abs(ang_c))
        fine_times.append(ts_c[-1] * 1000.0)
        fine_speeds.append(v_c)

    ax_sub1.plot(fine_dists, fine_angles, color=PALETTE["purple"], linewidth=2.2, marker="o", markersize=4, label="Cup-Rim Entry Angle")
    ax_sub1.axhline(30.0, color=PALETTE["teal"], linestyle="--", linewidth=1.4, label="Safe Steep Entry Threshold (≥ 30°)")
    ax_sub1.fill_between(fine_dists, 30.0, 50.0, color="#D1FAE5", alpha=0.45, label="Optimal Basket Zone")
    ax_sub1.set_title("Cup-Rim Entry Steepness Angle vs Range")
    ax_sub1.set_xlabel("Cup Range (m)")
    ax_sub1.set_ylabel("Entry Angle (°)")
    ax_sub1.set_ylim(20, 48)
    ax_sub1.legend(loc="lower right", fontsize=8.5)
    style_axes(ax_sub1)

    # Panel 3 (Bottom right): Time of Flight & Impact Speed
    ax_sub2 = fig.add_subplot(gs[1, 1])
    ax_sub2.plot(fine_dists, fine_times, color=PALETTE["navy"], linewidth=2.2, marker="s", markersize=4, label="Time of Flight (ToF, ms)")
    ax_sub2_twin = ax_sub2.twinx()
    ax_sub2_twin.plot(fine_dists, fine_speeds, color=PALETTE["amber"], linewidth=2.0, linestyle="--", label="Entry Speed (m/s)")
    ax_sub2_twin.set_ylabel("Dart Entry Speed (m/s)", color=PALETTE["amber"])
    ax_sub2_twin.tick_params(colors=PALETTE["amber"])

    ax_sub2.set_title("Time of Flight and Entry Speed vs Range")
    ax_sub2.set_xlabel("Cup Range (m)")
    ax_sub2.set_ylabel("Time of Flight (ms)", color=PALETTE["navy"])
    ax_sub2.tick_params(colors=PALETTE["navy"])
    ax_sub2.set_ylim(200, 650)
    style_axes(ax_sub2)
    ax_sub2_twin.spines["top"].set_visible(False)
    ax_sub2_twin.spines["right"].set_visible(True)
    ax_sub2_twin.spines["right"].set_color(PALETTE["amber"])
    ax_sub2_twin.grid(False)

    lines1, labels1 = ax_sub2.get_legend_handles_labels()
    lines2, labels2 = ax_sub2_twin.get_legend_handles_labels()
    ax_sub2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    out_path = FIG_DIR / "python_fig1_ballistic_trajectories_rk4.png"
    safe_savefig(fig, out_path)
    print(f"[FIG 1 OK] Regenerated: {out_path}")


def plot_fig3_tolerance_heatmap():
    """Figure 3: Ballistic Error Tolerance Envelopes and Basket Success Map (2.0 m Nominal)."""
    from matplotlib.colors import ListedColormap

    fig, (ax_heat, ax_scatter) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=300)

    d_nom = 2.0
    ai = RLBallistics()
    lp_nom = ai.compute_launch_parameters(d_nom, RIM_REL_Y)
    v_nom = lp_nom.speed_mps
    th_nom = lp_nom.tilt_offset_deg

    n_pts = 75
    d_thetas = np.linspace(-1.4, +1.4, n_pts)
    d_vels = np.linspace(-0.35, +0.35, n_pts)

    miss_dist_grid = np.zeros((n_pts, n_pts))
    hit_class_grid = np.zeros((n_pts, n_pts))

    for i, dv in enumerate(d_vels):
        for j, dth in enumerate(d_thetas):
            xs, _, _, event, _, _ = simulate_full_trajectory(d_nom, v_nom + dv, th_nom + dth)
            miss_dist_grid[i, j] = (xs[-1] - d_nom) * 1000.0
            hit_class_grid[i, j] = {"BASKET": 0, "FRONT_WALL": 1, "TABLE_SHORT": 2}.get(event, 3)

    extent = [d_thetas[0], d_thetas[-1], d_vels[0], d_vels[-1]]
    im = ax_heat.imshow(miss_dist_grid, extent=extent, origin="lower", cmap=plt.cm.coolwarm, aspect="auto", vmin=-120, vmax=120)
    cbar = plt.colorbar(im, ax=ax_heat)
    cbar.set_label("Landing Deviation from Cup Center (mm)")

    inner_mm = CUP_INNER_R * 1000.0
    cs = ax_heat.contour(
        d_thetas,
        d_vels,
        miss_dist_grid,
        levels=[-inner_mm, inner_mm],
        colors=[PALETTE["teal"], PALETTE["teal"]],
        linewidths=2.2,
        linestyles="--",
    )
    ax_heat.clabel(cs, inline=True, fmt="%1.0f mm", fontsize=8.5)

    ax_heat.plot(
        0,
        0,
        marker="*",
        color="#FACC15",
        markersize=14,
        markeredgecolor="#854D0E",
        label=f"Optimal Policy (v₀={v_nom:.2f} m/s, pitch={th_nom:.1f}°)",
    )
    ax_heat.set_title("Turret Basket: 2.0 m Landing Deviation Contour Map", pad=10)
    ax_heat.set_xlabel("Pitch Angle Error (°)")
    ax_heat.set_ylabel("Flywheel Speed Error (m/s)")
    ax_heat.legend(loc="upper left", fontsize=8.5)
    style_axes(ax_heat, keep_box=True)

    cmap_cls = ListedColormap([PALETTE["teal"], PALETTE["crimson"], PALETTE["amber"], PALETTE["purple"]])
    ax_scatter.imshow(hit_class_grid, extent=extent, origin="lower", cmap=cmap_cls, vmin=-0.5, vmax=3.5, aspect="auto", alpha=0.82)
    legend_patches = [
        patches.Patch(facecolor=PALETTE["teal"], edgecolor="#1E293B", label="SUCCESSFUL BASKET (Inside Cup)"),
        patches.Patch(facecolor=PALETTE["crimson"], edgecolor="#1E293B", label="Front Wall Impact"),
        patches.Patch(facecolor=PALETTE["amber"], edgecolor="#1E293B", label="Short Shot on Table"),
        patches.Patch(facecolor=PALETTE["purple"], edgecolor="#1E293B", label="Overshoot Past Cup"),
    ]
    ax_scatter.plot(0, 0, marker="*", color="#FACC15", markersize=14, markeredgecolor="#854D0E")
    ax_scatter.set_title("Cup Tolerance Envelope (2.0 m Nominal, Continuous Map)", pad=10)
    ax_scatter.set_xlabel("Pitch Angle Error (°)")
    ax_scatter.set_ylabel("Flywheel Speed Error (m/s)")
    ax_scatter.legend(handles=legend_patches, loc="upper left", fontsize=8.3, framealpha=0.94)
    style_axes(ax_scatter, keep_box=True)

    fig.tight_layout()
    out_path = FIG_DIR / "python_fig3_basket_tolerance_heatmap.png"
    safe_savefig(fig, out_path)
    print(f"[FIG 3 OK] Regenerated: {out_path}")


if __name__ == "__main__":
    plot_fig1_trajectories()
    plot_fig3_tolerance_heatmap()
