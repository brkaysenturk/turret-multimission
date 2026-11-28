#!/usr/bin/env python3
"""
================================================================================
MODULE: END-TO-END PIPELINE LATENCY BREAKDOWN PLOTTER (FIG 17)
================================================================================
Plots measured PC loop processing latency (`latency_ms`) from field telemetry
(`telemetry_test_20261025_054723.csv`) alongside the end-to-end transport delay
budget (`CONFIG.ballistics.system_latency_s`) and actuator time constant (`tau`).
================================================================================
"""

import csv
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
)
from turret_fcs.config import CONFIG  # noqa: E402

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_fcs" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = PROJECT_ROOT / "logs" / "turret_fcs" / "2026-10-25" / "telemetry_test_20261025_054723.csv"
if not LOG_FILE.exists():
    LOG_FILE = PROJECT_ROOT / "turret_fcs" / "logs" / "2026-10-25" / "telemetry_test_20261025_054723.csv"

apply_thesis_style()


def generate_fig17():
    with open(LOG_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    lat = np.array([float(r["latency_ms"]) for r in rows if float(r.get("latency_ms", 0)) > 0])
    lat_clean = lat[lat < 80.0]
    med_ms = float(np.median(lat_clean))
    p95_ms = float(np.percentile(lat_clean, 95))

    total_budget_ms = CONFIG.ballistics.system_latency_s * 1000.0
    cam_usb_ms = 33.3
    pc_proc_ms = med_ms
    uart_stm_ms = 10.0
    transport_sum_ms = cam_usb_ms + pc_proc_ms + uart_stm_ms
    servo_lag_ms = CONFIG.mount.servo_tau * 1000.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    # Panel 1: Measured PC Loop Latency Histogram
    ax1.hist(lat_clean, bins=45, color=PALETTE["navy"], alpha=0.82, edgecolor="white")
    ax1.axvline(med_ms, color=PALETTE["crimson"], ls="--", lw=2.0, label=f"Median: {med_ms:.2f} ms")
    ax1.axvline(p95_ms, color=PALETTE["amber"], ls=":", lw=2.0, label=f"95th Percentile: {p95_ms:.2f} ms")
    ax1.axvline(33.33, color=PALETTE["teal"], ls="-.", lw=1.7, label="30 FPS Frame Budget (33.3 ms)")
    ax1.set_title(f"1. Field PC Loop Processing Latency (n = {len(lat_clean)} frames)")
    ax1.set_xlabel("PC Processing Time: YOLO + FCS + HUD (ms)")
    ax1.set_ylabel("Frame Count")
    ax1.legend(loc="upper right", fontsize=9.0)
    style_axes(ax1)

    # Panel 2: Stacked End-to-End Transport Budget vs Separate Servo Lag (tau)
    margin_ms = max(0.0, total_budget_ms - transport_sum_ms)
    y_pos = np.array([1.0, 0.0])

    ax2.barh(1.0, cam_usb_ms, height=0.42, color=PALETTE["sky"], edgecolor="#1E293B", lw=0.7, label=f"C270 Exposure+USB ({cam_usb_ms:.1f} ms)")
    ax2.barh(1.0, pc_proc_ms, left=cam_usb_ms, height=0.42, color=PALETTE["navy"], edgecolor="#1E293B", lw=0.7, label=f"PC YOLO+FCS ({pc_proc_ms:.1f} ms)")
    ax2.barh(1.0, uart_stm_ms, left=cam_usb_ms + pc_proc_ms, height=0.42, color=PALETTE["purple"], edgecolor="#1E293B", lw=0.7, label=f"UART+STM32 ({uart_stm_ms:.1f} ms)")
    if margin_ms > 0.0:
        ax2.barh(
            1.0,
            margin_ms,
            left=transport_sum_ms,
            height=0.42,
            color="#E2E8F0",
            edgecolor="#64748B",
            hatch="///",
            lw=0.8,
            label=f"Sync / Jitter Budget (+{margin_ms:.1f} ms)",
        )

    ax2.barh(
        0.0,
        servo_lag_ms,
        height=0.42,
        color=PALETTE["amber"],
        edgecolor="#1E293B",
        hatch="//",
        lw=0.7,
        label=f"Servo Pole Lag τ ({servo_lag_ms:.1f} ms, separate)",
    )

    ax2.text(cam_usb_ms * 0.5, 1.0, f"{cam_usb_ms:.1f}", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
    ax2.text(cam_usb_ms + pc_proc_ms * 0.5, 1.0, f"{pc_proc_ms:.1f}", va="center", ha="center", color="white", fontsize=8.0, fontweight="bold")
    ax2.text(cam_usb_ms + pc_proc_ms + uart_stm_ms * 0.5, 1.0, f"{uart_stm_ms:.0f}", va="center", ha="center", color="white", fontsize=8.0, fontweight="bold")
    if margin_ms > 10.0:
        ax2.text(
            transport_sum_ms + margin_ms * 0.5,
            1.0,
            f"+{margin_ms:.1f}",
            va="center",
            ha="center",
            color="#1E293B",
            fontsize=8.2,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
        )
    ax2.text(total_budget_ms + 1.8, 1.0, f"{total_budget_ms:.0f} ms (θ)", va="center", ha="left", fontsize=9.0, fontweight="bold", color=PALETTE["crimson"])
    ax2.text(servo_lag_ms + 1.8, 0.0, f"{servo_lag_ms:.1f} ms (τ, 1st-order pole)", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#92400E")

    ax2.axvline(transport_sum_ms, color=PALETTE["navy"], ls=":", lw=1.6)
    ax2.axvline(81.5, color=PALETTE["teal"], ls="-.", lw=1.6, label="Optical Step Onset (81.5 ms, Fig 18)")
    ax2.axvline(total_budget_ms, color=PALETTE["crimson"], ls="--", lw=1.7)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["End-to-End\nTransport (θ)", "Servo Lag\nPole (τ)"], fontsize=9.5, fontweight="bold")
    ax2.set_ylim(-0.55, 1.55)
    ax2.set_title(
        f"2. Stacked Transport Budget ({transport_sum_ms:.1f} ms → {total_budget_ms:.0f} ms θ) vs Servo Pole τ ({servo_lag_ms:.1f} ms)",
        fontsize=10.0,
    )
    ax2.set_xlabel("Latency Contribution (ms)")
    ax2.set_xlim(0, max(total_budget_ms, transport_sum_ms) + 28.0)
    ax2.legend(loc="lower right", fontsize=7.6, ncol=2)
    style_axes(ax2, grid_axis="x")

    fig.tight_layout()
    out_png = FIG_DIR / "python_fig17_pipeline_latency_breakdown.png"
    safe_savefig(fig, out_png)
    print(f"[OK] Saved {out_png} (med={med_ms:.2f} ms, p95={p95_ms:.2f} ms)")


if __name__ == "__main__":
    generate_fig17()
