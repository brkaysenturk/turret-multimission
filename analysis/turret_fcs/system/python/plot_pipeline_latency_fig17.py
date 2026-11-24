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
LOG_FILE = PROJECT_ROOT / "turret_fcs" / "logs" / "2026-10-25" / "telemetry_test_20261025_054723.csv"

apply_thesis_style()


def generate_fig17():
    with open(LOG_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    lat = np.array([float(r["latency_ms"]) for r in rows if float(r.get("latency_ms", 0)) > 0])
    lat_clean = lat[lat < 80.0]
    med_ms = float(np.median(lat_clean))
    p95_ms = float(np.percentile(lat_clean, 95))
    mean_ms = float(np.mean(lat_clean))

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

    # Panel 2: Transport Delay Budget vs Separate Servo Lag (tau)
    stages = [
        "C270 Exposure +\nUSB (Transport)",
        "PC Processing\n(Median Transport)",
        "UART TX +\nSTM32 (Transport)",
        "Servo Lag (τ)\n(Separate Pole)",
    ]
    vals = [cam_usb_ms, pc_proc_ms, uart_stm_ms, servo_lag_ms]
    colors = [PALETTE["sky"], PALETTE["navy"], PALETTE["purple"], PALETTE["amber"]]

    bars = ax2.barh(stages, vals, color=colors, alpha=0.88, height=0.55)
    bars[3].set_hatch("//")
    for bar, val in zip(bars, vals, strict=False):
        ax2.text(
            val + 0.9,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f} ms",
            va="center",
            fontsize=9.2,
            fontweight="bold",
        )
    ax2.axvline(
        transport_sum_ms,
        color=PALETTE["navy"],
        ls=":",
        lw=1.8,
        label=f"Measured Transport Sum = {transport_sum_ms:.1f} ms",
    )
    ax2.axvline(
        total_budget_ms,
        color=PALETTE["crimson"],
        ls="--",
        lw=1.8,
        label=f"CONFIG.system_latency_s (θ) = {total_budget_ms:.1f} ms",
    )
    ax2.set_title(
        f"2. Pure Transport (~{transport_sum_ms:.1f} ms) vs Servo Lag τ ({servo_lag_ms:.1f} ms) | Mean PC: {mean_ms:.1f} ms",
        fontsize=10.4,
    )
    ax2.set_xlabel("Latency Contribution (ms)")
    ax2.set_xlim(0, max(total_budget_ms, transport_sum_ms, servo_lag_ms) + 26.0)
    ax2.legend(loc="lower right", fontsize=8.8)
    style_axes(ax2, grid_axis="x")

    fig.tight_layout()
    out_png = FIG_DIR / "python_fig17_pipeline_latency_breakdown.png"
    safe_savefig(fig, out_png)
    print(f"[OK] Saved {out_png} (med={med_ms:.2f} ms, p95={p95_ms:.2f} ms)")


if __name__ == "__main__":
    generate_fig17()
