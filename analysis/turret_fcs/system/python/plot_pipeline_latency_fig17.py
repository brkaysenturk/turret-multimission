#!/usr/bin/env python3
"""
================================================================================
MODUL: UCTAN UCA BORU HATTI GECIKME DAGILIMI GRAFIGI (FIG 17)
================================================================================
Gercek saha telemetrisinden (telemetry_test_20261025_054723.csv) olculen PC islem
gecikmesini (latency_ms) ve CONFIG.ballistics.system_latency_s (90.0 ms) uctan
uca gecikme butcesini 300 DPI akademik grafik olarak uretir.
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

from turret_fcs.config import CONFIG

FIG_DIR = PROJECT_ROOT / "turret_fcs" / "analysis" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = PROJECT_ROOT / "turret_fcs" / "logs" / "2026-10-25" / "telemetry_test_20261025_054723.csv"

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


def generate_fig17():
    with open(LOG_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    lat = np.array([float(r["latency_ms"]) for r in rows if float(r.get("latency_ms", 0)) > 0])
    lat_clean = lat[lat < 80.0]
    med_ms = float(np.median(lat_clean))
    p95_ms = float(np.percentile(lat_clean, 95))
    mean_ms = float(np.mean(lat_clean))

    # Donanim gecikme bilesenleri: Saf tasima gecikmesi (theta) vs 1. derece servo lag (tau) ayri tutulur
    total_budget_ms = CONFIG.ballistics.system_latency_s * 1000.0
    cam_usb_ms = 33.3   # 30 FPS pozlama + USB UVC aktarim (1 kare)
    pc_proc_ms = med_ms
    uart_stm_ms = 10.0  # 115200 baud TX + 100 Hz STM32 cevrimi
    transport_sum_ms = cam_usb_ms + pc_proc_ms + uart_stm_ms
    servo_lag_ms = CONFIG.mount.servo_tau * 1000.0  # 30.0 ms FOPDT zaman sabiti

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Gercek PC Islem Gecikmesi Histogrami (YOLO + Kalman + P/RL + HUD)
    ax1.hist(lat_clean, bins=45, color="#1565C0", alpha=0.82, edgecolor="white")
    ax1.axvline(med_ms, color="#D32F2F", ls="--", lw=2.0, label=f"Medyan: {med_ms:.2f} ms")
    ax1.axvline(p95_ms, color="#E65100", ls=":", lw=2.0, label=f"p95: {p95_ms:.2f} ms")
    ax1.axvline(33.33, color="#2E7D32", ls="-.", lw=1.6, label="30 FPS Kare Butcesi (33.3 ms)")
    ax1.set_title("1. Gercek Saha PC Dongu Islem Gecikmesi (n=%d kare)" % len(lat_clean), fontsize=11, fontweight="bold")
    ax1.set_xlabel("PC Islem Suresi: YOLO + FCS + HUD (ms)", fontsize=10)
    ax1.set_ylabel("Kare Sayisi", fontsize=10)
    ax1.grid(True, ls="--", alpha=0.5)
    ax1.legend(loc="upper right", framealpha=0.92, fontsize=9)

    # Panel 2: Tasima Gecikmesi Butcesi vs Ayri Servo Zaman Sabiti (tau)
    stages = [
        "C270 Pozlama +\nUSB (Tasima)",
        "PC Islem\n(Medyan Tasima)",
        "UART TX +\nSTM32 (Tasima)",
        "Servo Lag (tau)\n(Ayri Dinamik Kutup)",
    ]
    vals = [cam_usb_ms, pc_proc_ms, uart_stm_ms, servo_lag_ms]
    colors = ["#0284C7", "#1565C0", "#7C3AED", "#E65100"]

    bars = ax2.barh(stages, vals, color=colors, alpha=0.88, height=0.55)
    bars[3].set_hatch("//")
    for bar, val in zip(bars, vals, strict=False):
        ax2.text(val + 0.8, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f} ms", va="center", fontsize=9.5, fontweight="bold")
    ax2.axvline(transport_sum_ms, color="#1565C0", ls=":", lw=1.8, label=f"Olculen Tasima Toplami = {transport_sum_ms:.1f} ms")
    ax2.axvline(total_budget_ms, color="#B71C1C", ls="--", lw=1.8, label=f"CONFIG.system_latency_s (theta) = {total_budget_ms:.1f} ms")
    ax2.set_title(
        f"2. Saf Tasima (~{transport_sum_ms:.1f} ms) vs Ayri Servo tau ({servo_lag_ms:.1f} ms) | Ort PC: {mean_ms:.1f} ms",
        fontsize=10.5, fontweight="bold",
    )
    ax2.set_xlabel("Gecikme Katkisi (ms)", fontsize=10)
    ax2.set_xlim(0, max(total_budget_ms, transport_sum_ms, servo_lag_ms) + 25.0)
    ax2.grid(True, axis="x", ls="--", alpha=0.5)
    ax2.legend(loc="lower right", framealpha=0.92, fontsize=8.8)

    plt.tight_layout()
    out_png = FIG_DIR / "python_fig17_pipeline_latency_breakdown.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] {out_png} uretildi (med={med_ms:.2f} ms, p95={p95_ms:.2f} ms)")


if __name__ == "__main__":
    generate_fig17()
