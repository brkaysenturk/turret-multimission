#!/usr/bin/env python3
"""
================================================================================
MODULE: EMPIRICAL PERCENTILE TARGET SELECTOR & SPATIAL GATE OPTIMIZATION
================================================================================
Analyzes YOLOv8 confidence score (target_conf) distribution and consecutive-frame
pixel jumps (99.5th empirical percentile) on real field telemetry:
- min_conf (search mode detection threshold)
- track_min_conf (tracking hysteresis lower threshold)
- spatial_gate_px (maximum frame-to-frame jump radius to prevent ID hopping)
================================================================================
"""

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
)

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_fcs" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)

apply_thesis_style()


def run_selector_optimization(csv_path: Path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    det_rows = [r for r in rows if r["target_detected"] == "1"]
    confs = np.array([float(r["target_conf"]) for r in det_rows])

    p005 = float(np.percentile(confs, 0.5))
    optimal_min_conf = float(np.round(p005, 2))
    track_candidate = float(np.round(np.min(confs) * 0.95, 2))

    consec_jumps = []
    has_frame_id = len(rows) > 0 and "frame_id" in rows[0]
    for i in range(1, len(rows)):
        if rows[i - 1]["target_detected"] != "1" or rows[i]["target_detected"] != "1":
            continue
        if has_frame_id and (int(rows[i]["frame_id"]) - int(rows[i - 1]["frame_id"]) != 1):
            continue
        dx = float(rows[i]["box_cx"]) - float(rows[i - 1]["box_cx"])
        dy = float(rows[i]["box_cy"]) - float(rows[i - 1]["box_cy"])
        consec_jumps.append(math.hypot(dx, dy))
    spatial_jumps = np.array(consec_jumps, dtype=float)

    p99_5_jump = float(np.percentile(spatial_jumps, 99.5))
    optimal_spatial_gate = float(np.round(p99_5_jump * 1.35, 0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panel 1: Confidence Distribution
    ax1.hist(confs, bins=45, color=PALETTE["navy"], alpha=0.80, edgecolor="white", density=True)
    ax1.axvline(
        optimal_min_conf,
        color=PALETTE["amber"],
        linestyle="--",
        lw=2.0,
        label=f"Search Threshold (p0.5): {optimal_min_conf:.2f}",
    )
    ax1.axvline(
        np.min(confs),
        color=PALETTE["teal"],
        linestyle=":",
        lw=2.0,
        label=f"Minimum Measured Track Conf: {np.min(confs):.2f}",
    )
    ax1.axvline(track_candidate, color=PALETTE["teal"], linestyle=":", lw=1.0, alpha=0.25)
    ax1.set_title("1. Field YOLOv8 Target Confidence Distribution (Accepted Detections)")
    ax1.set_xlabel("Confidence Score")
    ax1.set_ylabel("Probability Density")
    ax1.legend(loc="upper left", fontsize=8.8)
    style_axes(ax1)

    # Panel 2: Spatial Jump Distribution
    ax2.hist(
        spatial_jumps[spatial_jumps < 250],
        bins=50,
        color=PALETTE["purple"],
        alpha=0.80,
        edgecolor="white",
        density=True,
    )
    ax2.axvline(
        optimal_spatial_gate,
        color=PALETTE["crimson"],
        linestyle="--",
        lw=2.0,
        label=f"Empirical Spatial Gate (99.5% × 1.35): {optimal_spatial_gate:.0f} px",
    )
    ax2.axvline(250.0, color=PALETTE["slate"], linestyle=":", lw=1.6, label="Legacy Manual Gate: 250.0 px")
    ax2.set_title("2. Consecutive-Frame Pixel Jump (Empirical 99.5th Percentile)")
    ax2.set_xlabel("Consecutive-Frame Center Jump (px)")
    ax2.set_ylabel("Probability Density")
    ax2.legend(loc="upper right", fontsize=8.8)
    style_axes(ax2)

    out_png = FIG_DIR / "python_fig12_selector_evt_optimization.png"
    fig.tight_layout()
    safe_savefig(fig, out_png)

    results = {
        "min_conf": optimal_min_conf,
        "track_min_conf_candidate": track_candidate,
        "track_min_conf_measured_min": float(np.round(np.min(confs), 3)),
        "spatial_gate_px": optimal_spatial_gate,
        "p99_5_jump_px": p99_5_jump,
        "consecutive_pair_count": int(len(spatial_jumps)),
    }
    out_json = BASE_DIR / "optimal_selector_params.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"[OK] Saved selector EVT results: {out_json}")
    print(f"    - min_conf                  : {results['min_conf']}")
    print(f"    - track_min_conf_candidate  : {results['track_min_conf_candidate']}")
    print(f"    - track_min_conf_measured   : {results['track_min_conf_measured_min']}")
    print(f"    - spatial_gate_px           : {results['spatial_gate_px']} px (Legacy: 250 px)")
    return results


if __name__ == "__main__":
    latest_log = PROJECT_ROOT / "logs" / "turret_fcs" / "2026-10-26" / "telemetry_test_20261026_002136.csv"
    if not latest_log.exists():
        latest_log = PROJECT_ROOT / "turret_fcs" / "logs" / "2026-10-26" / "telemetry_test_20261026_002136.csv"
    run_selector_optimization(latest_log)
