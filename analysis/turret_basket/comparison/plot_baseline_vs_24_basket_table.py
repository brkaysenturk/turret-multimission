#!/usr/bin/env python3
"""
================================================================================
MODULE: BASELINE VS OPTUNA COMPARISON TABLE PLOTTER (TURRET BASKET)
================================================================================
Generates the 8-metric paired bar chart comparing Baseline (Trial 0) vs
Optimal Trial parameters from `webots_cup_tracker_trials.json`.
================================================================================
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.thesis_style import (  # noqa: E402
    PALETTE,
    apply_thesis_style,
    safe_savefig,
    style_axes,
)

apply_thesis_style()

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_basket" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE = PROJECT_ROOT / "analysis" / "turret_basket" / "webots_cup_tracker_trials.json"

OUT_IMG_FIG = FIG_DIR / "python_fig7_baseline_vs_24_table.png"

data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
trials = data["trials"]
n_trials = len(trials)
best_idx = int(data["best_trial"])
t0 = trials[0]
tb = next(t for t in trials if t["trial"] == best_idx)


def _mean_settle(trial_rec):
    vals = [float(m["settling_time"]) for m in trial_rec["metrics"].values() if "settling_time" in m]
    return float(np.mean(vals)) if vals else 0.0


def _pct_rel(base_v, opt_v):
    pct = ((opt_v - base_v) / max(1e-9, abs(base_v))) * 100.0
    return f"{pct:+.1f}%"


def _pct_pp(base_v, opt_v):
    return f"{opt_v - base_v:+.1f} pp"


s0 = _mean_settle(t0)
sb = _mean_settle(tb)

metrics_data = [
    {
        "title": "Total Robust Cost",
        "unit": "Score (Lower = Better)",
        "base": float(t0["cost"]),
        "optuna": float(tb["cost"]),
        "diff": _pct_rel(t0["cost"], tb["cost"]),
        "fmt": "{:.2f}",
    },
    {
        "title": "Mean Lock-On RMS Error",
        "unit": "Degrees (Lower = Better)",
        "base": float(t0["avg_rms"]),
        "optuna": float(tb["avg_rms"]),
        "diff": _pct_rel(t0["avg_rms"], tb["avg_rms"]),
        "fmt": "{:.3f}°",
    },
    {
        "title": "Overall Lock Retention Rate",
        "unit": "Percentage (Higher = Better)",
        "base": float(t0["avg_lock"]),
        "optuna": float(tb["avg_lock"]),
        "diff": _pct_pp(t0["avg_lock"], tb["avg_lock"]),
        "fmt": "{:.1f}%",
    },
    {
        "title": "2.6 m Far-Range RMS Error",
        "unit": "Degrees (Lower = Better)",
        "base": float(t0["metrics"]["260cm"]["tail_rms"]),
        "optuna": float(tb["metrics"]["260cm"]["tail_rms"]),
        "diff": _pct_rel(t0["metrics"]["260cm"]["tail_rms"], tb["metrics"]["260cm"]["tail_rms"]),
        "fmt": "{:.3f}°",
    },
    {
        "title": "2.6 m Far-Range Lock Rate",
        "unit": "Percentage (Higher = Better)",
        "base": float(t0["metrics"]["260cm"]["tail_lock_pct"]),
        "optuna": float(tb["metrics"]["260cm"]["tail_lock_pct"]),
        "diff": _pct_pp(t0["metrics"]["260cm"]["tail_lock_pct"], tb["metrics"]["260cm"]["tail_lock_pct"]),
        "fmt": "{:.1f}%",
    },
    {
        "title": "1.4 m Close-Range RMS Error",
        "unit": "Degrees (Lower = Better)",
        "base": float(t0["metrics"]["140cm"]["tail_rms"]),
        "optuna": float(tb["metrics"]["140cm"]["tail_rms"]),
        "diff": _pct_rel(t0["metrics"]["140cm"]["tail_rms"], tb["metrics"]["140cm"]["tail_rms"]),
        "fmt": "{:.3f}°",
    },
    {
        "title": "1.8 m Mid-Range RMS Error",
        "unit": "Degrees (Lower = Better)",
        "base": float(t0["metrics"]["180cm"]["tail_rms"]),
        "optuna": float(tb["metrics"]["180cm"]["tail_rms"]),
        "diff": _pct_rel(t0["metrics"]["180cm"]["tail_rms"], tb["metrics"]["180cm"]["tail_rms"]),
        "fmt": "{:.3f}°",
    },
    {
        "title": "Mean Settling Time",
        "unit": "Seconds (Lower = Better)",
        "base": s0,
        "optuna": sb,
        "diff": _pct_rel(s0, sb),
        "fmt": "{:.3f} s",
    },
]

fig, axes = plt.subplots(4, 2, figsize=(14.5, 15.5), dpi=300)
fig.suptitle(
    f"Turret Basket — Cup Tracker (Stage 1): Baseline (Trial 0) vs {n_trials}-Trial Optuna (Trial {best_idx})\n"
    f"Simulator Priors (Trial 0) vs Webots CAD Turret Optimal Parameters (Trial {best_idx})",
    fontsize=13.2,
    fontweight="bold",
)

axes_flat = axes.flatten()

for idx, item in enumerate(metrics_data):
    ax = axes_flat[idx]
    bars = ax.bar(
        ["Baseline (Trial 0)", f"Optuna Best (Trial {best_idx})"],
        [item["base"], item["optuna"]],
        color=[PALETTE["crimson"], PALETTE["teal"]],
        width=0.45,
        alpha=0.88,
        edgecolor=["#7F1D1D", "#0F5132"],
        linewidth=1.1,
    )
    ax.set_title(item["title"], fontsize=11.5, pad=8)
    ax.set_ylabel(item["unit"], fontsize=9.8)
    y_max = max(item["base"], item["optuna"])
    if "Percentage" in item["unit"]:
        ax.set_ylim(0, 114)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
    else:
        ax.set_ylim(0, y_max * 1.24 if y_max > 0 else 1.0)
    style_axes(ax, grid_axis="y")

    for bar, val in zip(bars, [item["base"], item["optuna"]], strict=False):
        y_val = bar.get_height()
        if y_max > 0 and y_val < 0.16 * y_max:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_val + 0.03 * y_max,
                item["fmt"].format(val),
                ha="center",
                va="bottom",
                fontsize=11.0,
                fontweight="bold",
                color="#0F172A",
            )
        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_val * 0.50,
                item["fmt"].format(val),
                ha="center",
                va="center",
                fontsize=11.5,
                fontweight="bold",
                color="white",
            )

    ax.text(
        0.5,
        0.90,
        f"Change: {item['diff']}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0),
    )

fig.tight_layout(rect=[0, 0.02, 1, 0.955])
safe_savefig(fig, OUT_IMG_FIG)
print(f"[TABLE OK] Saved: {OUT_IMG_FIG}")
