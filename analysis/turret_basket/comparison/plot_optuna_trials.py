#!/usr/bin/env python3
"""
================================================================================
MODUL: TURRET BASKET WEBOTS CAD OPTUNA YAKINSAMA VE BASARIM ANALIZI
================================================================================
`webots_cup_tracker_trials.json` dosyasini okur ve
`python_fig6_optuna_24trials_convergence.png` grafigini uretir:
  - Minimax Gurbuz Maliyet Egrisi (Trial 0 -> best_trial)
  - Kararli Durum RMS Kilitlenme Hatasi (deg)
  - Genel ve Zorlu 2.6 m Kilitlenme Oranlari (%)
  - Eyleyici Isaret Degisimi / Titresim (Chattering) Orani (%)
================================================================================
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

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

apply_thesis_style()

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_basket" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE_LOCAL = BASE_DIR / "webots_cup_tracker_trials.json"
DATA_FILE_ROOT = PROJECT_ROOT / "analysis" / "turret_basket" / "webots_cup_tracker_trials.json"
DATA_FILE = DATA_FILE_LOCAL if DATA_FILE_LOCAL.exists() else DATA_FILE_ROOT


def plot_fig6_optuna_convergence():
    """Figure 6: Optuna Hyperparameter Optimization Convergence Plot."""
    if not DATA_FILE.exists():
        print(f"[ERROR] Data file not found: {DATA_FILE}")
        return

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    trials = data["trials"]
    n_trials = len(trials)
    trial_nums = [t["trial"] for t in trials]
    costs = [t["cost"] for t in trials]
    rms_vals = [t["avg_rms"] for t in trials]
    lock_pcts = [t["avg_lock"] for t in trials]
    flip_pcts = [t["avg_flip"] for t in trials]

    best_idx = data["best_trial"]
    cost_pct_diff = ((costs[best_idx] - costs[0]) / max(1e-9, costs[0])) * 100.0
    rms_pct_diff = ((rms_vals[best_idx] - rms_vals[0]) / max(1e-9, rms_vals[0])) * 100.0

    lock_100 = [t.get("metrics", {}).get("100cm", {}).get("tail_lock_pct", 80.0) for t in trials]

    # Running best-so-far cost envelope
    bsf_costs = []
    cur_c = float("inf")
    for c in costs:
        cur_c = min(cur_c, c)
        bsf_costs.append(cur_c)

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=300)
    fig.suptitle(
        f"Turret Basket: {n_trials}-Trial Optuna Convergence and Stability Analysis on Webots CAD\n"
        f"Baseline (Trial 0) vs Optimal Webots CAD Parameters (Trial {best_idx})",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # 1. Minimax Robust Cost Curve (Log-Scale + Best-So-Far Envelope)
    ax1 = axes[0, 0]
    ax1.scatter(trial_nums, costs, s=22, alpha=0.55, color=PALETTE["sky"], label="Trial Cost")
    ax1.step(trial_nums, bsf_costs, where="post", color=PALETTE["navy"], linewidth=2.1, label="Best-So-Far Envelope")
    ax1.scatter([0], [costs[0]], color=PALETTE["crimson"], s=105, zorder=5, label=f"Trial 0 (Baseline: {costs[0]:.2f})")
    ax1.scatter([best_idx], [costs[best_idx]], color=PALETTE["teal"], s=130, zorder=6, label=f"Trial {best_idx} (Optimal: {costs[best_idx]:.2f}, {cost_pct_diff:+.1f}%)")
    ax1.set_yscale("log")
    y_lo = max(0.5, min(costs) * 0.85)
    y_hi = max(95.0, max(costs) * 1.25)
    ax1.set_ylim(y_lo, y_hi)
    ticks = [t for t in [1.0, 1.5, 2, 5, 10, 20, 50, 100] if y_lo <= t <= y_hi]
    ax1.set_yticks(ticks)
    ax1.get_yaxis().set_major_formatter(plt.ScalarFormatter())

    ax1.annotate(
        f"Optimal Point: Trial {best_idx}\nCost = {costs[best_idx]:.3f}",
        xy=(best_idx, costs[best_idx]),
        xytext=(min(n_trials * 0.45, max(12, best_idx + 22)), max(y_lo * 2.5, costs[best_idx] * 2.8)),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.4, shrinkA=2, shrinkB=4),
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["teal"],
        bbox=dict(boxstyle="round,pad=0.32", fc="#F0FDFA", ec=PALETTE["teal"], lw=1.0),
    )

    ax1.set_title("Minimax Robust Cost Progression (Log Scale)")
    ax1.set_xlabel("Optuna Trial Index")
    ax1.set_ylabel("Objective Cost (Log Scale)")
    ax1.legend(loc="upper right", fontsize=8.3)
    style_axes(ax1)

    # 2. RMS Angular Error (Scatter)
    ax2 = axes[0, 1]
    ax2.scatter(trial_nums, rms_vals, s=22, alpha=0.60, marker="s", color=PALETTE["amber"], label="Trial Mean RMS")
    ax2.scatter([0], [rms_vals[0]], color=PALETTE["crimson"], s=105, zorder=5, label=f"Trial 0 ({rms_vals[0]:.3f}°)")
    ax2.scatter([best_idx], [rms_vals[best_idx]], color=PALETTE["teal"], s=130, zorder=6, label=f"Trial {best_idx} ({rms_vals[best_idx]:.3f}°, {rms_pct_diff:+.1f}%)")

    ax2.set_title("Steady-State Lock-On RMS Error (°)")
    ax2.set_xlabel("Optuna Trial Index")
    ax2.set_ylabel("RMS Angular Error (°)")
    ax2.legend(loc="upper right", fontsize=8.5)
    style_axes(ax2)

    # 3. Lock-On Ratio and 1.0 m Bottleneck Range
    ax3 = axes[1, 0]
    ax3.scatter(trial_nums, lock_pcts, s=22, alpha=0.65, marker="^", color=PALETTE["purple"], label="Overall Mean Lock Rate (%)")
    ax3.scatter(
        trial_nums,
        lock_100,
        s=22,
        alpha=0.65,
        marker="d",
        color=PALETTE["navy"],
        label=f"1.0 m Close-Range Lock ({lock_100[0]:.1f}% → {lock_100[best_idx]:.1f}%)",
    )
    ax3.scatter([0], [lock_100[0]], color=PALETTE["crimson"], s=95, zorder=5)
    ax3.scatter([best_idx], [lock_100[best_idx]], color=PALETTE["teal"], s=120, zorder=6)

    ax3.set_title("Lock Retention Rate and 1.0 m Close-Range Improvement")
    ax3.set_xlabel("Optuna Trial Index")
    ax3.set_ylabel("Locked Time Ratio (%)")
    ax3.set_ylim(55, 103)
    ax3.set_yticks([60, 70, 80, 90, 95, 100])
    ax3.legend(loc="lower right", fontsize=8.3)
    style_axes(ax3)

    # 4. Sign Flip / Chattering Rate
    ax4 = axes[1, 1]
    ax4.scatter(trial_nums, flip_pcts, s=22, alpha=0.65, marker="v", color=PALETTE["teal"], label="Sign Flip Rate (%)")
    ax4.scatter([0], [flip_pcts[0]], color=PALETTE["crimson"], s=105, zorder=5, label=f"Trial 0 ({flip_pcts[0]:.2f}%)")
    ax4.scatter([best_idx], [flip_pcts[best_idx]], color=PALETTE["navy"], s=130, zorder=6, label=f"Trial {best_idx} ({flip_pcts[best_idx]:.2f}%)")

    ax4.axhline(2.0, color=PALETTE["slate"], linestyle=":", label="Stability Threshold (≤ 2.0%)")
    ax4.set_title("Command Reversal / Mechanical Chattering Rate")
    ax4.set_xlabel("Optuna Trial Index")
    ax4.set_ylabel("Sign Flip Rate (%)")
    ax4.set_ylim(0, max(4.0, max(flip_pcts) * 1.15))
    ax4.legend(loc="upper right", fontsize=8.5)
    style_axes(ax4)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "python_fig6_optuna_24trials_convergence.png"
    safe_savefig(fig, out_path)
    print(f"[FIG 6 OK] Saved: {out_path}")


if __name__ == "__main__":
    plot_fig6_optuna_convergence()
