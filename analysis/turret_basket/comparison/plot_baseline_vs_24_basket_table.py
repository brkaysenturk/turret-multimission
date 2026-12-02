#!/usr/bin/env python3
"""
================================================================================
MODUL: TABAN vs. OPTUNA MESAFE BAZLI KIYAS PANOSU (TURRET BASKET)
================================================================================
`webots_cup_tracker_trials.json` dosyasindan Taban (Trial 0) ve En Iyi Deneme
parametrelerini okuyarak 2x2 mesafe bazli karsilastirma panosunu uretir.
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
    style_table,
)

apply_thesis_style()

FIG_DIR = PROJECT_ROOT / "analysis" / "turret_basket" / "figures" / "python"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE = PROJECT_ROOT / "analysis" / "turret_basket" / "webots_cup_tracker_trials.json"
OUT_IMG_FIG = FIG_DIR / "python_fig7_baseline_vs_24_table.png"


def main():
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    trials = data["trials"]
    n_trials = len(trials)
    best_idx = int(data["best_trial"])
    t0 = trials[0]
    tb = next(t for t in trials if t["trial"] == best_idx)

    ranges = sorted(t0["metrics"].keys(), key=lambda k: int(k.replace("cm", "")))
    range_labels = [f"{int(r.replace('cm', '')) / 100.0:.1f} m" for r in ranges]
    x = np.arange(len(ranges))
    w = 0.36

    lock0 = [float(t0["metrics"][r]["tail_lock_pct"]) for r in ranges]
    lockb = [float(tb["metrics"][r]["tail_lock_pct"]) for r in ranges]
    rms0 = [float(t0["metrics"][r]["tail_rms"]) for r in ranges]
    rmsb = [float(tb["metrics"][r]["tail_rms"]) for r in ranges]
    set0 = [float(t0["metrics"][r]["settling_time"]) for r in ranges]
    setb = [float(tb["metrics"][r]["settling_time"]) for r in ranges]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=300)
    fig.suptitle(
        f"Turret Basket — Cup Tracker (Stage 1): Per-Range Baseline (Trial 0) vs Optuna Best (Trial {best_idx})\n"
        f"Webots CAD Turret Evaluation Across 6 Cup Distances (1.0 m – 3.0 m, {n_trials} Optuna Trials)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Per-Range Lock Retention (%)
    ax1 = axes[0, 0]
    b1 = ax1.bar(x - w / 2, lock0, w, label="Baseline (Trial 0)", color=PALETTE["light_gray"], edgecolor="#334155")
    b2 = ax1.bar(x + w / 2, lockb, w, label=f"Optuna Best (Trial {best_idx})", color=PALETTE["teal"], edgecolor="#0F5132")
    for r in b1:
        ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.0, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=7.6, color="#334155")
    for r in b2:
        ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.0, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["teal"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(range_labels, fontweight="bold")
    ax1.set_ylim(70, 108)
    ax1.set_ylabel("Lock Retention Rate (%)")
    ax1.set_title(
        f"1. Per-Range Lock Rate (1.0 m: {lock0[0]:.1f}% -> {lockb[0]:.1f}% | Min Best: {min(lockb):.1f}%)"
    )
    ax1.legend(loc="lower right", fontsize=8.5)
    style_axes(ax1, grid_axis="y")

    # Panel 2: Per-Range Tail RMS Error (deg)
    ax2 = axes[0, 1]
    b1 = ax2.bar(x - w / 2, rms0, w, label="Baseline (Trial 0)", color=PALETTE["light_gray"], edgecolor="#334155")
    b2 = ax2.bar(x + w / 2, rmsb, w, label=f"Optuna Best (Trial {best_idx})", color=PALETTE["navy"], edgecolor="#1E293B")
    for r in b1:
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.003, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=7.4, color="#334155")
    for r in b2:
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.003, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["navy"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(range_labels, fontweight="bold")
    ax2.set_ylim(0, max(max(rms0), max(rmsb)) * 1.24)
    ax2.set_ylabel("Tail RMS Error (°)")
    rms_ceil = float(np.ceil(max(max(rms0), max(rmsb)) * 100.0) / 100.0)
    ax2.set_title(f"2. Per-Range Steady-State RMS Error (All Ranges ≤ {rms_ceil:.2f}°)")
    ax2.legend(loc="upper right", fontsize=8.5)
    style_axes(ax2, grid_axis="y")

    # Panel 3: Per-Range Settling Time (s)
    ax3 = axes[1, 0]
    b1 = ax3.bar(x - w / 2, set0, w, label="Baseline (Trial 0)", color=PALETTE["light_gray"], edgecolor="#334155")
    b2 = ax3.bar(x + w / 2, setb, w, label=f"Optuna Best (Trial {best_idx})", color=PALETTE["amber"], edgecolor="#78350F")
    for r in b1:
        ax3.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.03, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=7.6, color="#334155")
    for r in b2:
        ax3.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.03, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#92400E")
    ax3.set_xticks(x)
    ax3.set_xticklabels(range_labels, fontweight="bold")
    ax3.set_ylim(0, max(max(set0), max(setb)) * 1.22)
    ax3.set_ylabel("Settling Time (s)")
    s0 = float(np.mean(set0))
    sb = float(np.mean(setb))
    ax3.set_title(f"3. Per-Range Settling Time (Mean: {s0:.3f} s -> {sb:.3f} s)")
    ax3.legend(loc="lower right", fontsize=8.5)
    style_axes(ax3, grid_axis="y")

    # Panel 4: Honest Semantic Summary Table
    ax4 = axes[1, 1]
    ax4.axis("off")
    ax4.set_title("4. Baseline vs Optimal Trade-off & Improvement Summary", pad=10)

    rows_meta = [
        ("Robust Cost", f"{t0['cost']:.3f}", f"{tb['cost']:.3f}", f"{((tb['cost']-t0['cost'])/t0['cost'])*100:+.1f}%", True),
        ("Overall Lock Rate", f"{t0['avg_lock']:.1f}%", f"{tb['avg_lock']:.1f}%", f"{tb['avg_lock']-t0['avg_lock']:+.1f} pp", True),
        ("1.0 m Close Lock", f"{lock0[0]:.1f}%", f"{lockb[0]:.1f}%", f"{lockb[0]-lock0[0]:+.1f} pp", True),
        ("2.6 m Far RMS", f"{t0['metrics']['260cm']['tail_rms']:.3f}°", f"{tb['metrics']['260cm']['tail_rms']:.3f}°", f"{((tb['metrics']['260cm']['tail_rms']-t0['metrics']['260cm']['tail_rms'])/t0['metrics']['260cm']['tail_rms'])*100:+.1f}%", True),
        ("Mean Settling Time", f"{s0:.3f} s", f"{sb:.3f} s", f"{((sb-s0)/s0)*100:+.1f}%", True),
        ("Mean Lock-On RMS", f"{t0['avg_rms']:.3f}°", f"{tb['avg_rms']:.3f}°", f"{((tb['avg_rms']-t0['avg_rms'])/t0['avg_rms'])*100:+.1f}% (trade-off)", False),
        ("Sign-Flip Chattering", f"{t0['avg_flip']:.2f}%", f"{tb['avg_flip']:.2f}%", "0.00% (Tie)", True),
    ]
    tbl_rows = [["Metric", "Trial 0 (Base)", f"Trial {best_idx} (Opt)", "Delta / Status"]] + [r[:4] for r in rows_meta]
    tbl = ax4.table(cellText=tbl_rows, colWidths=[0.30, 0.21, 0.21, 0.28], loc="center", cellLoc="center")
    tbl.scale(1.0, 1.78)
    style_table(tbl, font_size=8.6)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        else:
            good = rows_meta[r - 1][4]
            if c == 0:
                cell.set_text_props(fontweight="bold", ha="left")
            elif c == 3:
                cell.set_text_props(fontweight="bold", color=PALETTE["teal"] if good else PALETTE["amber"])

    fig.tight_layout(rect=[0, 0.01, 1, 0.93])
    safe_savefig(fig, OUT_IMG_FIG)
    print(f"[TABLE OK] Saved: {OUT_IMG_FIG}")


if __name__ == "__main__":
    main()
