#!/usr/bin/env python3
"""
================================================================================
WEBOTS OPTUNA TPE BEFORE vs AFTER COMPARISON & 5-STUDY CONVERGENCE FIGURES
================================================================================
Reads the 5 completed Webots Optuna study JSONs:
  1. FCS P Controller    (8D, N=160, startup=48)
  2. FCS RL Wrapper      (6D, N=120, startup=36)
  3. FCS Kalman VFF      (4D, N=80,  startup=24)
  4. Basket Cup Tracker  (8D, N=160, startup=48)
  5. Dart Tracker        (6D, N=120, startup=36)

Generates two 300 DPI thesis-grade figures in `analysis/`:
  - webots_optuna_before_after_comparison.png
  - webots_optuna_convergence_all5.png
================================================================================
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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

ANALYSIS_DIR = PROJECT_ROOT / "analysis"


def _agg_fcs_metrics(metrics_dict: dict) -> dict[str, float] | None:
    if not isinstance(metrics_dict, dict) or "failure" in metrics_dict or not metrics_dict:
        return None
    vals = [v for v in metrics_dict.values() if isinstance(v, dict) and "rms_deg" in v]
    if not vals:
        return None
    return {
        "rms": float(np.mean([v["rms_deg"] for v in vals])),
        "lock": float(np.mean([v["lock_pct"] for v in vals])),
        "flip": float(np.mean([v["flip_pct"] for v in vals])),
    }


def _load_head_rl_baseline() -> dict | None:
    try:
        raw = subprocess.check_output(
            ["git", "show", "HEAD:analysis/turret_fcs/controllers/p/p_webots_optuna_rl_results.json"],
            cwd=str(PROJECT_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return json.loads(raw)
    except Exception:
        return None


def load_all_studies() -> list[dict]:
    fcs_p = json.loads(
        (ANALYSIS_DIR / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_p_results.json").read_text(encoding="utf-8")
    )
    fcs_rl = json.loads(
        (ANALYSIS_DIR / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_rl_results.json").read_text(encoding="utf-8")
    )
    fcs_vff = json.loads(
        (ANALYSIS_DIR / "turret_fcs" / "controllers" / "p" / "p_webots_optuna_vff_results.json").read_text(encoding="utf-8")
    )
    basket = json.loads((ANALYSIS_DIR / "turret_basket" / "webots_cup_tracker_trials.json").read_text(encoding="utf-8"))
    dart = json.loads((ANALYSIS_DIR / "turret_dart" / "webots_dart_tracker_trials.json").read_text(encoding="utf-8"))

    # FCS P
    p_base_agg = _agg_fcs_metrics(fcs_p["baseline_metrics"])
    p_best_agg = _agg_fcs_metrics(fcs_p["best_metrics"])

    # FCS RL (use direct baseline metrics when valid, fall back to git HEAD only if T0 failed)
    rl_base_cost = float(fcs_rl.get("baseline_cost") or 1e9)
    rl_base_agg = _agg_fcs_metrics(fcs_rl.get("baseline_metrics", {}))
    rl_used_fallback = False
    if rl_base_cost >= 1e5 or rl_base_agg is None:
        rl_head = _load_head_rl_baseline()
        rl_base_cost = float(rl_head["best_cost"]) if rl_head and rl_head.get("best_cost") else 204.36
        rl_base_agg = _agg_fcs_metrics(rl_head.get("best_metrics", {})) if rl_head else None
        if rl_base_agg is None:
            rl_base_agg = {"rms": 3.344, "lock": 51.47, "flip": 3.99}
        rl_used_fallback = True
    rl_best_agg = _agg_fcs_metrics(fcs_rl["best_metrics"])

    # FCS Kalman VFF
    vff_base_agg = _agg_fcs_metrics(fcs_vff["baseline_metrics"])
    vff_best_agg = _agg_fcs_metrics(fcs_vff["best_metrics"])

    # Basket Cup
    b_t0 = basket["trials"][0]
    b_best = next(t for t in basket["trials"] if t["trial"] == basket["best_trial"])

    # Dart Bullseye
    d_t0 = dart["trials"][0]
    d_best = next(t for t in dart["trials"] if t["trial"] == dart["best_trial"])

    return [
        {
            "key": "fcs_p",
            "label": "FCS P\n(8D, N=160)",
            "short": "FCS P (8D)",
            "dim": 8,
            "n_trials": len(fcs_p["trials"]),
            "n_startup": int(fcs_p.get("n_startup_trials", 48)),
            "best_trial": int(fcs_p["best_trial"]),
            "before_cost": float(fcs_p["baseline_cost"]),
            "after_cost": float(fcs_p["best_cost"]),
            "before_rms": p_base_agg["rms"],
            "after_rms": p_best_agg["rms"],
            "before_lock": p_base_agg["lock"],
            "after_lock": p_best_agg["lock"],
            "before_flip": p_base_agg["flip"],
            "after_flip": p_best_agg["flip"],
            "trials": fcs_p["trials"],
            "fail_thresh": 1e5,
            "note": "",
        },
        {
            "key": "fcs_rl",
            "label": f"FCS RL{'*' if rl_used_fallback else ''}\n(6D, N={len(fcs_rl['trials'])})",
            "short": f"FCS RL{'*' if rl_used_fallback else ''} (6D)",
            "dim": 6,
            "n_trials": len(fcs_rl["trials"]),
            "n_startup": int(fcs_rl.get("n_startup_trials", 36)),
            "best_trial": int(fcs_rl["best_trial"]),
            "before_cost": rl_base_cost,
            "after_cost": float(fcs_rl["best_cost"]),
            "before_rms": rl_base_agg["rms"],
            "after_rms": rl_best_agg["rms"],
            "before_lock": rl_base_agg["lock"],
            "after_lock": rl_best_agg["lock"],
            "before_flip": rl_base_agg["flip"],
            "after_flip": rl_best_agg["flip"],
            "trials": fcs_rl["trials"],
            "fail_thresh": 1e5,
            "note": "*Prev. 12-trial baseline" if rl_used_fallback else "",
        },
        {
            "key": "fcs_vff",
            "label": f"FCS VFF\n(4D, N={len(fcs_vff['trials'])})",
            "short": "FCS VFF (4D)",
            "dim": 4,
            "n_trials": len(fcs_vff["trials"]),
            "n_startup": int(fcs_vff.get("n_startup_trials", 24)),
            "best_trial": int(fcs_vff["best_trial"]),
            "before_cost": float(fcs_vff["baseline_cost"]),
            "after_cost": float(fcs_vff["best_cost"]),
            "before_rms": vff_base_agg["rms"],
            "after_rms": vff_best_agg["rms"],
            "before_lock": vff_base_agg["lock"],
            "after_lock": vff_best_agg["lock"],
            "before_flip": vff_base_agg["flip"],
            "after_flip": vff_best_agg["flip"],
            "trials": fcs_vff["trials"],
            "fail_thresh": 1e5,
            "note": "",
        },
        {
            "key": "basket",
            "label": "Basket Cup\n(8D, N=160)",
            "short": "Basket (8D)",
            "dim": 8,
            "n_trials": len(basket["trials"]),
            "n_startup": int(basket.get("n_startup_trials", 48)),
            "best_trial": int(basket["best_trial"]),
            "before_cost": float(basket["baseline_value"]),
            "after_cost": float(basket["best_value"]),
            "before_rms": float(b_t0["avg_rms"]),
            "after_rms": float(b_best["avg_rms"]),
            "before_lock": float(b_t0["avg_lock"]),
            "after_lock": float(b_best["avg_lock"]),
            "before_flip": float(b_t0["avg_flip"]),
            "after_flip": float(b_best["avg_flip"]),
            "trials": basket["trials"],
            "fail_thresh": 900.0,
            "note": "",
        },
        {
            "key": "dart",
            "label": "Dart Bullseye\n(6D, N=120)",
            "short": "Dart (6D)",
            "dim": 6,
            "n_trials": len(dart["trials"]),
            "n_startup": int(dart.get("n_startup_trials", 36)),
            "best_trial": int(dart["best_trial"]),
            "before_cost": float(dart["baseline_value"]),
            "after_cost": float(dart["best_value"]),
            "before_rms": float(d_t0["avg_rms"]),
            "after_rms": float(d_best["avg_rms"]),
            "before_lock": float(d_t0["avg_lock"]),
            "after_lock": float(d_best["avg_lock"]),
            "before_flip": float(d_t0["avg_flip"]),
            "after_flip": float(d_best["avg_flip"]),
            "trials": dart["trials"],
            "fail_thresh": 900.0,
            "note": "",
        },
    ]


def plot_before_after(studies: list[dict]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=300)
    fig.suptitle(
        "Webots Optuna TPE Optimization: Before (Baseline) vs After (Dimension-Scaled Full Runs)\n"
        "Persistent Real-Physics Webots Evaluation (640 Total Trials Across 5 Controllers)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    labels = [s["label"] for s in studies]
    x = np.arange(len(studies))
    w = 0.35

    # Panel (a): Cost Reduction (%)
    ax1 = axes[0, 0]
    pct_drops = [((s["after_cost"] - s["before_cost"]) / s["before_cost"]) * 100.0 for s in studies]
    bar_cols = [PALETTE["teal"] if p <= -10.0 else PALETTE["sky"] for p in pct_drops]
    bars = ax1.bar(x, [-p for p in pct_drops], width=0.55, color=bar_cols, edgecolor="#1E293B", linewidth=0.7)
    for bar, s, p in zip(bars, studies, pct_drops, strict=True):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.5,
            f"{p:+.1f}%\n({s['before_cost']:.1f} -> {s['after_cost']:.1f})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, max(-p for p in pct_drops) * 1.28)
    ax1.set_ylabel("Objective Cost Reduction (%)")
    ax1.set_title("(a) Robust Objective Cost Reduction (Higher is Better)")
    style_axes(ax1, grid_axis="y")

    # Panel (b): Mean RMS Error (deg)
    ax2 = axes[0, 1]
    b_rms = [s["before_rms"] for s in studies]
    a_rms = [s["after_rms"] for s in studies]
    rects1 = ax2.bar(x - w / 2, b_rms, width=w, label="Before (Baseline)", color=PALETTE["light_gray"], edgecolor="#1E293B")
    rects2 = ax2.bar(x + w / 2, a_rms, width=w, label="After (Optuna Best)", color=PALETTE["navy"], edgecolor="#1E293B")
    for r in rects1:
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.08, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=7.8, color="#334155")
    for r in rects2:
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.08, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["navy"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, max(max(b_rms), max(a_rms)) * 1.20)
    ax2.set_ylabel("Mean Steady/Tracking RMS Error (deg)")
    ax2.set_title("(b) Angular Tracking RMS Error (Lower is Better)")
    ax2.legend(loc="upper right", fontsize=8.5)
    style_axes(ax2, grid_axis="y")

    # Panel (c): Lock-On Rate (%)
    ax3 = axes[1, 0]
    b_lock = [s["before_lock"] for s in studies]
    a_lock = [s["after_lock"] for s in studies]
    rects1 = ax3.bar(x - w / 2, b_lock, width=w, label="Before (Baseline)", color=PALETTE["light_gray"], edgecolor="#1E293B")
    rects2 = ax3.bar(x + w / 2, a_lock, width=w, label="After (Optuna Best)", color=PALETTE["teal"], edgecolor="#1E293B")
    for r in rects1:
        ax3.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=7.6, color="#334155")
    for r in rects2:
        ax3.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["teal"])
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.8)
    ax3.set_ylim(0, 114)
    ax3.set_ylabel("Mean Lock-On Rate (%)")
    ax3.set_title("(c) Target Lock-On Rate (Higher is Better)")
    ax3.legend(loc="upper left", fontsize=8.5)
    style_axes(ax3, grid_axis="y")

    # Panel (d): Sign Flip / Chattering Rate (%)
    ax4 = axes[1, 1]
    b_flip = [s["before_flip"] for s in studies]
    a_flip = [s["after_flip"] for s in studies]
    rects1 = ax4.bar(x - w / 2, b_flip, width=w, label="Before (Baseline)", color=PALETTE["light_gray"], edgecolor="#1E293B")
    rects2 = ax4.bar(x + w / 2, a_flip, width=w, label="After (Optuna Best)", color=PALETTE["amber"], edgecolor="#1E293B")
    for r in rects1:
        ax4.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.08, f"{r.get_height():.2f}%", ha="center", va="bottom", fontsize=7.6, color="#334155")
    for r in rects2:
        ax4.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.08, f"{r.get_height():.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["amber"])
    ax4.axhline(2.0, color=PALETTE["crimson"], linestyle=":", linewidth=1.1, label="2.0% Chattering Reference")
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, fontsize=8.8)
    ax4.set_ylim(0, max(max(b_flip), max(a_flip)) * 1.22)
    ax4.set_ylabel("Command Sign-Flip Rate (%)")
    ax4.set_title("(d) Actuator Direction Reversal / Chattering Rate")
    ax4.legend(loc="upper right", fontsize=8.5)
    style_axes(ax4, grid_axis="y")

    if any(s.get("note") for s in studies):
        fig.text(
            0.5,
            0.01,
            "*FCS RL Trial #0 dropped 1.0 m Profile 2 (cost=1.3e6); "
            "Before bar uses the prior 12-trial Webots baseline (204.36) so metric bars remain comparable.",
            ha="center",
            fontsize=8.3,
            color=PALETTE["slate"],
            style="italic",
        )
        fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    else:
        fig.tight_layout(rect=[0, 0.01, 1, 0.93])
    return safe_savefig(fig, ANALYSIS_DIR / "webots_optuna_before_after_comparison.png")


def plot_convergence_all5(studies: list[dict]) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.8), dpi=300)
    fig.suptitle(
        "Webots Optuna TPE Convergence Trajectories Across All 5 Controllers\n"
        "Dimension-Scaled Startup Exploration (n_startup = 48 / 36 / 24) and Best-So-Far Envelopes",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    flat_axes = axes.flatten()
    for idx, s in enumerate(studies):
        ax = flat_axes[idx]
        trials = sorted(s["trials"], key=lambda t: t["trial"])
        thresh = s["fail_thresh"]

        valid_x, valid_y = [], []
        n_fail = 0
        for t in trials:
            c = float(t["cost"])
            if c >= thresh:
                n_fail += 1
            else:
                valid_x.append(int(t["trial"]))
                valid_y.append(c)

        # Best-so-far envelope across all trials (clamped to valid range for display)
        bsf_x, bsf_y = [], []
        cur = float("inf")
        for t in trials:
            c = float(t["cost"])
            if c < cur:
                cur = c
            if cur < thresh:
                bsf_x.append(int(t["trial"]))
                bsf_y.append(cur)

        ax.scatter(valid_x, valid_y, s=16, alpha=0.55, color=PALETTE["sky"], label="Valid Trials")
        if bsf_x:
            ax.step(bsf_x, bsf_y, where="post", color=PALETTE["navy"], linewidth=2.0, label="Best-So-Far")

        ax.axvline(
            s["n_startup"],
            color=PALETTE["amber"],
            linestyle="--",
            linewidth=1.3,
            label=f"Startup End ({s['n_startup']})",
        )

        ax.scatter(
            [0],
            [s["before_cost"]],
            color=PALETTE["crimson"],
            s=70,
            zorder=5,
            label=f"Before ({s['before_cost']:.2f})",
        )
        ax.scatter(
            [s["best_trial"]],
            [s["after_cost"]],
            marker="*",
            color=PALETTE["teal"],
            s=145,
            zorder=6,
            label=f"Best #{s['best_trial']} ({s['after_cost']:.2f})",
        )

        y_min = min(valid_y + [s["after_cost"]])
        y_max = max(valid_y + [s["before_cost"]])
        span = max(1e-3, y_max - y_min)
        ax.set_ylim(y_min - 0.12 * span, y_max + 0.18 * span)

        fail_note = f" | fails={n_fail}" if n_fail > 0 else ""
        ax.set_title(f"{s['short']} — N={s['n_trials']}{fail_note}", fontsize=10.5)
        ax.set_xlabel("Trial Index")
        ax.set_ylabel("Robust Cost")
        ax.legend(loc="upper right", fontsize=7.6)
        style_axes(ax)

    # Panel 6: Summary Table
    ax_tbl = flat_axes[5]
    ax_tbl.axis("off")
    ax_tbl.set_title("Summary: Before vs After Webots Optuna", fontsize=10.5, pad=10)

    col_labels = ["Study", "d / N", "Startup", "Best #", "Before", "After", "Delta"]
    cell_rows = []
    for s in studies:
        delta = ((s["after_cost"] - s["before_cost"]) / s["before_cost"]) * 100.0
        cell_rows.append(
            [
                s["short"],
                f"{s['dim']} / {s['n_trials']}",
                str(s["n_startup"]),
                f"#{s['best_trial']}",
                f"{s['before_cost']:.2f}",
                f"{s['after_cost']:.2f}",
                f"{delta:+.1f}%",
            ]
        )

    tbl = ax_tbl.table(
        cellText=cell_rows,
        colLabels=col_labels,
        colWidths=[0.24, 0.14, 0.12, 0.11, 0.13, 0.13, 0.13],
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.12, 1.0, 0.76],
    )
    style_table(tbl, font_size=8.1)

    fig.tight_layout(rect=[0, 0.01, 1, 0.93])
    return safe_savefig(fig, ANALYSIS_DIR / "webots_optuna_convergence_all5.png")


def main() -> None:
    studies = load_all_studies()
    fig1 = plot_before_after(studies)
    fig2 = plot_convergence_all5(studies)
    print(f"[OK] Saved: {fig1}")
    print(f"[OK] Saved: {fig2}")


if __name__ == "__main__":
    main()
